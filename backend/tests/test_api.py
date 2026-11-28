import json
import time

from fastapi.testclient import TestClient

from .conftest import ALICE, BOB, FakeLLM, make_app


def upload(client, pdf: bytes, headers=ALICE, name="handbook.pdf"):
    return client.post(
        "/api/documents",
        headers=headers,
        files={"file": (name, pdf, "application/pdf")},
    )


def read_events(response) -> list[dict]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


def test_health_reports_configuration(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["llm_configured"] is True
    assert body["embeddings"].startswith("hash")
    assert body["limits"]["retention_hours"] == 24


def test_expired_uploads_are_deleted_when_the_app_starts(llm, sample_pdf):
    # A retention period this short has already passed by the next startup.
    app = make_app(llm=llm, retention_hours=1e-9)
    with TestClient(app) as client:
        upload(client, sample_pdf)
        assert len(client.get("/api/documents", headers=ALICE).json()) == 1
    with TestClient(app) as client:  # restart: the purge runs again
        for _ in range(50):
            if not client.get("/api/documents", headers=ALICE).json():
                break
            time.sleep(0.05)
        assert client.get("/api/documents", headers=ALICE).json() == []


def test_session_header_is_required(client):
    assert client.get("/api/documents").status_code == 400
    assert client.get("/api/documents", headers={"X-Session-Id": "x"}).status_code == 400


def test_upload_list_and_delete(client, sample_pdf):
    created = upload(client, sample_pdf)
    assert created.status_code == 201
    document = created.json()
    assert document["filename"] == "handbook.pdf"
    assert document["pages"] == 3
    assert document["chunks"] > 3

    assert client.get("/api/documents", headers=ALICE).json() == [document]

    assert client.delete(f"/api/documents/{document['id']}", headers=ALICE).status_code == 204
    assert client.get("/api/documents", headers=ALICE).json() == []
    assert client.delete(f"/api/documents/{document['id']}", headers=ALICE).status_code == 404


def test_sessions_cannot_see_or_delete_each_others_documents(client, sample_pdf):
    document = upload(client, sample_pdf, headers=ALICE).json()
    assert client.get("/api/documents", headers=BOB).json() == []
    assert client.delete(f"/api/documents/{document['id']}", headers=BOB).status_code == 404
    # Bob has no documents, so his question has nothing to retrieve.
    response = client.post("/api/chat", headers=BOB, json={"question": "parental leave?"})
    assert response.status_code == 400
    assert len(client.get("/api/documents", headers=ALICE).json()) == 1


def test_rejects_files_that_are_not_usable_pdfs(client):
    assert upload(client, b"just some text").status_code == 422
    assert upload(client, b"%PDF-1.7 truncated garbage").status_code == 422


def test_upload_size_and_document_count_limits(sample_pdf, llm):
    small = TestClient(make_app(llm=llm, max_upload_mb=0))
    assert upload(small, sample_pdf).status_code == 413

    capped = TestClient(make_app(llm=llm, max_docs_per_session=1))
    assert upload(capped, sample_pdf).status_code == 201
    assert upload(capped, sample_pdf).status_code == 409


def test_page_limit(sample_pdf, llm):
    client = TestClient(make_app(llm=llm, max_pages=2))
    response = upload(client, sample_pdf)
    assert response.status_code == 422
    assert "3 pages" in response.json()["detail"]


def test_sample_document_is_added_once(client):
    first = client.post("/api/documents/sample", headers=ALICE)
    second = client.post("/api/documents/sample", headers=ALICE)
    assert first.status_code == 201
    assert first.json()["id"] == second.json()["id"]
    assert len(client.get("/api/documents", headers=ALICE).json()) == 1


def test_chat_streams_sources_text_and_valid_citations(client, llm, sample_pdf):
    upload(client, sample_pdf)
    response = client.post(
        "/api/chat",
        headers=ALICE,
        json={"question": "How many weeks of parental leave do new parents get?"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = read_events(response)

    sources = events[0]
    assert sources["type"] == "sources"
    assert len(sources["sources"]) == 3
    # Retrieval ranks the parental leave section (page 2) first.
    top = sources["sources"][0]
    assert top["page"] == 2
    assert "Parental leave" in [top["sentences"][i] for i in top["headings"]]
    assert any("16 weeks" in sentence for sentence in top["sentences"])

    assert [e["type"] for e in events[1:]] == ["text", "citation", "text", "done"]
    assert events[2] == {
        "type": "citation",
        "block": 1,
        "source": 0,
        "start": 0,
        "end": 1,
    }
    assert events[-1]["usage"] == {"input_tokens": 123, "output_tokens": 45}

    # What was sent to Claude: citable search results, then the question.
    (request,) = llm.requests
    content = request["messages"][-1]["content"]
    results = [b for b in content if b["type"] == "search_result"]
    assert len(results) == 3
    assert all(r["citations"] == {"enabled": True} for r in results)
    assert content[-1]["text"].startswith("How many weeks of parental leave")
    assert "untrusted" in request["system"]


def test_chat_can_be_restricted_to_selected_documents(client, llm, sample_pdf):
    first = upload(client, sample_pdf, name="a.pdf").json()
    upload(client, sample_pdf, name="b.pdf")
    response = client.post(
        "/api/chat",
        headers=ALICE,
        json={"question": "expense claims", "document_ids": [first["id"]]},
    )
    sources = read_events(response)[0]["sources"]
    assert {s["filename"] for s in sources} == {"a.pdf"}


def test_chat_is_rate_limited_per_session(sample_pdf, llm):
    client = TestClient(make_app(llm=llm, chat_limit_per_hour=1))
    upload(client, sample_pdf)
    ask = {"question": "What are the core hours?"}
    assert client.post("/api/chat", headers=ALICE, json=ask).status_code == 200
    assert client.post("/api/chat", headers=ALICE, json=ask).status_code == 429


def test_chat_is_unavailable_without_an_api_key(sample_pdf):
    client = TestClient(make_app(llm=None))
    assert client.get("/api/health").json()["llm_configured"] is False
    upload(client, sample_pdf)
    response = client.post("/api/chat", headers=ALICE, json={"question": "hi there"})
    assert response.status_code == 503


def test_claude_errors_become_a_stream_error_event(sample_pdf):
    import anthropic
    import httpx2  # the HTTP library the Anthropic SDK is built on

    class FailingLLM(FakeLLM):
        def _stream(self, **kwargs):
            request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
            raise anthropic.RateLimitError(
                "rate limited", response=httpx2.Response(429, request=request), body=None
            )

    client = TestClient(make_app(llm=FailingLLM()))
    upload(client, sample_pdf)
    events = read_events(
        client.post("/api/chat", headers=ALICE, json={"question": "core hours?"})
    )
    assert events[0]["type"] == "sources"
    assert events[-1]["type"] == "error"
    assert "rate limited" in events[-1]["message"]
