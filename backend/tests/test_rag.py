from app.rag import build_messages, build_search_results
from app.store import Hit

HIT = Hit(
    doc_id="abc",
    filename="handbook.pdf",
    page=2,
    chunk_index=4,
    sentences=["Leave is 25 days.", "Carry over five days."],
    headings=[],
    score=0.9,
)


def test_search_results_split_chunks_into_citable_sentences():
    (block,) = build_search_results([HIT])
    assert block["type"] == "search_result"
    assert block["title"] == "handbook.pdf (page 2)"
    assert block["source"] == "doc://abc/chunk/4"
    assert block["citations"] == {"enabled": True}
    assert [b["text"] for b in block["content"]] == [
        "Leave is 25 days.",
        "Carry over five days.",
    ]


def test_messages_end_with_search_results_then_the_question():
    messages = build_messages("How much leave?", [], [HIT])
    assert len(messages) == 1
    content = messages[0]["content"]
    assert content[0]["type"] == "search_result"
    assert content[-1] == {"type": "text", "text": "How much leave?"}


def test_history_is_forced_to_alternate_and_start_with_the_user():
    history = [
        {"role": "assistant", "content": "stray assistant turn"},
        {"role": "user", "content": "first question"},
        {"role": "user", "content": "duplicate user turn"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "unanswered question"},
    ]
    messages = build_messages("next question", history, [HIT])
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[0]["content"] == "first question"
    assert messages[1]["content"] == "first answer"
