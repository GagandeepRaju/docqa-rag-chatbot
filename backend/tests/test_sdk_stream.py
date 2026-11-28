"""Run stream_answer through the real Anthropic SDK.

A mock HTTP transport replays Messages API event streams, so these tests cover
what the stub in conftest.py cannot: that the request the SDK sends has the
expected shape, and that the SDK parses a stream into the events stream_answer
relies on.
"""

import asyncio
import json

import anthropic
import httpx2  # the HTTP library the Anthropic SDK is built on

from app.rag import stream_answer
from app.store import Hit

HIT = Hit(
    doc_id="abc",
    filename="handbook.pdf",
    page=2,
    chunk_index=0,
    sentences=[
        "Parental leave",
        "The company offers 16 weeks of paid leave.",
        "It can be taken in two blocks.",
    ],
    headings=[0],
    score=0.9,
)

MESSAGE_START = {
    "type": "message_start",
    "message": {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 321, "output_tokens": 1},
    },
}
MESSAGE_END = [
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 17},
    },
    {"type": "message_stop"},
]


def text_block(index: int, *pieces: str, cite: tuple[int, int] | None = None) -> list[dict]:
    """The events of one answer text block, optionally citing HIT's sentences."""
    block = {"type": "text", "text": ""}
    events: list[dict] = []
    if cite:
        block["citations"] = []
        start, end = cite
        events.append(
            {
                "type": "content_block_delta",
                "index": index,
                "delta": {
                    "type": "citations_delta",
                    "citation": {
                        "type": "search_result_location",
                        "cited_text": "".join(HIT.sentences[start:end]),
                        "source": "doc://abc/chunk/0",
                        "title": "handbook.pdf (page 2)",
                        "search_result_index": 0,
                        "start_block_index": start,
                        "end_block_index": end,
                    },
                },
            }
        )
    events += [
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": piece},
        }
        for piece in pieces
    ]
    return [
        {"type": "content_block_start", "index": index, "content_block": block},
        *events,
        {"type": "content_block_stop", "index": index},
    ]


def run(blocks: list[dict]) -> tuple[list[dict], dict]:
    """Replay the blocks through the SDK; return stream_answer's events and
    the request body the SDK sent."""
    sent: dict = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.update(json.loads(request.content))
        stream = [MESSAGE_START, *blocks, *MESSAGE_END]
        body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in stream)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=body.encode()
        )

    async def collect() -> list[dict]:
        client = anthropic.AsyncAnthropic(
            api_key="test-key",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        )
        return [
            event
            async for event in stream_answer(
                client,
                model="claude-haiku-5-5",
                max_tokens=256,
                question="How long is parental leave?",
                history=[],
                hits=[HIT],
            )
        ]

    return asyncio.run(collect()), sent


def citation(block: int, start: int, end: int) -> dict:
    return {"type": "citation", "block": block, "source": 0, "start": start, "end": end}


def text(block: int, value: str) -> dict:
    return {"type": "text", "block": block, "text": value}


def test_request_shape_and_a_cited_statement():
    events, sent = run(
        [
            *text_block(0, "New parents get "),
            *text_block(1, "16 weeks ", "of paid leave.", cite=(1, 2)),
        ]
    )
    assert events == [
        text(0, "New parents get "),
        citation(1, 1, 2),
        text(1, "16 weeks "),
        text(1, "of paid leave."),
        {
            "type": "done",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 321, "output_tokens": 17},
        },
    ]

    assert sent["stream"] is True
    assert sent["model"] == "claude-haiku-5-5"
    result, question = sent["messages"][0]["content"]
    assert result == {
        "type": "search_result",
        "source": "doc://abc/chunk/0",
        "title": "handbook.pdf (page 2)",
        "content": [{"type": "text", "text": s} for s in HIT.sentences],
        "citations": {"enabled": True},
    }
    assert question == {"type": "text", "text": "How long is parental leave?"}


def test_a_quotation_after_a_statement_is_folded_into_that_statement():
    # Seen with the live API: a statement, then the supporting passage repeated
    # word for word as its own cited block.
    events, _ = run(
        [
            *text_block(0, "New parents get 16 weeks, ", "in up to two blocks.\n\n"),
            *text_block(
                1,
                "The company offers 16 weeks ",
                "of paid leave. It can be taken ",
                "in two blocks.",
                cite=(1, 3),
            ),
        ]
    )
    assert events[:-1] == [
        text(0, "New parents get 16 weeks, "),
        text(0, "in up to two blocks.\n\n"),
        citation(0, 1, 3),  # moved onto the statement; the repeated text is gone
    ]


def test_a_quotation_that_completes_a_sentence_is_kept():
    events, _ = run(
        [
            *text_block(0, "The handbook says: the company offers "),
            *text_block(1, "The company offers 16 weeks of paid leave.", cite=(1, 2)),
        ]
    )
    # "offers " does not end a statement, so the cited block is the answer.
    assert events[:-1] == [
        text(0, "The handbook says: the company offers "),
        citation(1, 1, 2),
        text(1, "The company offers 16 weeks of paid leave."),
    ]


def test_a_statement_that_only_starts_like_its_source_is_not_lost():
    events, _ = run(
        [
            *text_block(0, "Here is the policy.\n"),
            *text_block(1, "The company offers ", "generous leave.", cite=(1, 2)),
        ]
    )
    # Held while it matched the source, then released whole once it diverged.
    assert events[:-1] == [
        text(0, "Here is the policy.\n"),
        citation(1, 1, 2),
        text(1, "The company offers generous leave."),
    ]


def test_a_quotation_with_nothing_before_it_is_the_answer():
    events, _ = run([*text_block(0, "It can be taken in two blocks.", cite=(2, 3))])
    assert events[:-1] == [
        citation(0, 2, 3),
        text(0, "It can be taken in two blocks."),
    ]
