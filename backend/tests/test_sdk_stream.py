"""Run stream_answer through the real Anthropic SDK.

A mock HTTP transport replays a Messages API event stream that contains a
citation, so this covers what the stub in conftest.py cannot: that the request
the SDK sends has the expected shape, and that the SDK parses the stream into
the events stream_answer relies on.
"""

import asyncio
import json

import anthropic
import httpx2  # the HTTP library the Anthropic SDK is built on

from app.rag import stream_answer
from app.store import Hit

STREAM = [
    {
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
    },
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "New parents get "},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {"type": "text", "text": "", "citations": []},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {
            "type": "citations_delta",
            "citation": {
                "type": "search_result_location",
                "cited_text": "Leave is 16 weeks.",
                "source": "doc://abc/chunk/0",
                "title": "handbook.pdf (page 2)",
                "search_result_index": 0,
                "start_block_index": 1,
                "end_block_index": 2,
            },
        },
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "text_delta", "text": "16 weeks of leave."},
    },
    {"type": "content_block_stop", "index": 1},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 17},
    },
    {"type": "message_stop"},
]


def test_stream_answer_with_the_real_sdk():
    sent = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.update(json.loads(request.content))
        body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in STREAM)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=body.encode()
        )

    async def run() -> list[dict]:
        client = anthropic.AsyncAnthropic(
            api_key="test-key",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        )
        hit = Hit(
            doc_id="abc",
            filename="handbook.pdf",
            page=2,
            chunk_index=0,
            sentences=["Parental leave", "Leave is 16 weeks."],
            headings=[0],
            score=0.9,
        )
        return [
            event
            async for event in stream_answer(
                client,
                model="claude-haiku-5-5",
                max_tokens=256,
                question="How long is parental leave?",
                history=[],
                hits=[hit],
            )
        ]

    events = asyncio.run(run())
    assert events == [
        {"type": "text", "block": 0, "text": "New parents get "},
        {"type": "citation", "block": 1, "source": 0, "start": 1, "end": 2},
        {"type": "text", "block": 1, "text": "16 weeks of leave."},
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
        "content": [
            {"type": "text", "text": "Parental leave"},
            {"type": "text", "text": "Leave is 16 weeks."},
        ],
        "citations": {"enabled": True},
    }
    assert question == {"type": "text", "text": "How long is parental leave?"}
