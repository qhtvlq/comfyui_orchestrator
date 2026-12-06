import asyncio
import json

import httpx
import pytest

from orchestrator import openai_compatible
from orchestrator.ollama import OllamaError
from orchestrator.openai_compatible import OpenAICompatible


def run(coro):
    return asyncio.run(coro)


def test_chat_sends_openai_request_and_converts_response(monkeypatch):
    monkeypatch.setattr(openai_compatible.secrets, "get_api_key", lambda: "test-key")
    captured = {}

    async def handler(request):
        captured["url"] = str(request.url)
        captured["headers"] = request.headers
        captured["payload"] = json.loads(await request.aread())
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "Hello from cloud"}}
                ]
            },
        )

    client = OpenAICompatible(
        "https://api.example.test/v1/",
        transport=httpx.MockTransport(handler),
    )

    result = run(
        client.chat("test-model", [{"role": "user", "content": "Hello"}])
    )

    assert result == {"thinking": "", "content": "Hello from cloud"}
    assert captured["url"] == "https://api.example.test/v1/chat/completions"
    assert captured["headers"]["authorization"] == "Bearer test-key"
    assert captured["payload"] == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": False,
    }


def test_api_key_is_read_again_for_each_request(monkeypatch):
    current_key = ["first-key"]
    monkeypatch.setattr(
        openai_compatible.secrets,
        "get_api_key",
        lambda: current_key[0],
    )
    seen_keys = []

    async def handler(request):
        seen_keys.append(request.headers.get("authorization"))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}}]},
        )

    client = OpenAICompatible(
        "https://api.example.test/v1",
        transport=httpx.MockTransport(handler),
    )

    async def go():
        first = await client.chat("model-a", [{"role": "user", "content": "one"}])
        current_key[0] = "second-key"
        second = await client.chat("model-a", [{"role": "user", "content": "two"}])
        return first, second

    first, second = run(go())

    assert first["content"] == "ok"
    assert second["content"] == "ok"
    assert seen_keys == ["Bearer first-key", "Bearer second-key"]


def test_ollama_only_options_are_not_sent_and_supported_options_are_mapped(monkeypatch):
    monkeypatch.setattr(openai_compatible.secrets, "get_api_key", lambda: "")
    captured = {}

    async def handler(request):
        captured["payload"] = json.loads(await request.aread())
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "{}"}}]},
        )

    client = OpenAICompatible(
        "https://api.example.test/v1",
        transport=httpx.MockTransport(handler),
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    run(
        client.chat(
            "test-model",
            [{"role": "user", "content": "Return JSON"}],
            think=False,
            keep_alive="30m",
            options={
                "num_ctx": 8192,
                "num_predict": 2048,
                "temperature": 0.2,
                "top_p": 0.9,
            },
            fmt=schema,
        )
    )

    payload = captured["payload"]
    assert payload["max_tokens"] == 2048
    assert payload["temperature"] == 0.2
    assert payload["top_p"] == 0.9
    assert "num_ctx" not in payload
    assert "num_predict" not in payload
    assert "think" not in payload
    assert "keep_alive" not in payload
    assert payload["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "orchestrator_response",
            "strict": True,
            "schema": schema,
        },
    }


def test_http_error_becomes_ollama_error(monkeypatch):
    monkeypatch.setattr(openai_compatible.secrets, "get_api_key", lambda: "key")

    async def handler(request):
        return httpx.Response(401, text="invalid API key")

    client = OpenAICompatible(
        "https://api.example.test/v1",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(OllamaError, match="chat 401: invalid API key"):
        run(client.chat("model-a", [{"role": "user", "content": "hello"}]))


def test_invalid_json_response_becomes_ollama_error(monkeypatch):
    monkeypatch.setattr(openai_compatible.secrets, "get_api_key", lambda: "key")

    async def handler(request):
        return httpx.Response(200, content=b"not-json")

    client = OpenAICompatible(
        "https://api.example.test/v1",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(OllamaError, match="not valid JSON"):
        run(client.chat("model-a", [{"role": "user", "content": "hello"}]))


def test_missing_message_in_response_becomes_ollama_error(monkeypatch):
    monkeypatch.setattr(openai_compatible.secrets, "get_api_key", lambda: "key")

    async def handler(request):
        return httpx.Response(200, json={"choices": []})

    client = OpenAICompatible(
        "https://api.example.test/v1",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(OllamaError, match="missing choices"):
        run(client.chat("model-a", [{"role": "user", "content": "hello"}]))


def test_images_and_invalid_tools_are_rejected_before_request(monkeypatch):
    monkeypatch.setattr(openai_compatible.secrets, "get_api_key", lambda: "key")
    called = []

    async def handler(request):
        called.append(True)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}}]},
        )

    client = OpenAICompatible(
        "https://api.example.test/v1",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(OllamaError, match="image messages"):
        run(
            client.chat(
                "model-a",
                [{"role": "user", "content": "look", "images": ["abc"]}],
            )
        )

    with pytest.raises(OllamaError, match="function definition"):
        run(
            client.chat(
                "model-a",
                [{"role": "user", "content": "hello"}],
                tools=[{"type": "function"}],
            )
        )

    assert called == []
def test_normalize_schema_handles_nested_objects_without_mutating_original():
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "count": {"type": "integer"},
                    },
                    "required": ["label", "count"],
                },
            },
        },
        "required": ["name", "items"],
    }

    original = json.loads(json.dumps(schema))
    normalized = OpenAICompatible._normalize_schema(schema)

    assert normalized["additionalProperties"] is False
    assert normalized["properties"]["items"]["items"]["additionalProperties"] is False
    assert schema == original
    assert "additionalProperties" not in schema
    assert "additionalProperties" not in schema["properties"]["items"]["items"]


def test_normalize_schema_rejects_optional_object_properties():
    schema = {
        "type": "object",
        "properties": {
            "required_field": {"type": "string"},
            "optional_field": {"type": "string"},
        },
        "required": ["required_field"],
    }

    with pytest.raises(OllamaError, match="every object property to be required"):
        OpenAICompatible._normalize_schema(schema)


def test_existing_project_schemas_can_be_normalized():
    from orchestrator import critic, writing

    schemas = [
        critic.SCHEMA,
        critic.BOX_SCHEMA,
        critic.MERGE_SCHEMA,
        writing.CRITIQUE_SCHEMA,
        writing.ROUND2_SCHEMA,
        writing.ROUTE_SCHEMA,
        writing.WBRIEF_SCHEMA,
        writing.BIBLE_SCHEMA,
        writing.PLAN_SCHEMA,
        writing.FINAL_SCHEMA,
        writing.META_SCHEMA,
        writing.LEDGER_SCHEMA,
        writing.OUTLINE_SCHEMA,
        writing.SCENELIST_SCHEMA,
        writing.TEXT_FINDINGS_SCHEMA,
        writing.LINK_SCHEMA,
    ]

    for schema in schemas:
        normalized = OpenAICompatible._normalize_schema(schema)
        assert normalized["additionalProperties"] is False

def test_tools_are_preserved_in_openai_function_format():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "save_plan",
                "description": "Save the plan",
                "parameters": {
                    "type": "object",
                    "properties": {"title": {"type": "string"}},
                    "required": ["title"],
                },
            },
        }
    ]

    converted = OpenAICompatible._tools(tools)

    assert converted == tools
    assert converted is not tools


def test_messages_convert_tool_calls_and_match_duplicate_names_fifo():
    history = [
        {"role": "user", "content": "Update two shots"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "update_shot",
                        "arguments": {"shot_id": "s1"},
                    }
                },
                {
                    "function": {
                        "name": "update_shot",
                        "arguments": '{"shot_id":"s2"}',
                    }
                },
            ],
        },
        {"role": "tool", "tool_name": "update_shot", "content": "updated s1"},
        {"role": "tool", "tool_name": "update_shot", "content": "updated s2"},
    ]

    converted = OpenAICompatible._messages(history)

    calls = converted[1]["tool_calls"]
    assert len(calls) == 2
    assert calls[0]["id"] != calls[1]["id"]
    assert calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "update_shot"
    assert json.loads(calls[0]["function"]["arguments"]) == {"shot_id": "s1"}
    assert json.loads(calls[1]["function"]["arguments"]) == {"shot_id": "s2"}

    assert converted[2] == {
        "role": "tool",
        "tool_call_id": calls[0]["id"],
        "content": "updated s1",
    }
    assert converted[3] == {
        "role": "tool",
        "tool_call_id": calls[1]["id"],
        "content": "updated s2",
    }


def test_messages_reject_tool_result_without_matching_call():
    history = [
        {"role": "user", "content": "Hello"},
        {"role": "tool", "tool_name": "update_shot", "content": "done"},
    ]

    with pytest.raises(OllamaError, match="no matching tool call"):
        OpenAICompatible._messages(history)


def test_messages_reject_invalid_tool_arguments():
    history = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "update_shot",
                        "arguments": '{"shot_id":',
                    }
                }
            ],
        }
    ]

    with pytest.raises(OllamaError, match="tool arguments"):
        OpenAICompatible._messages(history)

def test_chat_sends_tools_and_converts_tool_call_response(monkeypatch):
    monkeypatch.setattr(openai_compatible.secrets, "get_api_key", lambda: "key")
    captured = {}

    async def handler(request):
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_remote_1",
                                    "type": "function",
                                    "function": {
                                        "name": "save_plan",
                                        "arguments": '{"title":"Opening"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    client = OpenAICompatible(
        "https://api.example.test/v1",
        transport=httpx.MockTransport(handler),
    )

    tools = [
        {
            "type": "function",
            "function": {
                "name": "save_plan",
                "description": "Save the plan",
                "parameters": {
                    "type": "object",
                    "properties": {"title": {"type": "string"}},
                    "required": ["title"],
                },
            },
        }
    ]

    result = run(
        client.chat(
            "model-a",
            [{"role": "user", "content": "Save the opening"}],
            tools=tools,
        )
    )

    assert captured["payload"]["tools"] == tools
    assert result["content"] == ""
    assert result["tool_calls"][0]["function"]["name"] == "save_plan"
    assert result["tool_calls"][0]["function"]["arguments"] == {
        "title": "Opening"
    }
async def collect_stream(stream):
    return [item async for item in stream]


def test_chat_stream_emits_text_deltas(monkeypatch):
    monkeypatch.setattr(openai_compatible.secrets, "get_api_key", lambda: "key")
    captured = {}

    async def handler(request):
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
                b'data: {"choices":[{"index":0,"delta":{"content":"Hello "}}]}\n\n'
                b'data: {"choices":[{"index":0,"delta":{"content":"world"}}]}\n\n'
                b'data: [DONE]\n\n'
            ),
        )

    client = OpenAICompatible(
        "https://api.example.test/v1",
        transport=httpx.MockTransport(handler),
    )

    result = run(
        collect_stream(
            client.chat_stream(
                "model-a",
                [{"role": "user", "content": "Say hello"}],
            )
        )
    )

    assert captured["payload"]["stream"] is True
    assert [item["message"]["content"] for item in result] == [
        "Hello ",
        "world",
    ]


def test_chat_stream_assembles_interleaved_tool_calls(monkeypatch):
    monkeypatch.setattr(openai_compatible.secrets, "get_api_key", lambda: "key")

    events = [
        {
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "save_",
                                "arguments": '{"title":',
                            },
                        },
                        {
                            "index": 1,
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "update_",
                                "arguments": '{"shot_id":',
                            },
                        },
                    ],
                },
            }],
        },
        {
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 1,
                            "function": {
                                "name": "shot",
                                "arguments": '"s1"}',
                            },
                        },
                        {
                            "index": 0,
                            "function": {
                                "name": "plan",
                                "arguments": '"Opening"}',
                            },
                        },
                    ],
                },
            }],
        },
    ]

    body = b"".join(
        b"data: " + json.dumps(event).encode("utf-8") + b"\n\n"
        for event in events
    ) + b"data: [DONE]\n\n"

    async def handler(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body,
        )

    client = OpenAICompatible(
        "https://api.example.test/v1",
        transport=httpx.MockTransport(handler),
    )

    result = run(
        collect_stream(
            client.chat_stream(
                "model-a",
                [{"role": "user", "content": "Update the plan and shot"}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "save_plan",
                            "parameters": {"type": "object"},
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "update_shot",
                            "parameters": {"type": "object"},
                        },
                    },
                ],
            )
        )
    )

    assert len(result) == 1
    calls = result[0]["message"]["tool_calls"]
    assert calls == [
        {
            "function": {
                "name": "save_plan",
                "arguments": {"title": "Opening"},
            }
        },
        {
            "function": {
                "name": "update_shot",
                "arguments": {"shot_id": "s1"},
            }
        },
    ]


def test_chat_stream_provider_error_becomes_ollama_error(monkeypatch):
    monkeypatch.setattr(openai_compatible.secrets, "get_api_key", lambda: "key")

    async def handler(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b'data: {"error":{"message":"model overloaded"}}\n\n'
            ),
        )

    client = OpenAICompatible(
        "https://api.example.test/v1",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(OllamaError, match="model overloaded"):
        run(
            collect_stream(
                client.chat_stream(
                    "model-a",
                    [{"role": "user", "content": "hello"}],
                )
            )
        )

def test_chat_stream_rejects_invalid_tool_arguments(monkeypatch):
    monkeypatch.setattr(openai_compatible.secrets, "get_api_key", lambda: "key")

    event = {
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": {
                        "name": "save_plan",
                        "arguments": '{"title":',
                    },
                }],
            },
        }],
    }

    body = (
        b"data: " + json.dumps(event).encode("utf-8") + b"\n\n"
        + b"data: [DONE]\n\n"
    )

    async def handler(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body,
        )

    client = OpenAICompatible(
        "https://api.example.test/v1",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(OllamaError, match="invalid tool arguments JSON"):
        run(
            collect_stream(
                client.chat_stream(
                    "model-a",
                    [{"role": "user", "content": "Save the plan"}],
                )
            )
        )
