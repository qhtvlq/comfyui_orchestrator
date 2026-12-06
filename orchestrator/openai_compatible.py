"""OpenAI-compatible chat adapter with Ollama-compatible response objects."""
from __future__ import annotations

import contextlib
import json
import copy
import uuid
from collections import defaultdict, deque
from typing import Any, AsyncIterator

import httpx

from . import secrets
from .ollama import OllamaError


class OpenAICompatible:
    """Minimal async adapter for OpenAI-compatible chat completion APIs."""

    def __init__(
        self,
        base_url: str,
        *,
        pause=None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 120.0,
    ):
        base_url = base_url.strip().rstrip("/")
        if not base_url:
            raise ValueError("OpenAI-compatible base URL must not be empty")

        # Keep any path prefix such as /v1.
        self.url = base_url + "/chat/completions"
        self.pause = pause
        self.transport = transport
        self.timeout = timeout

    def _step(self):
        return self.pause.step() if self.pause else contextlib.nullcontext()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        # Read the key for every request so key changes take effect immediately.
        api_key = secrets.get_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    @staticmethod
    def _tools(tools: list[dict] | None) -> list[dict] | None:
        """Validate and copy the already-filtered Ollama function tools."""
        if tools is None:
            return None
        if not isinstance(tools, list):
            raise OllamaError("tools must be a list")

        converted = copy.deepcopy(tools)
        for tool in converted:
            if not isinstance(tool, dict) or tool.get("type") != "function":
                raise OllamaError("tool definition must have type=function")
            function = tool.get("function")
            if not isinstance(function, dict):
                raise OllamaError("tool function definition must be an object")
            if not isinstance(function.get("name"), str) or not function["name"]:
                raise OllamaError("tool function name must be a non-empty string")
            if not isinstance(function.get("parameters"), dict):
                raise OllamaError("tool function parameters must be a JSON schema object")
        return converted

    @staticmethod
    def _messages(messages: list[dict]) -> list[dict]:
        """Convert local history and pair tool results with transient call IDs."""
        converted = []
        pending: dict[str, deque] = defaultdict(deque)

        for message in messages:
            if not isinstance(message, dict):
                raise OllamaError("message must be an object")

            if message.get("images"):
                raise OllamaError(
                    "image messages are not supported by this adapter yet"
                )

            role = message.get("role")
            content = message.get("content", "")

            if not isinstance(content, str):
                raise OllamaError(
                    "message content must be text in this adapter version"
                )

            if role in {"system", "user"}:
                converted.append({"role": role, "content": content})
                continue

            if role == "assistant":
                result = {"role": "assistant", "content": content}
                calls = message.get("tool_calls") or []

                if not isinstance(calls, list):
                    raise OllamaError("assistant tool_calls must be a list")

                if calls:
                    openai_calls = []
                    for call in calls:
                        function = call.get("function") if isinstance(call, dict) else None
                        if not isinstance(function, dict):
                            raise OllamaError("invalid assistant tool call")

                        name = function.get("name")
                        if not isinstance(name, str) or not name:
                            raise OllamaError("tool call name must be a non-empty string")

                        arguments = function.get("arguments", {})
                        if isinstance(arguments, str):
                            try:
                                arguments = __import__("json").loads(arguments)
                            except ValueError as e:
                                raise OllamaError("invalid tool arguments JSON") from e

                        if not isinstance(arguments, dict):
                            raise OllamaError("tool arguments must be a JSON object")

                        call_id = "call_" + uuid.uuid4().hex
                        pending[name].append(call_id)
                        openai_calls.append({
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": __import__("json").dumps(
                                    arguments, ensure_ascii=False
                                ),
                            },
                        })

                    result["tool_calls"] = openai_calls

                converted.append(result)
                continue

            if role == "tool":
                name = message.get("tool_name")
                if not isinstance(name, str) or not name:
                    raise OllamaError("tool result has no valid tool_name")
                if not pending[name]:
                    raise OllamaError(
                        f"tool result for {name!r} has no matching tool call"
                    )

                converted.append({
                    "role": "tool",
                    "tool_call_id": pending[name].popleft(),
                    "content": content,
                })
                continue

            raise OllamaError(f"message role {role!r} is not supported yet")

        return converted

    @staticmethod
    def _options(options: dict | None) -> dict:
        """Translate the portable subset of Ollama options."""
        if not options:
            return {}

        result = {}
        for name in (
            "temperature",
            "top_p",
            "seed",
            "stop",
            "presence_penalty",
            "frequency_penalty",
        ):
            if name in options:
                result[name] = options[name]

        # Ollama uses num_predict; OpenAI-compatible APIs use max_tokens.
        num_predict = options.get("num_predict")
        if isinstance(num_predict, int) and num_predict > 0:
            result["max_tokens"] = num_predict

        # num_ctx and other Ollama-specific options are intentionally omitted.
        return result

    @staticmethod
    def _normalize_schema(fmt: dict) -> dict:
        """Prepare a copy of an Ollama schema for strict JSON Schema output."""
        schema = copy.deepcopy(fmt)

        def walk(node):
            if isinstance(node, dict):
                if node.get("type") == "object":
                    properties = node.get("properties", {})
                    if not isinstance(properties, dict):
                        raise OllamaError("schema object properties must be a dictionary")

                    required = node.get("required", [])
                    if not isinstance(required, list):
                        raise OllamaError("schema object required must be a list")

                    if set(required) != set(properties):
                        raise OllamaError(
                            "strict schema requires every object property to be required"
                        )

                    node["additionalProperties"] = False

                for value in node.values():
                    walk(value)

            elif isinstance(node, list):
                for value in node:
                    walk(value)

        walk(schema)
        return schema

    @staticmethod
    def _response_format(fmt: dict | None) -> dict | None:
        if fmt is None:
            return None

        if not isinstance(fmt, dict):
            raise OllamaError("response schema must be a dictionary")

        return {
            "type": "json_schema",
            "json_schema": {
                "name": "orchestrator_response",
                "strict": True,
                "schema": OpenAICompatible._normalize_schema(fmt),
            },
        }

    @staticmethod
    def _convert_response(data: dict) -> dict:
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise OllamaError(
                "invalid chat completion response: missing choices[0].message"
            ) from e

        if not isinstance(message, dict):
            raise OllamaError("invalid chat completion response: message is not an object")

        content = message.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise OllamaError(
                "invalid chat completion response: message content is not text"
            )

        result = {"thinking": "", "content": content}
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list):
            raise OllamaError("invalid chat completion response: tool_calls is not a list")

        if calls:
            converted_calls = []
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict):
                    raise OllamaError("invalid chat completion response: malformed tool call")

                name = function.get("name")
                if not isinstance(name, str) or not name:
                    raise OllamaError("invalid chat completion response: missing tool name")

                arguments = function.get("arguments", "{}")
                if isinstance(arguments, str):
                    try:
                        arguments = __import__("json").loads(arguments)
                    except ValueError as e:
                        raise OllamaError("invalid tool arguments JSON") from e

                if not isinstance(arguments, dict):
                    raise OllamaError("tool arguments must be a JSON object")

                converted_calls.append({
                    "function": {
                        "name": name,
                        "arguments": arguments,
                    }
                })

            result["tool_calls"] = converted_calls

        return result

    async def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        tools=None,
        think=None,
        options=None,
        keep_alive=None,
        fmt=None,
    ) -> dict:
        """Return an assistant message in the shape expected by existing callers."""
        converted_tools = self._tools(tools)
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._messages(messages),
            "stream": False,
        }

        if converted_tools is not None:
            payload["tools"] = converted_tools

        payload.update(self._options(options))

        response_format = self._response_format(fmt)
        if response_format is not None:
            payload["response_format"] = response_format

        # think, keep_alive and num_ctx are Ollama-specific and are not sent.
        try:
            async with self._step():
                async with httpx.AsyncClient(
                    transport=self.transport,
                    timeout=httpx.Timeout(self.timeout, connect=5.0),
                ) as client:
                    response = await client.post(
                        self.url,
                        json=payload,
                        headers=self._headers(),
                    )

            if response.status_code != 200:
                body = response.text[:500]
                raise OllamaError(
                    f"chat {response.status_code}: {body}"
                )

            try:
                data = response.json()
            except ValueError as e:
                raise OllamaError(
                    "chat response is not valid JSON"
                ) from e

            return self._convert_response(data)

        except OllamaError:
            raise
        except httpx.HTTPError as e:
            raise OllamaError(f"chat request failed: {e}") from e

    async def chat_stream(
        self,
        model: str,
        messages: list[dict],
        *,
        tools=None,
        think=None,
        options=None,
        keep_alive=None,
        fmt=None,
    ) -> AsyncIterator[dict]:
        """Stream text immediately and emit complete tool calls at the end."""
        converted_tools = self._tools(tools)
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._messages(messages),
            "stream": True,
        }

        if converted_tools is not None:
            payload["tools"] = converted_tools

        payload.update(self._options(options))

        response_format = self._response_format(fmt)
        if response_format is not None:
            payload["response_format"] = response_format

        # think, keep_alive and num_ctx are Ollama-specific and are not sent.
        tool_calls: dict[int, dict[str, str]] = {}

        try:
            async with self._step():
                async with httpx.AsyncClient(
                    transport=self.transport,
                    timeout=httpx.Timeout(self.timeout, connect=5.0),
                ) as client:
                    async with client.stream(
                        "POST",
                        self.url,
                        json=payload,
                        headers=self._headers(),
                    ) as response:
                        if response.status_code != 200:
                            body = (await response.aread()).decode(
                                errors="replace"
                            )
                            raise OllamaError(
                                f"chat {response.status_code}: {body[:500]}"
                            )

                        async for line in response.aiter_lines():
                            line = line.strip()
                            if not line or line.startswith(":"):
                                continue
                            if not line.startswith("data:"):
                                continue

                            data_text = line[5:].strip()
                            if data_text == "[DONE]":
                                break

                            try:
                                data = json.loads(data_text)
                            except ValueError as e:
                                raise OllamaError(
                                    "chat stream contains invalid JSON"
                                ) from e

                            if not isinstance(data, dict):
                                raise OllamaError(
                                    "chat stream event must be a JSON object"
                                )

                            if "error" in data:
                                raise OllamaError(str(data["error"]))

                            choices = data.get("choices", [])
                            if not isinstance(choices, list):
                                raise OllamaError(
                                    "chat stream choices must be a list"
                                )
                            if not choices:
                                continue

                            choice = choices[0]
                            if not isinstance(choice, dict):
                                raise OllamaError(
                                    "chat stream choice must be an object"
                                )

                            delta = choice.get("delta") or {}
                            if not isinstance(delta, dict):
                                raise OllamaError(
                                    "chat stream delta must be an object"
                                )

                            content = delta.get("content")
                            if content is not None:
                                if not isinstance(content, str):
                                    raise OllamaError(
                                        "chat stream content must be text"
                                    )
                                if content:
                                    yield {
                                        "message": {
                                            "thinking": "",
                                            "content": content,
                                        }
                                    }

                            fragments = delta.get("tool_calls") or []
                            if not isinstance(fragments, list):
                                raise OllamaError(
                                    "chat stream tool_calls must be a list"
                                )

                            for fragment in fragments:
                                if not isinstance(fragment, dict):
                                    raise OllamaError(
                                        "chat stream tool call must be an object"
                                    )

                                index = fragment.get("index")
                                if (
                                    not isinstance(index, int)
                                    or isinstance(index, bool)
                                    or index < 0
                                ):
                                    raise OllamaError(
                                        "chat stream tool call has an invalid index"
                                    )

                                entry = tool_calls.setdefault(
                                    index,
                                    {"id": "", "name": "", "arguments": ""},
                                )

                                call_id = fragment.get("id")
                                if call_id is not None:
                                    if not isinstance(call_id, str):
                                        raise OllamaError(
                                            "chat stream tool call ID must be text"
                                        )
                                    if entry["id"] and entry["id"] != call_id:
                                        raise OllamaError(
                                            "chat stream tool call ID changed"
                                        )
                                    entry["id"] = call_id

                                function = fragment.get("function") or {}
                                if not isinstance(function, dict):
                                    raise OllamaError(
                                        "chat stream tool function must be an object"
                                    )

                                name_part = function.get("name")
                                if name_part is not None:
                                    if not isinstance(name_part, str):
                                        raise OllamaError(
                                            "chat stream tool name must be text"
                                        )
                                    entry["name"] += name_part

                                arguments_part = function.get("arguments")
                                if arguments_part is not None:
                                    if not isinstance(arguments_part, str):
                                        raise OllamaError(
                                            "chat stream tool arguments must be text"
                                        )
                                    entry["arguments"] += arguments_part

            if tool_calls:
                converted_calls = []
                for index in sorted(tool_calls):
                    entry = tool_calls[index]
                    if not entry["name"]:
                        raise OllamaError(
                            "chat stream tool call is missing its function name"
                        )

                    raw_arguments = entry["arguments"] or "{}"
                    try:
                        arguments = json.loads(raw_arguments)
                    except ValueError as e:
                        raise OllamaError(
                            "invalid tool arguments JSON in chat stream"
                        ) from e

                    if not isinstance(arguments, dict):
                        raise OllamaError(
                            "streamed tool arguments must be a JSON object"
                        )

                    converted_calls.append({
                        "function": {
                            "name": entry["name"],
                            "arguments": arguments,
                        }
                    })

                yield {
                    "message": {
                        "thinking": "",
                        "content": "",
                        "tool_calls": converted_calls,
                    }
                }

        except OllamaError:
            raise
        except httpx.HTTPError as e:
            raise OllamaError(f"chat stream request failed: {e}") from e
