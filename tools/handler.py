"""
router-llama / tools/handler.py

Generic-format tool call support
─────────────────────────────────
llama-server can emit tool calls in two formats depending on model/build:

1. OpenAI JSON format (preferred, returned in message.tool_calls):
   {"type": "function", "function": {"name": "...", "arguments": "..."}, "id": "..."}

2. Generic text format (fallback, emitted inside message.content or
   message.reasoning_content when the JSON path is unavailable):
   <tool_call>
   <function=calculator>
   <parameter=expression>12847 * 9371

Tool call handler for processing LLM function calls.

This module handles the complete tool calling cycle:
1. Detect tool calls in LLM responses
2. Execute the requested tools
3. Format results as tool response messages
4. Re-query the LLM with tool results
5. Return final response to the user

Tool Call Flow:
    User → LLM (with tools) → Tool Call Response
                            ↓
                    Execute Tool(s)
                            ↓
                    Tool Result Messages
                            ↓
                    LLM (with results) → Final Response → User
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from .executors import execute_tool_call

logger = logging.getLogger(__name__)

# ── Tool result cache for deterministic tools ────────────────────────────────
# These tools always return the same result for the same arguments,
# so we can cache them to avoid redundant computation / API calls.
_DETERMINISTIC_TOOLS: frozenset[str] = frozenset({
    "calculator",
    "convert_units",
    "get_week_number",
    "calculate_date",
    "convert_timezone",
})

# Simple bounded cache: (tool_name, args_json) → result dict.
# Max 256 entries, LRU eviction.
_tool_cache: dict[tuple[str, str], dict] = {}
_TOOL_CACHE_MAX = 256


def _cache_key(name: str, arguments: dict) -> tuple[str, str]:
    """Stable cache key: tool name + sorted JSON of arguments."""
    return (name, json.dumps(arguments, sort_keys=True, ensure_ascii=False))


def _cache_get(key: tuple[str, str]) -> dict | None:
    return _tool_cache.get(key)


def _cache_put(key: tuple[str, str], result: dict) -> None:
    if len(_tool_cache) >= _TOOL_CACHE_MAX:
        # Evict oldest entry (first inserted)
        try:
            _tool_cache.pop(next(iter(_tool_cache)))
        except StopIteration:
            pass
    _tool_cache[key] = result

# ── Generic-format tool call helpers ─────────────────────────────────────────
# Matches one complete <tool_call>…</tool_call> block (non-greedy, DOTALL).
_GENERIC_BLOCK_RE = re.compile(
    r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_GENERIC_PARAM_RE = re.compile(
    r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)


def _text_has_generic_tool_calls(text: str) -> bool:
    """Return True if text contains at least one <tool_call> block."""
    return bool(_GENERIC_BLOCK_RE.search(text))


def _parse_generic_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse Generic-format tool calls from content/reasoning_content text."""
    results: list[dict[str, Any]] = []
    for call_match in _GENERIC_BLOCK_RE.finditer(text):
        func_name = call_match.group(1).strip()
        func_body = call_match.group(2)
        arguments: dict[str, Any] = {}
        for param_match in _GENERIC_PARAM_RE.finditer(func_body):
            param_name = param_match.group(1).strip()
            param_value = param_match.group(2).strip()
            try:
                arguments[param_name] = json.loads(param_value)
            except (json.JSONDecodeError, ValueError):
                arguments[param_name] = param_value
        results.append(
            {
                "id": f"generic_call_{len(results)}",
                "type": "function",
                "function": {
                    "name": func_name,
                    "arguments": json.dumps(arguments),
                },
            }
        )
    return results


def _strip_generic_tool_calls(text: str) -> str:
    """Remove all <tool_call>...</tool_call> blocks from text."""
    return _GENERIC_BLOCK_RE.sub("", text).strip()


class ToolCallHandler:
    """
    Handles LLM tool calling workflow.

    Responsible for:
    - Parsing tool calls from LLM responses
    - Executing tool functions
    - Formatting tool results
    - Managing the request/response cycle
    """

    def __init__(self, max_iterations: int = 5) -> None:
        """
        Initialize the tool call handler.

        Args:
            max_iterations: Maximum number of tool call iterations to prevent
                           infinite loops (default: 5)
        """
        self.max_iterations = max_iterations

    async def process_response(
        self,
        response: dict[str, Any],
        messages: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """
        Process an LLM response and handle any tool calls.

        Args:
            response: LLM response dictionary
            messages: Current message history

        Returns:
            Tuple of (final_response, updated_messages)
        """
        # Check if response contains tool calls
        if not self.has_tool_calls(response):
            return response, messages

        # Extract tool calls from response
        tool_calls = self.extract_tool_calls(response)

        if not tool_calls:
            return response, messages

        logger.info(f"Processing {len(tool_calls)} tool call(s)")

        # Add assistant message with tool calls to history
        assistant_message = self._create_assistant_message_with_tools(
            response, tool_calls
        )
        updated_messages = messages + [assistant_message]

        # Execute all tool calls
        tool_results = await self._execute_tool_calls(tool_calls)

        # Add tool result messages to history
        for result in tool_results:
            tool_message = self._create_tool_message(result)
            updated_messages.append(tool_message)

        return response, updated_messages

    def has_tool_calls(self, response: dict[str, Any]) -> bool:
        """
        Check if an LLM response contains tool calls.

        Detects both:
        - OpenAI JSON format  (message.tool_calls / message.function_call)
        - Generic text format (<tool_call>…</tool_call> in content or
          reasoning_content — emitted by llama-server when the Jinja template
          falls back to the generic handler)

        Args:
            response: LLM response dictionary

        Returns:
            True if the response contains tool calls, False otherwise
        """
        if not response or "choices" not in response:
            return False

        choices = response.get("choices", [])
        if not choices:
            return False

        first_choice = choices[0]
        message = first_choice.get("message", {})

        # Check for tool_calls field (OpenAI format)
        if "tool_calls" in message and message["tool_calls"]:
            return True

        # Check for function_call field (legacy format)
        if "function_call" in message and message["function_call"]:
            return True

        # Check for Generic text-format tool calls in content / reasoning
        for field in ("content", "reasoning_content"):
            val = message.get(field) or ""
            if _text_has_generic_tool_calls(val):
                return True

        return False

    def extract_tool_calls(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Extract tool calls from an LLM response.

        Args:
            response: LLM response dictionary

        Returns:
            List of tool call dictionaries
        """
        if not response or "choices" not in response:
            return []

        choices = response.get("choices", [])
        if not choices:
            return []

        first_choice = choices[0]
        message = first_choice.get("message", {})

        tool_calls = []

        # Extract tool_calls (OpenAI format)
        # ── Generic text-format tool calls ───────────────────────────────────
        # When the JSON tool_calls field is absent, check content and
        # reasoning_content for the Generic XML format.  Parse them and
        # normalise into the same structure used for the JSON path so the
        # rest of the loop treats both formats identically.
        if "tool_calls" not in message and "function_call" not in message:
            for field in ("content", "reasoning_content"):
                raw = message.get(field) or ""
                generic = _parse_generic_tool_calls(raw)
                if generic:
                    logger.debug(
                        "extract_tool_calls: found %d generic-format tool call(s) "
                        "in message.%s",
                        len(generic),
                        field,
                    )
                    return generic
            return []

        if "tool_calls" in message:
            for tc in message["tool_calls"]:
                # Two formats exist in the wild:
                #
                # New format (OpenAI-compatible, llama.cpp post-PR#18675):
                #   {"type": "function", "function": {"name": "...", "arguments": {...}}, "id": "..."}
                #   arguments may be a dict (object) or a JSON string.
                #
                # Old format (llama.cpp pre-PR#18675 / some GGUF builds):
                #   {"name": "...", "arguments": "..."}  — no "function" wrapper
                #
                if "function" in tc:
                    # New format
                    fn = tc["function"]
                    raw_args = fn.get("arguments", "{}")
                    tool_calls.append(
                        {
                            "id": tc.get("id", f"call_{len(tool_calls)}"),
                            "type": tc.get("type", "function"),
                            "function": {
                                "name": fn["name"],
                                # arguments may already be a dict (new llama.cpp)
                                # or a JSON string (OpenAI spec) — normalise to
                                # a JSON string so _execute_single_tool_call can
                                # handle both paths uniformly.
                                "arguments": (
                                    raw_args
                                    if isinstance(raw_args, str)
                                    else json.dumps(raw_args)
                                ),
                            },
                        }
                    )
                else:
                    # Old format — direct name/arguments at top level
                    raw_args = tc.get("arguments", "{}")
                    tool_calls.append(
                        {
                            "id": tc.get("id", f"call_{len(tool_calls)}"),
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": (
                                    raw_args
                                    if isinstance(raw_args, str)
                                    else json.dumps(raw_args)
                                ),
                            },
                        }
                    )

        # Extract function_call (legacy format)
        elif "function_call" in message:
            fc = message["function_call"]
            tool_calls.append(
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": fc["name"],
                        "arguments": fc["arguments"],
                    },
                }
            )

        return tool_calls

    async def _execute_tool_calls(
        self, tool_calls: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Execute multiple tool calls in parallel using asyncio.gather.

        Args:
            tool_calls: List of tool call dictionaries

        Returns:
            List of tool execution results (order preserved)
        """
        import asyncio

        if len(tool_calls) == 1:
            return [await self._execute_single_tool_call(tool_calls[0])]

        results = await asyncio.gather(
            *(self._execute_single_tool_call(tc) for tc in tool_calls),
            return_exceptions=False,
        )
        return list(results)

    async def _execute_single_tool_call(
        self, tool_call: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Execute a single tool call.

        Args:
            tool_call: Tool call dictionary

        Returns:
            Tool execution result with metadata
        """
        tool_id = tool_call.get("id", "call_unknown")
        function_info = tool_call.get("function", {})
        function_name = function_info.get("name", "")
        arguments_str = function_info.get("arguments", "{}")

        logger.debug(f"Executing tool: {function_name} (id={tool_id})")

        # Parse arguments
        try:
            if isinstance(arguments_str, str):
                arguments = json.loads(arguments_str)
            else:
                arguments = arguments_str
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse tool arguments: {e}")
            return {
                "tool_call_id": tool_id,
                "function_name": function_name,
                "success": False,
                "error": f"Invalid JSON arguments: {str(e)}",
                "content": json.dumps(
                    {
                        "success": False,
                        "error": f"Invalid JSON arguments: {str(e)}",
                    }
                ),
            }

        # Execute the tool (with caching for deterministic tools)
        try:
            cache_hit = False
            if function_name in _DETERMINISTIC_TOOLS:
                key = _cache_key(function_name, arguments)
                cached = _cache_get(key)
                if cached is not None:
                    result = cached
                    cache_hit = True
                    logger.debug(
                        "Tool cache HIT: %s(%s)", function_name, key[1][:80]
                    )

            if not cache_hit:
                result = await execute_tool_call(function_name, arguments)
                # Store in cache if deterministic and successful
                if (
                    function_name in _DETERMINISTIC_TOOLS
                    and result.get("success", True)
                ):
                    _cache_put(key, result)

            return {
                "tool_call_id": tool_id,
                "function_name": function_name,
                "success": result.get("success", True),
                "content": json.dumps(result, ensure_ascii=False),
                "result": result,
            }

        except Exception as e:
            logger.error(f"Tool execution failed for {function_name}: {e}")
            error_result = {
                "success": False,
                "error": str(e),
                "function_name": function_name,
            }
            return {
                "tool_call_id": tool_id,
                "function_name": function_name,
                "success": False,
                "error": str(e),
                "content": json.dumps(error_result, ensure_ascii=False),
            }

    def _create_assistant_message_with_tools(
        self, response: dict[str, Any], tool_calls: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """
        Create an assistant message with tool calls for message history.

        When the original response used the Generic text format the raw
        <tool_call>…</tool_call> blocks are stripped from content so the
        message history stays clean for the next LLM call.

        Args:
            response: Original LLM response
            tool_calls: Extracted tool calls (already normalised to JSON shape)

        Returns:
            Assistant message dictionary
        """
        message = response.get("choices", [{}])[0].get("message", {})
        raw_content = message.get("content") or ""

        # Strip Generic-format tool call blocks so the LLM does not see
        # duplicate/raw XML in subsequent turns.
        clean_content = _strip_generic_tool_calls(raw_content)

        assistant_message = {
            "role": "assistant",
            "content": clean_content,
            "tool_calls": tool_calls,
        }

        return assistant_message

    def _create_tool_message(self, tool_result: dict[str, Any]) -> dict[str, Any]:
        """
        Create a tool response message for message history.

        Args:
            tool_result: Tool execution result

        Returns:
            Tool message dictionary in OpenAI format
        """
        return {
            "role": "tool",
            "tool_call_id": tool_result["tool_call_id"],
            "name": tool_result["function_name"],
            "content": tool_result["content"],
        }


async def handle_tool_calls(
    response: dict[str, Any],
    messages: list[dict[str, Any]],
    llm_callable,
    max_iterations: int = 5,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Complete tool calling workflow - handles the full cycle until no more tool calls.

    This is the main entry point for tool call handling. It will:
    1. Check if the response contains tool calls
    2. Execute the tools
    3. Re-query the LLM with results
    4. Repeat until no more tool calls (or max_iterations reached)

    Args:
        response: Initial LLM response
        messages: Message history
        llm_callable: Async callable that takes messages and returns LLM response
                     Should have signature: async def(messages, **kwargs) -> dict
        max_iterations: Maximum tool call iterations (default: 5)

    Returns:
        Tuple of (final_response, final_messages).
        final_response — last LLM reply (no tool_calls when loop exited normally).
        final_messages — full message history including all tool calls and results;
                         callers can feed this directly into a streaming re-query to
                         let the model stream its answer after tool execution.

    Example:
        async def query_llm(messages, **kwargs):
            return await llm.chat_completions(messages, **kwargs)

        final_response, final_messages = await handle_tool_calls(
            response=initial_response,
            messages=conversation_history,
            llm_callable=query_llm,
        )
    """
    handler = ToolCallHandler(max_iterations=max_iterations)
    current_response = response
    current_messages = messages.copy()
    iteration = 0

    while handler.has_tool_calls(current_response) and iteration < max_iterations:
        iteration += 1
        logger.info(f"Tool call iteration {iteration}/{max_iterations}")

        # Extract and execute tool calls
        tool_calls = handler.extract_tool_calls(current_response)

        if not tool_calls:
            break

        # Add assistant message with tool calls
        assistant_message = handler._create_assistant_message_with_tools(
            current_response, tool_calls
        )
        current_messages.append(assistant_message)

        # Execute all tools
        tool_results = await handler._execute_tool_calls(tool_calls)

        # Add tool result messages
        for result in tool_results:
            tool_message = handler._create_tool_message(result)
            current_messages.append(tool_message)

        # Re-query LLM with updated messages
        try:
            current_response = await llm_callable(current_messages)
        except Exception as e:
            logger.error(f"Error re-querying LLM after tool execution: {e}")
            # Return error in response format
            error_response = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"Error processing tool results: {str(e)}",
                        },
                        "finish_reason": "error",
                    }
                ],
                "error": str(e),
            }
            return error_response, current_messages

    if iteration >= max_iterations:
        logger.warning(
            f"Reached maximum tool call iterations ({max_iterations}). "
            "Returning last response."
        )

    return current_response, current_messages


def should_inject_tools(request_body: dict[str, Any], tool_registry, agent_registry=None) -> bool:
    """Return True only when the router should inject and own tool execution.

    The router owns tool execution exclusively when the client sends NO tools.
    If the client already provides a tools list it owns the execution pipeline
    (OpenCode, MCP clients, any smart app) — injecting router tools into that
    list would produce tool calls the client cannot execute.

    False when any of:
    - Client already sent its own tools (client owns execution).
    - disable_tools: true is set by the caller.
    - No tools are enabled in the registry and no agents are available.
    """
    if request_body.get("tools"):
        return False
    if request_body.get("disable_tools", False):
        return False
    has_tools = bool(tool_registry.get_enabled_tools())
    has_agents = bool(agent_registry and agent_registry.get_all())
    return has_tools or has_agents


def _merge_tool_lists(
    client_tools: list[dict[str, Any]],
    router_tools: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge two OpenAI tool lists.

    Client tools take precedence — if a name already exists in the client list
    the router's version is silently skipped.  This lets callers override any
    router tool without duplicating entries in the payload.
    """
    client_names = {t.get("function", {}).get("name") for t in client_tools}
    merged = list(client_tools)
    for tool in router_tools:
        if tool.get("function", {}).get("name") not in client_names:
            merged.append(tool)
    return merged


def inject_tools(request_body: dict[str, Any], tool_registry, agent_registry=None) -> dict[str, Any]:
    """Inject router tools and agent tools into a bare request (no client tools).

    Behaviour:
    - Client already sent tools → return unchanged (client owns execution).
    - disable_tools=true → return unchanged.
    - No enabled tools and no agents → return unchanged.
    - Otherwise → inject router tools + agent tools + set tool_choice=auto.

    The _merge_tool_lists helper is intentionally NOT used here.  Merging
    router tools into a client tool list would make the LLM call tools that
    only the router can execute, which the client cannot handle.
    """
    if not should_inject_tools(request_body, tool_registry, agent_registry):
        return request_body

    # ── Dynamic tool selection ─────────────────────────────────────────
    # Extract the user's last message to score tool relevance.
    user_query = ""
    messages = request_body.get("messages", [])
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                user_query = content
            elif isinstance(content, list):
                # Multi-part content (text + images)
                user_query = " ".join(
                    p.get("text", "") for p in content if isinstance(p, dict)
                )
            break

    if user_query:
        router_tools = tool_registry.select_relevant_tools(user_query)
    else:
        router_tools = tool_registry.get_enabled_tools_schema()

    # Merge agent tool schemas (agent_<name> format)
    agent_tools = []
    if agent_registry:
        agent_tools = agent_registry.get_tool_schemas()

    all_tools = router_tools + agent_tools
    if not all_tools:
        return request_body

    updated = request_body.copy()
    updated["tools"] = all_tools
    updated.setdefault("tool_choice", "auto")

    logger.debug(
        "inject_tools: injected %d router tools + %d agent tools (dynamic selection)",
        len(router_tools),
        len(agent_tools),
    )
    return updated
