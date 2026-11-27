"""BrowseComp-Plus Verifiers harness for search and webterminal rollouts."""

from __future__ import annotations

import json
import math
import shlex
from collections.abc import Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import Any, cast

import verifiers as vf
from datasets import Dataset
from literegistry_tool_client import (
    FetchClient,
    SearchClient,
    TerminalExecutionClient,
    ToolClient,
    WebTerminalExecutionClient,
    terminal_output_to_tool_content,
)
from literegistry_tool_client.asset_store import WebAssetStore
from verifiers.types import ToolMessage

from drtulu2.document_references import DocumentReferenceError, DocumentReferences
from drtulu2.task_identity import annotate_dataset_rows
from drtulu2.templates import load_prompt_template, render_chat_template
from drtulu2.tool_metrics import TOOL_FAILURE_CATEGORIES, retrieval_metric, terminal_turn_tokens, tool_failure_category
from drtulu2.webterminal_config import PromptConfig, ToolsConfig, read_instruction


_COMMAND_CONTROL_SENTINELS = {
    "|": "\ue100",
    ";": "\ue101",
    "<": "\ue102",
    ">": "\ue103",
}


_COMMAND_SEPARATORS = frozenset({"|", "||", ";", ";;", "&&", "&", "(", ")"})


def _protect_quoted_command_controls(command: str) -> str:
    """Keep quoted regex/control characters out of pipeline-stage splitting."""

    result: list[str] = []
    quote: str | None = None
    escaped = False
    for character in command:
        if escaped:
            result.append(character)
            escaped = False
            continue
        if quote == '"' and character == "\\":
            result.append(character)
            escaped = True
            continue
        if character in {"'", '"'}:
            if quote is None:
                quote = character
            elif quote == character:
                quote = None
            result.append(character)
        elif quote is not None and character in _COMMAND_CONTROL_SENTINELS:
            result.append(_COMMAND_CONTROL_SENTINELS[character])
        else:
            result.append(character)
    return "".join(result)


def _terminal_command_stage_names(command: str) -> tuple[str, ...]:
    """Return executable names for terminal pipeline/semicolon stages."""

    if not isinstance(command, str) or not command.strip():
        return ()
    try:
        lexer = shlex.shlex(
            _protect_quoted_command_controls(command),
            posix=True,
            punctuation_chars="|;&()",
        )
        lexer.whitespace_split = True
        lexer.commenters = ""
        tokens = list(lexer)
    except ValueError:
        # Invalid quoting is rejected by the terminal. Retain only its
        # unambiguous leading stage rather than inventing commands from regexes.
        prefix = command.strip().split(maxsplit=1)
        return (Path(prefix[0]).name,) if prefix else ()

    names: list[str] = []
    at_stage_start = True
    for raw_token in tokens:
        token = raw_token
        for character, sentinel in _COMMAND_CONTROL_SENTINELS.items():
            token = token.replace(sentinel, character)
        is_separator = token in _COMMAND_SEPARATORS or (
            token and all(character in "|;&()" for character in token)
        )
        if is_separator:
            at_stage_start = True
        elif at_stage_start:
            names.append(Path(token).name)
            at_stage_start = False
    return tuple(names)


def _error_output(tool_name: str, exc: Exception) -> dict[str, Any]:
    return {
        "success": False,
        "stdout": "",
        "stderr": f"{tool_name} execution request failed: {type(exc).__name__}: {exc}",
        "exit_code": 1,
        "error_type": getattr(exc, "error_type", None),
    }


_MODEL_CAUSED_HTTP_STATUSES = (400, 422)


def _exception_is_model_caused(exc: Exception) -> bool:
    """Separate bad tool requests from transport and service failures."""
    if getattr(exc, "error_type", None) in {
        "input_limit", "output_limit", "fetch", "timeout", "service", "command_unavailable",
    }:
        return False
    if isinstance(exc, (TypeError, ValueError)):
        return True
    detail = f" {exc} "
    return any(
        f" HTTP {status} " in detail for status in _MODEL_CAUSED_HTTP_STATUSES
    )


def _tool_stderr_is_model_error(
    tool_name: str,
    arguments: Mapping[str, Any],
    output: Mapping[str, Any],
    *,
    request_model_caused: bool,
) -> bool:
    """Whether stderr reflects the model's command rather than infrastructure."""
    stderr = str(output.get("stderr") or "").strip()
    if not stderr or not request_model_caused:
        return False
    if output.get("error_type") in {
        "input_limit", "output_limit", "fetch", "timeout", "service", "command_unavailable",
    }:
        return False
    if output.get("invalid_document_reference") is True:
        return True
    if tool_name == "terminal":
        command_stages = _terminal_command_stage_names(
            str(arguments.get("command") or "")
        )
        # URL existence is itself evidence. A well-formed browse probe that
        # returns 404 or another fetch stderr is not a command-syntax mistake.
        if command_stages[:1] == ("browse",):
            return False
        if stderr.casefold().startswith("required command is unavailable:"):
            return False
    return True


_tool_outcomes: ContextVar[dict | None] = ContextVar("webterminal_tool_outcomes", default=None)


async def _observed_call(name, execute, **kwargs):
    outcomes = _tool_outcomes.get()
    counters = outcomes[name] if outcomes is not None else None
    if counters is not None:
        counters["calls"] += 1
    try:
        result = await execute(**kwargs)
    except Exception as error:
        if counters is not None:
            counters["failures"] += 1
            key = f"{tool_failure_category(error=error)}_failures"
            counters[key] = counters.get(key, 0) + 1
        raise
    if counters is not None and (not isinstance(result, Mapping) or result.get("success") is False):
        counters["failures"] += 1
        key = f"{tool_failure_category(result=result)}_failures"
        counters[key] = counters.get(key, 0) + 1
    return result


FINAL_TOOL_CALL_WARNING = """IMPORTANT: This was your last allowed tool call.
Do not call another tool. Give your final report now, with
supporting source URLs, then finish with a fenced JSON block exactly like:
```json
{"answer": "your short canonical answer"}
```"""


def _search_results(output: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    data = output.get("data") or {}
    if not isinstance(data, Mapping):
        return []
    results = data.get("organic") or data.get("results") or []
    if not isinstance(results, list):
        return []
    return [item for item in results if isinstance(item, Mapping)]


def _format_search_output(output: Mapping[str, Any], documents: DocumentReferences | None = None) -> str:
    results = _search_results(output)
    if not results:
        return json.dumps(dict(output), ensure_ascii=False)
    rendered: list[str] = []
    for result in results:
        title = str(result.get("title") or "Untitled result").strip()
        snippet = str(result.get("snippet") or result.get("description") or "").strip()
        url = str(result.get("link") or result.get("url") or "").strip()
        lines = [f"**{title}**"]
        if snippet:
            lines.append(snippet)
        if url:
            lines.append(f"ID: {documents.register(url)}" if documents is not None else f"Source: {url}")
        rendered.append("\n".join(lines))
    return "\n\n".join(rendered)


class BrowseCompEnvironment(vf.StatefulToolEnv):
    """Stateful research environment backed by concrete async tool clients."""

    _MODEL_CAUSED_TERMINAL_STDERR_COUNT_STATE_KEY = "search_agent_model_caused_terminal_stderr_count"
    _ASSET_STORE_STATE_KEY = "search_agent_asset_store"
    _DOCUMENTS_STATE_KEY = "search_agent_document_references"
    _TOOL_CALL_COUNT_STATE_KEY = "search_agent_tool_call_count"
    _FINAL_WARNING_SENT_STATE_KEY = "search_agent_final_warning_sent"
    _TOKEN_BUDGET_WARNING_SENT_STATE_KEY = "search_agent_token_budget_warning_sent"
    _TURN_BUDGET_WARNING_SENT_STATE_KEY = "search_agent_turn_budget_warning_sent"

    def __init__(
        self,
        *,
        search_client: ToolClient,
        webterminal_client: ToolClient,
        max_turns: int = 10,
        max_tool_calls: int = 20,
        final_tool_call_warning: str = FINAL_TOOL_CALL_WARNING,
        tools_config: ToolsConfig | None = None,
        token_budget_warning_fraction: float | None = None,
        turn_budget_warning_fraction: float | None = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(search_client, ToolClient):
            raise TypeError("search_client must be a ToolClient")
        if not isinstance(webterminal_client, ToolClient):
            raise TypeError("webterminal_client must be a ToolClient")
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be at least 1")
        self.tools_config = tools_config or ToolsConfig()
        self.search_client = search_client
        self.webterminal_client = webterminal_client
        self.max_tool_calls = int(max_tool_calls)
        self.final_tool_call_warning = final_tool_call_warning
        self.token_budget_warning_fraction = self._validate_warning_fraction(
            token_budget_warning_fraction,
            "token_budget_warning_fraction",
        )
        self.turn_budget_warning_fraction = self._validate_warning_fraction(
            turn_budget_warning_fraction,
            "turn_budget_warning_fraction",
        )
        super().__init__(
            tools=[],
            max_turns=max_turns,
            **kwargs,
        )
        if self.tools_config.search.interface == "query_only":
            async def search(query: str, documents: DocumentReferences | None = None) -> str:
                """Find candidate web sources for a query.

                Args:
                    query: Focused web search query.
                """
                return await self._search(query, self.tools_config.search.num_results, documents)

            self.add_tool(search, args_to_skip=["documents"])
        else:
            self.add_tool(self.search, args_to_skip=["documents"])
        self.add_tool(self.webterminal, args_to_skip=["asset_store", "documents"])
        for index, definition in enumerate(self.tool_defs):
            description_path = getattr(self.tools_config, definition.name).description_path
            description = definition.description
            if self.tools_config.document_reference == "doc_id":
                description = {
                    "search": "Find candidate documents for a query. Titles and snippets are leads, not verified "
                    "evidence. Results include stable document IDs such as doc1. Inspect them with webterminal.",
                    "webterminal": "Open a document ID returned by search and inspect its content. Use browse doc1 "
                    "or a focused pipeline such as browse doc1 | rg -n -i pattern. Only IDs from this rollout "
                    "are accepted; URLs are not browse targets.",
                }[definition.name]
            if description_path:
                description = read_instruction(description_path)
            self.tool_defs[index] = definition.model_copy(update={"description": description})
        for tool in ("search", "webterminal"):
            for field in ("calls", "failures", *(f"{category}_failures" for category in TOOL_FAILURE_CATEGORIES)):
                self.tool_monitor_rubric.add_metric(retrieval_metric(tool, field))
        self.tool_monitor_rubric.add_metric(terminal_turn_tokens)

    @staticmethod
    def _validate_warning_fraction(value: float | None, name: str) -> float | None:
        if value is None:
            return None
        fraction = float(value)
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"{name} must be in (0, 1]")
        return fraction

    @vf.stop(priority=50)
    async def stop_after_tool_budget(self, state: vf.State) -> bool:
        """Reject an additional tool turn once the tool-call budget is spent.

        The final allowed call itself is executed and receives the warning below;
        this hook then still permits one ordinary assistant final-answer turn.
        """
        trajectory = state.get("trajectory") or []
        if not trajectory:
            return False
        completion = trajectory[-1].get("completion") or []
        if not completion:
            return False
        last_message = completion[-1]
        tool_calls = getattr(last_message, "tool_calls", None)
        return bool(tool_calls) and int(
            state.get(self._TOOL_CALL_COUNT_STATE_KEY) or 0
        ) >= self.max_tool_calls

    def record_webterminal_result(
        self,
        state: vf.State,
        tool_args: Mapping[str, Any],
        output: Mapping[str, Any] | None,
        error: Exception | None,
    ) -> None:
        """Count model-caused stderr, excluding fetch and service failures."""
        if output is None:
            if error is None:
                return
            raw_output = _error_output("terminal", error)
            request_model_caused = _exception_is_model_caused(error)
        else:
            raw_output = dict(output)
            request_model_caused = True
        if _tool_stderr_is_model_error(
            "terminal",
            tool_args,
            raw_output,
            request_model_caused=request_model_caused,
        ):
            state[self._MODEL_CAUSED_TERMINAL_STDERR_COUNT_STATE_KEY] = (
                int(
                    state.get(
                        self._MODEL_CAUSED_TERMINAL_STDERR_COUNT_STATE_KEY,
                    )
                    or 0
                )
                + 1
            )

    def _budget_warning(self, state: vf.State) -> str:
        """Return one-time near-exhaustion notices for the next tool response."""
        warnings: list[str] = []
        token_fraction = getattr(self, "token_budget_warning_fraction", None)
        token_limit = int(getattr(self, "max_total_completion_tokens", -1) or -1)
        if (
            token_fraction is not None
            and token_limit > 0
            and not state.get(self._TOKEN_BUDGET_WARNING_SENT_STATE_KEY)
        ):
            usage = self.get_state_usage(state)
            used_tokens = 0.0 if usage is None else float(usage["output_tokens"])
            remaining_tokens = max(0, token_limit - math.ceil(used_tokens))
            if remaining_tokens <= math.floor(token_limit * token_fraction):
                state[self._TOKEN_BUDGET_WARNING_SENT_STATE_KEY] = True
                warnings.append(
                    "[TOKEN BUDGET EXCEEDED] You are in the final 10% of the total "
                    f"completion-token budget ({remaining_tokens:,} of {token_limit:,} "
                    "tokens remain). You should now do your best to compose the final "
                    "answer."
                )

        turn_fraction = getattr(self, "turn_budget_warning_fraction", None)
        max_turns = int(getattr(self, "max_turns", -1) or -1)
        if (
            turn_fraction is not None
            and max_turns > 0
            and not state.get(self._TURN_BUDGET_WARNING_SENT_STATE_KEY)
        ):
            turns_used = len(state.get("trajectory") or [])
            remaining_turns = max(0, max_turns - turns_used)
            threshold = max(1, math.floor(max_turns * turn_fraction))
            if remaining_turns <= threshold:
                state[self._TURN_BUDGET_WARNING_SENT_STATE_KEY] = True
                warnings.append(
                    "IMPORTANT: You are in the final 10% of the turn budget "
                    f"({remaining_turns} of {max_turns} assistant turns remain). "
                    "Finish gathering essential evidence and prepare your final answer."
                )
        return "\n\n".join(warnings)

    async def env_response(self, messages, state, **kwargs):
        info = dict(state.get("info") or {})
        state["info"] = info
        outcomes = info.setdefault("tool_outcomes", {
            tool: {"calls": 0, "failures": 0} for tool in ("search", "webterminal")
        })
        token = _tool_outcomes.set(outcomes)
        try:
            return await self._env_response(messages, state, **kwargs)
        finally:
            _tool_outcomes.reset(token)

    async def _env_response(
        self, messages: vf.Messages, state: vf.State, **kwargs: Any
    ) -> vf.Messages:
        """Execute calls, cap the total at ``max_tool_calls``, and warn on the last."""
        last_message = cast(vf.AssistantMessage, messages[-1])
        assert last_message.tool_calls is not None
        tool_messages: list[ToolMessage] = []
        for tool_call in last_message.tool_calls:
            tool_call_id = tool_call.id
            executed = int(state.get(self._TOOL_CALL_COUNT_STATE_KEY) or 0)
            if executed >= self.max_tool_calls:
                # Parallel batches still need one response per call at the boundary.
                tool_messages.append(ToolMessage(
                    role="tool",
                    content=f"Tool not executed: tool-call budget exhausted. {self.final_tool_call_warning}",
                    tool_call_id=tool_call_id,
                ))
                continue
            try:
                tool_name = tool_call.name
                tool_args = json.loads(tool_call.arguments)
                if not isinstance(tool_args, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                tool_args = self.update_tool_args(
                    tool_name, tool_args, messages, state, **kwargs
                )
            except Exception as exc:
                if self._should_stop_for_error(exc):
                    raise vf.ToolParseError from exc
                tool_messages.append(
                    ToolMessage(
                        role="tool",
                        content=self.error_formatter(exc),
                        tool_call_id=tool_call_id,
                    )
                )
                continue

            call_number = executed + 1
            state[self._TOOL_CALL_COUNT_STATE_KEY] = call_number
            raw_webterminal_output: Mapping[str, Any] | None = None
            try:
                if tool_name == "webterminal":
                    output = await _observed_call("webterminal", self._execute_webterminal,
                        asset_store=tool_args["asset_store"],
                        command=tool_args["command"],
                        documents=tool_args.get("documents"),
                    )
                    if not isinstance(output, Mapping):
                        raise TypeError("webterminal client returned a non-object response")
                    raw_webterminal_output = dict(output)
                    tool_message = ToolMessage(
                        role="tool",
                        content=terminal_output_to_tool_content(raw_webterminal_output),
                        tool_call_id=tool_call_id,
                    )
                else:
                    tool_message = await self.call_tool(
                        tool_name,
                        tool_args,
                        tool_call_id,
                    )
            except Exception as exc:
                if tool_name == "webterminal":
                    self.record_webterminal_result(
                        state,
                        tool_args,
                        output=None,
                        error=exc,
                    )
                if self._should_stop_for_error(exc):
                    raise vf.ToolCallError from exc
                tool_message = ToolMessage(
                    role="tool",
                    content=self.error_formatter(exc),
                    tool_call_id=tool_call_id,
                )
            else:
                if tool_name == "webterminal":
                    self.record_webterminal_result(
                        state,
                        tool_args,
                        output=raw_webterminal_output,
                        error=None,
                    )
            budget_warning = self._budget_warning(state)
            if budget_warning:
                tool_message.content = f"{tool_message.content}\n\n{budget_warning}"
            if call_number == self.max_tool_calls:
                state[self._FINAL_WARNING_SENT_STATE_KEY] = True
                tool_message.content = (
                    f"{tool_message.content}\n\n{self.final_tool_call_warning}"
                )
            tool_messages.append(tool_message)
        return tool_messages

    async def search(
        self, query: str, num_results: int = 10, documents: DocumentReferences | None = None,
    ) -> str:
        """Find candidate web sources for a query.

        Use this for discovery. The returned titles and snippets help select
        candidate URLs, but must not be treated as verified source evidence.

        Args:
            query: Focused web search query.
            num_results: Maximum number of candidate results to return.
        """
        return await self._search(query, num_results, documents)

    async def _search(
        self, query: str, num_results: int, documents: DocumentReferences | None = None,
    ) -> str:
        if self.tools_config.document_reference == "doc_id" and documents is None:
            raise ValueError("Document-ID search requires rollout-local document state")
        output = await _observed_call("search", self.search_client.execute,
            query=query,
            num_results=num_results,
        )
        if not isinstance(output, Mapping):
            raise TypeError("search client returned a non-object response")
        return _format_search_output(output, documents)

    async def _execute_webterminal(self, *, command, asset_store, documents=None):
        if self.tools_config.document_reference == "doc_id":
            if documents is None:
                raise ValueError("Document-ID browsing requires rollout-local document state")
            try:
                command = documents.resolve_command(command)
            except DocumentReferenceError as exc:
                return {
                    "success": False, "stdout": "", "stderr": str(exc), "exit_code": 1,
                    "invalid_document_reference": True,
                }
        return await self.webterminal_client.execute(asset_store=asset_store, command=command)

    async def webterminal(
        self, command: str, asset_store: WebAssetStore | None = None, documents: DocumentReferences | None = None,
    ) -> str:
        """Open a source URL and inspect its page contents with a terminal pipeline.

        Use this after search: a search snippet is only a lead. Inspect the
        source itself with commands such as `browse <url> | rg -n -i pattern`.

        Args:
            command: A `browse <url>` command, optionally followed by a pipeline.
            asset_store: Page cache to reuse. Direct calls create a fresh cache when omitted.
        """
        if asset_store is None:
            asset_store = WebAssetStore()
        output = await _observed_call("webterminal", self._execute_webterminal,
            asset_store=asset_store,
            command=command,
            documents=documents,
        )
        if not isinstance(output, dict):
            raise TypeError("webterminal client returned a non-object response")
        return terminal_output_to_tool_content(output)

    def update_tool_args(
        self,
        tool_name: str,
        tool_args: dict,
        messages: vf.Messages,
        state: vf.State,
        **kwargs: Any,
    ) -> dict:
        """Inject hidden state needed by WebTerminal for this rollout."""
        del messages, kwargs
        updated = dict(tool_args)
        # Hidden arguments are owned by the environment, never by model JSON.
        updated.pop("documents", None)
        if self.tools_config.document_reference == "doc_id" and tool_name in {"search", "webterminal"}:
            if self._DOCUMENTS_STATE_KEY not in state:
                info = state.get("info")
                if info is None:
                    state["info"] = info = {}
                urls = info.setdefault("document_references", {})
                state[self._DOCUMENTS_STATE_KEY] = DocumentReferences(urls)
            updated["documents"] = state[self._DOCUMENTS_STATE_KEY]
        if tool_name == "webterminal":
            updated["asset_store"] = state.setdefault(
                self._ASSET_STORE_STATE_KEY,
                WebAssetStore(),
            )
        return updated


ASSETS = Path(__file__).resolve().parent
BROWSECOMP_CONFIG = ASSETS / "configs" / "browsecomp-plus.json"


def environment_args(prompt_dir: Path) -> dict:
    args = json.loads(BROWSECOMP_CONFIG.read_text())["environment"]["args"]
    args["prompt"] = {
        "template_path": str(prompt_dir / "prompt.json"),
        "final_warning_path": str(prompt_dir / "final-warning.txt"),
    }
    for name, tool in args["tools"].items():
        tool["description_path"] = str(prompt_dir / f"{name}-description.txt")
    return args


def load_environment(
    dataset: str | Path,
    search_server_url: str = "http://127.0.0.1:1214/search",
    terminal_server_url: str = "http://127.0.0.1:1214/terminal",
    **overrides,
) -> BrowseCompEnvironment:
    """Load local question JSONL and expose search and webterminal tools to Verifiers."""
    args = environment_args(ASSETS / "prompts")
    args.update(overrides)
    return _build_environment(str(dataset), search_server_url, terminal_server_url, **args)


def _build_environment(
    dataset, search_server_url, terminal_server_url, prompt, tools, local_search_model_path,
    max_turns, max_tool_calls, terminal_truncation, timeout, max_retries,
    token_budget_warning_fraction, turn_budget_warning_fraction, rubric=None, prepared_dataset=None, **kwargs,
):
    prompt_config = PromptConfig(**prompt)
    template = load_prompt_template(prompt_config.template_path)
    final_warning = read_instruction(prompt_config.final_warning_path)
    tools_config = ToolsConfig.from_dict(tools)
    if prepared_dataset is None:
        with Path(dataset).open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        for row in annotate_dataset_rows(rows, dataset):
            row["prompt"] = render_chat_template(template, question=row["question"])
        prepared_dataset = Dataset.from_list(rows)
    if max_tool_calls < 1 or max_turns < max_tool_calls + 1:
        raise ValueError("Reserve a final-answer turn after the tool-call budget")
    terminal = TerminalExecutionClient(
        terminal_server_url,
        timeout=timeout,
        max_retries=max_retries,
        truncation=terminal_truncation,
    )
    return BrowseCompEnvironment(
        dataset=prepared_dataset,
        search_client=SearchClient(
            search_server_url,
            model_path=local_search_model_path,
            timeout=timeout,
            max_retries=max_retries,
        ),
        webterminal_client=WebTerminalExecutionClient(
            terminal,
            # Pages come from the retrieval service's url mode, uncapped; the terminal's
            # ``truncation`` bounds what the model sees.
            FetchClient(
                local_search_server_url=search_server_url,
                local_search_model_path=local_search_model_path,
                timeout=timeout,
                max_retries=max_retries,
            ),
        ),
        tools_config=tools_config,
        final_tool_call_warning=final_warning,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        token_budget_warning_fraction=token_budget_warning_fraction,
        turn_budget_warning_fraction=turn_budget_warning_fraction,
        rubric=rubric if rubric is not None else vf.Rubric(),
        score_rollouts=rubric is not None,
    )
