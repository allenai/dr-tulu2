"""Model-facing WebTerminal prompt and tool configuration."""
from dataclasses import dataclass, field
from typing import Literal

from dr_horizons.templates import resolve_resource_path


def read_instruction(path: str) -> str:
    text = resolve_resource_path(path).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Instruction file is empty: {path}")
    return text


@dataclass(frozen=True)
class PromptConfig:
    template_path: str | None = None
    final_warning_path: str | None = None


@dataclass(frozen=True)
class SearchConfig:
    interface: Literal["query_and_num_results", "query_only"] = "query_and_num_results"
    num_results: int = 10
    description_path: str | None = None

    def __post_init__(self):
        if self.interface not in {"query_and_num_results", "query_only"}:
            raise ValueError(f"Unknown search interface: {self.interface}")
        if type(self.num_results) is not int or self.num_results < 1:
            raise ValueError("search.num_results must be a positive integer")
        if self.interface == "query_and_num_results" and self.num_results != 10:
            raise ValueError("A fixed num_results requires the query_only search interface")


@dataclass(frozen=True)
class WebTerminalConfig:
    description_path: str | None = None


@dataclass(frozen=True)
class ToolsConfig:
    document_reference: Literal["url", "doc_id"] = "url"
    search: SearchConfig = field(default_factory=SearchConfig)
    webterminal: WebTerminalConfig = field(default_factory=WebTerminalConfig)

    def __post_init__(self):
        if self.document_reference not in {"url", "doc_id"}:
            raise ValueError(f"Unknown document_reference: {self.document_reference}")

    @classmethod
    def from_dict(cls, values: dict | None):
        values = dict(values or {})
        search = SearchConfig(**values.pop("search", {}))
        webterminal = WebTerminalConfig(**values.pop("webterminal", {}))
        return cls(search=search, webterminal=webterminal, **values)
