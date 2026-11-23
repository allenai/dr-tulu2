"""Serialization and cache helpers for BrowseComp judgments."""

import dataclasses
import json
import tempfile
import types
from collections import Counter
from pathlib import Path
from typing import Any, Union, get_args, get_origin


def coerce_loaded_value(field_type: Any, value: Any) -> Any:
    if value is None:
        return None

    origin = get_origin(field_type)
    args = get_args(field_type)
    if origin in (types.UnionType, Union):
        non_none_args = [arg for arg in args if arg is not type(None)]
        for arg in non_none_args:
            if dataclasses.is_dataclass(arg):
                return dataclass_from_dict(arg, value)
        return value

    if dataclasses.is_dataclass(field_type):
        return dataclass_from_dict(field_type, value)
    if origin is list:
        item_type = args[0]
        return [coerce_loaded_value(item_type, item) for item in value]
    if origin is dict:
        return value
    return value


def dataclass_from_dict(dataclass_type: type[Any], data: dict[str, Any]) -> Any:
    if not dataclasses.is_dataclass(dataclass_type):
        raise TypeError(f"Expected dataclass type, got {dataclass_type}")

    kwargs: dict[str, Any] = {}
    for field in dataclasses.fields(dataclass_type):
        kwargs[field.name] = coerce_loaded_value(field.type, data[field.name])
    return dataclass_type(**kwargs)


def evaluation_cache_matches(existing_result: dict[str, Any], evaluator: Any) -> bool:
    """Return whether a saved result used the evaluator's current settings."""
    expected_metadata = getattr(evaluator, "judge_metadata", None)
    if not isinstance(expected_metadata, dict):
        return True
    existing_metadata = existing_result.get("judge_metadata")
    if not isinstance(existing_metadata, dict):
        return False
    return all(existing_metadata.get(key) == value for key, value in expected_metadata.items())


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as tmp:
        json.dump(data, tmp, indent=2, ensure_ascii=False)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def average_tool_counts(results: list[dict[str, Any]]) -> dict[str, float]:
    totals: Counter[str] = Counter()
    for result in results:
        for tool_name, count in result.get("tool_call_counts", {}).items():
            totals[tool_name] += count

    if not results:
        return {}
    return {
        tool_name: count / len(results)
        for tool_name, count in sorted(totals.items())
    }
