"""Thread-local OpenAI judging with complete response receipts."""

import json
from contextlib import ExitStack
from threading import Lock, local

import openai


class JudgeClient:
    def __init__(self, max_retries=2):
        self.max_retries = max_retries
        self._worker = local()
        self._cleanup = ExitStack()
        self._lock = Lock()

    def get(self):
        if not hasattr(self._worker, "client"):
            client = openai.OpenAI(timeout=300, max_retries=self.max_retries)
            with self._lock:
                self._cleanup.callback(client.close)
            self._worker.client = client
        return self._worker.client

    def close(self):
        self._cleanup.close()
        self._worker = local()

    def judge(self, prompt, *, model, max_output_tokens, system=None, schema=None, reasoning_effort=None):
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        request = dict(model=model, messages=messages, max_completion_tokens=max_output_tokens)
        if reasoning_effort is not None:
            request["reasoning_effort"] = reasoning_effort
        if schema is not None:
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "JudgeOutput", "strict": True, "schema": schema},
            }
        result = self.get().chat.completions.create(**request)
        raw = result.model_dump(mode="json")
        choice = raw["choices"][0]
        text = choice["message"].get("content") or ""
        receipt = {
            "response_id": raw["id"],
            "response_model": raw["model"],
            "finish_reason": choice["finish_reason"],
            "usage": raw.get("usage"),
            "service_tier": raw.get("service_tier"),
            "api_response": raw,
        }
        return text, receipt


def answer_schema(*, confidence=False):
    properties = {
        "extracted_final_answer": {"type": "string"},
        "reasoning": {"type": "string"},
        "correct": {"type": "string", "enum": ["yes", "no"]},
    }
    if confidence:
        properties.update(confidence={"type": "integer"}, strict={"type": "boolean", "enum": [True]})
    else:
        properties["extracted_final_answer"]["description"] = (
            "The final exact answer extracted from the [response]. Put 'None' if no exact answer found."
        )
        properties["reasoning"]["description"] = (
            "Explanation of correctness based ONLY on comparing extracted_final_answer and correct_answer."
        )
        properties["correct"] = {"type": "string", "description": "Must be 'yes' or 'no'."}
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def parse_answer(text, *, confidence=False):
    value = json.loads(text)
    if not isinstance(value, dict) or value.get("correct") not in ("yes", "no"):
        raise ValueError("Judge must return correct=yes or no")
    for key in ("reasoning", "extracted_final_answer"):
        if not isinstance(value.get(key), str):
            raise ValueError(f"Judge missing string field: {key}")
    if confidence and (type(value.get("confidence")) is not int or value.get("strict") is not True):
        raise ValueError("HLE judge must return integer confidence and strict=true")
    return value
