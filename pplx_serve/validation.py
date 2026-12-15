# SPDX-License-Identifier: Apache-2.0
"""A request's JSON body, checked field by field: a bad field raises BadRequest naming it."""

from __future__ import annotations

from typing import Any, cast

from starlette.requests import Request

from .models import Task
from .runtime import BadRequest

TASKS: tuple[Task, ...] = ("query", "document")


class Body:
    def __init__(self, fields: dict[str, Any]) -> None:
        self.fields = fields

    @classmethod
    async def read(cls, request: Request) -> Body:
        try:
            raw: object = await request.json()
        except ValueError:
            raise BadRequest("the body is not JSON") from None
        if not isinstance(raw, dict):
            raise BadRequest("expected a JSON object")
        return cls(cast("dict[str, Any]", raw))

    def get(self, name: str, default: Any = None) -> Any:
        return self.fields.get(name, default)

    def text(self, name: str) -> str:
        value = self.fields.get(name)
        if not isinstance(value, str) or not value.strip():
            raise BadRequest(f'"{name}" must be a non-empty string', name)
        return value

    def texts(self, name: str, *, limit: int, allow_empty: bool = False) -> list[str]:
        """A list of strings; `{"text": str}` items are read as their text. With `allow_empty`, empty
        strings and an empty list pass."""
        value = self.fields.get(name)
        kind = "strings" if allow_empty else "non-empty strings"
        if not isinstance(value, list):
            raise BadRequest(f'"{name}" must be a list of {kind}', name)
        out: list[str] = []
        for item in cast("list[object]", value):
            text = cast("dict[str, object]", item).get("text") if isinstance(item, dict) else item
            if not isinstance(text, str) or (not allow_empty and not text.strip()):
                raise BadRequest(f'"{name}" must be a list of {kind}', name)
            out.append(text)
        if not out and not allow_empty:
            raise BadRequest(f'"{name}" must not be empty', name)
        if len(out) > limit:
            raise BadRequest(f'at most {limit} items in "{name}"', name)
        return out

    def task(self, default: Task = "query") -> Task:
        value = self.fields.get("task", default)
        if value not in TASKS:
            raise BadRequest('"task" must be "query" or "document"', "task")
        return value

    def integer(self, name: str, default: int | None, low: int, high: int | None = None) -> int | None:
        value = self.fields.get(name, default)
        if value is None:
            return None
        if not isinstance(value, int) or isinstance(value, bool) or value < low or (high is not None and value > high):
            bounds = f"from {low} to {high}" if high is not None else f"at least {low}"
            raise BadRequest(f'"{name}" must be an integer {bounds}', name)
        return value
