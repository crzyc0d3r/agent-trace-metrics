"""Data model for agent execution traces and test goldens.

A ``Trace`` records everything an agent did for one task: the plan it
produced, every tool call it made (with arguments and results), and the
final answer it returned. Metrics only ever read this structure, so any
agent framework can be evaluated by exporting its run into a ``Trace``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ToolCall:
    """One tool invocation inside a trace."""

    tool: str
    args: dict = field(default_factory=dict)
    result: Any = None
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "tool": self.tool,
            "args": self.args,
            "result": self.result,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ToolCall":
        return cls(
            tool=d["tool"],
            args=d.get("args", {}),
            result=d.get("result"),
            error=d.get("error"),
        )


@dataclass
class Trace:
    """Full record of a single agent run."""

    task: str
    plan: list = field(default_factory=list)          # list[str]
    tool_calls: list = field(default_factory=list)    # list[ToolCall]
    final_output: str = ""

    def tools_called(self) -> list:
        return [c.tool for c in self.tool_calls]

    def to_json(self) -> str:
        return json.dumps(
            {
                "task": self.task,
                "plan": self.plan,
                "tool_calls": [c.to_dict() for c in self.tool_calls],
                "final_output": self.final_output,
            },
            indent=2,
            default=str,
        )

    @classmethod
    def from_json(cls, text: str) -> "Trace":
        d = json.loads(text)
        return cls(
            task=d["task"],
            plan=d.get("plan", []),
            tool_calls=[ToolCall.from_dict(c) for c in d.get("tool_calls", [])],
            final_output=d.get("final_output", ""),
        )


@dataclass
class Golden:
    """A reference test scenario for a single-task evaluation.

    ``expected_tools`` drives the reference-based metrics, while
    ``success_keywords`` and ``required_final_tool`` define what a
    completed task looks like.
    """

    task: str
    expected_tools: list = field(default_factory=list)     # list[str]
    success_keywords: list = field(default_factory=list)   # list[str]
    required_final_tool: Optional[str] = None
