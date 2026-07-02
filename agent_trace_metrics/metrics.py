"""Six deterministic agent-evaluation metrics.

Two families, split by which part of the execution they inspect:

Full-trace metrics (read the whole run):
    * PlanQualityMetric    - is the plan complete, detailed, non-redundant?
    * PlanAdherenceMetric  - did execution follow the plan's tool order?
    * TaskCompletionMetric - did the final output actually satisfy the task?
    * StepEfficiencyMetric - were any steps redundant or off-task?

Component-level metrics (zoom into the tool-calling layer):
    * ToolCorrectnessMetric     - reference-based: called vs expected tools.
    * ArgumentCorrectnessMetric - referenceless: are the arguments valid and
      consistent with the task, judged against declared tool schemas?

Every ``score()`` returns a ``MetricResult`` with a 0..1 score and a
human-readable reason, so a run can be debugged from the report alone.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .trace import Golden, Trace

_STOPWORDS = {
    "a", "an", "and", "the", "to", "of", "on", "for", "with", "in", "then",
    "using", "use", "step", "it", "its",
}


@dataclass
class MetricResult:
    name: str
    score: float
    reason: str
    threshold: float = 0.5

    @property
    def passed(self) -> bool:
        return self.score >= self.threshold


def _tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in _STOPWORDS}


def _step_mentions_tool(step: str, tool: str) -> bool:
    """True when a natural-language plan step references a tool name."""
    if tool.lower() in step.lower():
        return True
    tool_words = set(tool.lower().split("_"))
    return tool_words <= _tokens(step)


def _lcs_len(a: list, b: list) -> int:
    """Length of the longest common subsequence of two sequences."""
    if not a or not b:
        return 0
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if x == y else max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


# --------------------------------------------------------------------------
# Full-trace metrics
# --------------------------------------------------------------------------

class PlanQualityMetric:
    """Is the generated plan logical, complete, and operationally detailed?"""

    name = "plan_quality"

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    def score(self, trace: Trace, golden: Golden) -> MetricResult:
        if not trace.plan:
            return MetricResult(self.name, 0.0, "no plan was produced", self.threshold)

        issues = []
        expected = golden.expected_tools
        if expected:
            covered = sum(
                1 for tool in expected
                if any(_step_mentions_tool(step, tool) for step in trace.plan)
            )
            coverage = covered / len(expected)
            if coverage < 1.0:
                issues.append(
                    f"plan covers only {covered}/{len(expected)} expected capabilities"
                )
        else:
            coverage = 1.0

        normalized = [s.strip().lower() for s in trace.plan]
        dupes = len(normalized) - len(set(normalized))
        if dupes:
            issues.append(f"{dupes} duplicate plan step(s)")

        vague = [s for s in trace.plan if len(_tokens(s)) < 3]
        if vague:
            issues.append(
                "step(s) lack operational detail: " + ", ".join(repr(s) for s in vague)
            )

        detail = 1.0 - len(vague) / len(trace.plan)
        dedup = 1.0 - dupes / len(trace.plan)
        score = round(0.5 * coverage + 0.3 * detail + 0.2 * dedup, 3)
        reason = "; ".join(issues) if issues else "plan is complete, detailed and non-redundant"
        return MetricResult(self.name, score, reason, self.threshold)


class PlanAdherenceMetric:
    """Did the agent execute the strategy it committed to?

    Each plan step is mapped to the tool it references; the mapped tool
    sequence is then aligned (longest common subsequence) against the tools
    that actually ran.
    """

    name = "plan_adherence"

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    def score(self, trace: Trace, golden: Golden) -> MetricResult:
        if not trace.plan:
            return MetricResult(self.name, 0.0, "no plan to adhere to", self.threshold)

        vocab = list(dict.fromkeys(list(golden.expected_tools) + trace.tools_called()))
        planned = []
        for step in trace.plan:
            for tool in vocab:
                if _step_mentions_tool(step, tool):
                    planned.append(tool)
                    break

        if not planned:
            return MetricResult(
                self.name, 0.0,
                "no plan step could be mapped to a concrete tool", self.threshold,
            )

        executed = trace.tools_called()
        ratio = round(_lcs_len(planned, executed) / len(planned), 3)
        reason = (
            f"executed {_lcs_len(planned, executed)}/{len(planned)} planned tool "
            f"steps in order (planned={planned}, executed={executed})"
        )
        return MetricResult(self.name, ratio, reason, self.threshold)


class TaskCompletionMetric:
    """Did the run actually accomplish the user's task?"""

    name = "task_completion"

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    def score(self, trace: Trace, golden: Golden) -> MetricResult:
        out = trace.final_output.lower()
        issues = []

        if golden.success_keywords:
            hits = [k for k in golden.success_keywords if k.lower() in out]
            kw_score = len(hits) / len(golden.success_keywords)
            missing = set(golden.success_keywords) - set(hits)
            if missing:
                issues.append(f"final output missing evidence: {sorted(missing)}")
        else:
            kw_score = 1.0 if out else 0.0

        tool_score = 1.0
        if golden.required_final_tool:
            ok_calls = [
                c for c in trace.tool_calls
                if c.tool == golden.required_final_tool and c.error is None
            ]
            if not ok_calls:
                tool_score = 0.0
                issues.append(
                    f"required tool '{golden.required_final_tool}' never "
                    "completed successfully"
                )

        score = round(0.7 * kw_score + 0.3 * tool_score, 3)
        reason = "; ".join(issues) if issues else "task outcome fully evidenced in final output"
        return MetricResult(self.name, score, reason, self.threshold)


class StepEfficiencyMetric:
    """Penalize redundant or off-task steps even when the task succeeded."""

    name = "step_efficiency"

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    def score(self, trace: Trace, golden: Golden) -> MetricResult:
        calls = trace.tool_calls
        if not calls:
            return MetricResult(self.name, 0.0, "no steps executed", self.threshold)

        seen = set()
        redundant, off_task = [], []
        for call in calls:
            key = (call.tool, json.dumps(call.args, sort_keys=True, default=str))
            if key in seen:
                redundant.append(call.tool)
            seen.add(key)
            if golden.expected_tools and call.tool not in golden.expected_tools:
                off_task.append(call.tool)

        wasted = len(redundant) + len(off_task)
        score = round(max(0.0, 1.0 - wasted / len(calls)), 3)
        issues = []
        if redundant:
            issues.append(f"repeated identical call(s): {redundant}")
        if off_task:
            issues.append(f"off-task call(s): {off_task}")
        reason = "; ".join(issues) if issues else "every step contributed to the task"
        return MetricResult(self.name, score, reason, self.threshold)


# --------------------------------------------------------------------------
# Component-level metrics
# --------------------------------------------------------------------------

class ToolCorrectnessMetric:
    """Reference-based: compare tools called against the expected tool set."""

    name = "tool_correctness"

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    def score(self, trace: Trace, golden: Golden) -> MetricResult:
        called, expected = set(trace.tools_called()), set(golden.expected_tools)
        if not expected:
            return MetricResult(self.name, 1.0, "no expected tools declared", self.threshold)
        if not called:
            return MetricResult(self.name, 0.0, "no tools were called", self.threshold)

        tp = len(called & expected)
        precision = tp / len(called)
        recall = tp / len(expected)
        f1 = 0.0 if tp == 0 else round(2 * precision * recall / (precision + recall), 3)

        issues = []
        if expected - called:
            issues.append(f"missing expected tool(s): {sorted(expected - called)}")
        if called - expected:
            issues.append(f"unexpected tool(s): {sorted(called - expected)}")
        reason = "; ".join(issues) if issues else "called exactly the expected tools"
        return MetricResult(self.name, f1, reason, self.threshold)


class ArgumentCorrectnessMetric:
    """Referenceless: validate every call's arguments against tool schemas.

    A schema per tool declares required parameters, per-parameter validator
    predicates, and optional ``consistency`` parameters whose values must
    appear in the task text (a cheap stand-in for "do the arguments make
    sense given the input?").

        schemas = {
            "search_flights": {
                "required": ["destination", "date"],
                "validators": {"date": (is_iso_date, "must be YYYY-MM-DD")},
                "consistency": ["destination"],
            },
        }
    """

    name = "argument_correctness"

    def __init__(self, schemas: dict, threshold: float = 0.7):
        self.schemas = schemas
        self.threshold = threshold

    def score(self, trace: Trace, golden: Golden) -> MetricResult:
        calls = trace.tool_calls
        if not calls:
            return MetricResult(self.name, 0.0, "no tool calls to validate", self.threshold)

        issues = []
        valid = 0
        task_lower = golden.task.lower()
        for i, call in enumerate(calls):
            schema = self.schemas.get(call.tool)
            call_issues = []
            if schema is None:
                call_issues.append("tool has no declared schema")
            else:
                for param in schema.get("required", []):
                    value = call.args.get(param)
                    if value in (None, "", []):
                        call_issues.append(f"missing required argument '{param}'")
                for param, (predicate, note) in schema.get("validators", {}).items():
                    if param in call.args and call.args[param] not in (None, "", []):
                        if not predicate(call.args[param]):
                            call_issues.append(f"argument '{param}' invalid ({note})")
                for param in schema.get("consistency", []):
                    value = call.args.get(param)
                    if isinstance(value, str) and value and value.lower() not in task_lower:
                        call_issues.append(
                            f"argument '{param}'={value!r} not grounded in the task"
                        )
            if call_issues:
                issues.append(f"call #{i + 1} {call.tool}: " + "; ".join(call_issues))
            else:
                valid += 1

        score = round(valid / len(calls), 3)
        reason = " | ".join(issues) if issues else "all arguments valid and task-consistent"
        return MetricResult(self.name, score, reason, self.threshold)


FULL_TRACE_METRICS = (
    PlanQualityMetric,
    PlanAdherenceMetric,
    TaskCompletionMetric,
    StepEfficiencyMetric,
)
