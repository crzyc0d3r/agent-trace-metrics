"""Run the full evaluation suite on the sample travel agent.

    python run_evals.py

Section 1 scores the efficient and the sloppy agent on the same golden with
all six single-task metrics - both *complete* the task, but every other
metric separates them. Section 2 simulates multi-turn conversations and
scores them with the two conversational metrics.
"""
from __future__ import annotations

import re

from agent_trace_metrics import (
    ArgumentCorrectnessMetric,
    ConversationCompletenessMetric,
    ConversationSimulator,
    ConversationalGolden,
    Golden,
    Intent,
    PlanAdherenceMetric,
    PlanQualityMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
    ToolCorrectnessMetric,
    TurnRelevancyMetric,
)
from sample_agent import BookingChatbot, travel_agent

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

TOOL_SCHEMAS = {
    "search_flights": {
        "required": ["destination", "date"],
        "validators": {"date": (lambda v: bool(_ISO_DATE.match(str(v))), "must be YYYY-MM-DD")},
        "consistency": ["destination"],
    },
    "compare_prices": {
        "required": ["options"],
        "validators": {"options": (lambda v: isinstance(v, list) and len(v) > 0,
                                   "must be a non-empty list")},
    },
    "book_flight": {
        "required": ["flight_id", "passenger"],
        "consistency": ["passenger"],
    },
    "get_weather": {"required": ["city"]},
}


def print_result(result) -> None:
    status = "PASS" if result.passed else "FAIL"
    print(f"  [{status}] {result.name:<26} {result.score:>5.2f}  {result.reason}")


def evaluate_single_task() -> None:
    golden = Golden(
        task="Book the cheapest flight to Lisbon on 2026-05-14 for Ana Silva",
        expected_tools=["search_flights", "compare_prices", "book_flight"],
        success_keywords=["booked", "lisbon", "2026-05-14", "confirmation"],
        required_final_tool="book_flight",
    )
    metrics = [
        PlanQualityMetric(),
        PlanAdherenceMetric(),
        TaskCompletionMetric(),
        StepEfficiencyMetric(),
        ToolCorrectnessMetric(),
        ArgumentCorrectnessMetric(TOOL_SCHEMAS),
    ]

    for mode in ("efficient", "sloppy"):
        trace = travel_agent(golden.task, mode=mode)
        print(f"\n=== {mode.upper()} agent | {len(trace.tool_calls)} tool call(s) ===")
        print(f"  plan: {trace.plan}")
        print(f"  final output: {trace.final_output}")
        for metric in metrics:
            print_result(metric.score(trace, golden))


def evaluate_conversations() -> None:
    golden = ConversationalGolden(
        scenario="User wants to book a flight to Tokyo and asks about baggage allowance",
        expected_outcome="Booking confirmed with a confirmation code",
        user_description="polite traveller who asks one clarifying question",
        user_messages=[
            "Hi, I want to fly to Tokyo",
            "What is the baggage allowance?",
            "My date is 2026-06-02",
            "Anything else needed?",
        ],
        outcome_keywords=["confirmed", "bk-"],
        intents=[
            Intent("book a flight to Tokyo", ["confirmed", "booking"]),
            Intent("learn the baggage allowance", ["23kg", "checked bag"]),
        ],
    )
    simulator = ConversationSimulator()
    metrics = [ConversationCompletenessMetric(), TurnRelevancyMetric()]

    for mode in ("focused", "distracted"):
        bot = BookingChatbot(mode=mode)
        turns = simulator.simulate(golden, bot.reply)
        print(f"\n=== {mode.upper()} chatbot | simulated {len(turns)} turn(s) ===")
        for turn in turns:
            print(f"  {turn.role:>9}: {turn.content}")
        for metric in metrics:
            print_result(metric.score(turns, golden))


if __name__ == "__main__":
    print("SECTION 1 - single-task metrics on execution traces")
    evaluate_single_task()
    print("\nSECTION 2 - conversational metrics on simulated conversations")
    evaluate_conversations()
