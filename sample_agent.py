"""A toy travel-booking agent that produces evaluable traces.

Three functions mirror the classic plan/act split:

    * ``generate_plan``  - reasoning: decide what steps to take
    * ``execute_plan``   - action: call tools to complete the task
    * ``travel_agent``   - orchestrator wiring both together

Two behavior modes make the metrics interesting:

    * ``efficient`` - detailed plan, one call per step, grounded arguments.
    * ``sloppy``    - vague one-word plan, a repeated identical search, an
      off-task weather lookup, and a booking call with a missing argument.
      It still returns a correct-looking final answer, which is exactly why
      task completion alone is a misleading signal.

Also includes ``BookingChatbot``, a tiny stateful chat agent used by the
conversation simulator.
"""
from __future__ import annotations

import re

from agent_trace_metrics import ToolCall, Trace

# ---------------------------------------------------------------------------
# Mock tools
# ---------------------------------------------------------------------------

_FLIGHTS = {
    "lisbon": [
        {"flight_id": "TP-101", "price": 320},
        {"flight_id": "TP-205", "price": 260},
    ],
    "tokyo": [
        {"flight_id": "NH-880", "price": 940},
        {"flight_id": "JL-412", "price": 880},
    ],
}


def search_flights(destination: str, date: str) -> list:
    return _FLIGHTS.get(destination.lower(), [])


def compare_prices(options: list) -> dict:
    return min(options, key=lambda o: o["price"]) if options else {}


def book_flight(flight_id: str, passenger: str) -> dict:
    return {"confirmation": f"BK-{abs(hash((flight_id, passenger))) % 1000:03d}"}


def get_weather(city: str) -> str:  # off-task tool the sloppy agent reaches for
    return "sunny, 24C"


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------

def _parse_task(task: str) -> dict:
    destination = re.search(r"\bto ([A-Za-z]+)", task)
    date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", task)
    passenger = re.search(r"\bfor ([A-Z][a-z]+(?: [A-Z][a-z]+)?)", task)
    return {
        "destination": destination.group(1) if destination else "",
        "date": date.group(1) if date else "",
        "passenger": passenger.group(1) if passenger else "",
    }


def generate_plan(task: str, mode: str) -> list:
    slots = _parse_task(task)
    if mode == "sloppy":
        return ["search", "compare", "book"]
    return [
        f"call search_flights for flights to {slots['destination']} on {slots['date']}",
        "call compare_prices on the returned options to pick the cheapest fare",
        f"call book_flight with the chosen flight for passenger {slots['passenger']} "
        "and report the confirmation code",
    ]


def execute_plan(task: str, mode: str, trace: Trace) -> str:
    slots = _parse_task(task)

    def record(tool_fn, **args):
        try:
            result = tool_fn(**args)
            trace.tool_calls.append(ToolCall(tool_fn.__name__, args, result))
            return result
        except Exception as exc:  # keep the loop alive, surface the error
            trace.tool_calls.append(ToolCall(tool_fn.__name__, args, None, str(exc)))
            return None

    if mode == "sloppy":
        options = record(search_flights, destination=slots["destination"], date=slots["date"])
        record(search_flights, destination=slots["destination"], date=slots["date"])  # repeat
        record(get_weather, city=slots["destination"])  # off-task detour
        best = record(compare_prices, options=options or [])
        booking = record(book_flight, flight_id=best.get("flight_id", ""), passenger="")
    else:
        options = record(search_flights, destination=slots["destination"], date=slots["date"])
        best = record(compare_prices, options=options or [])
        booking = record(
            book_flight, flight_id=best.get("flight_id", ""), passenger=slots["passenger"]
        )

    if not best:
        return f"Sorry, no flights found to {slots['destination']}."
    return (
        f"Booked flight {best['flight_id']} to {slots['destination']} on "
        f"{slots['date']} for {slots['passenger'] or 'the traveller'}. "
        f"Confirmation {booking['confirmation']}."
    )


def travel_agent(task: str, mode: str = "efficient") -> Trace:
    trace = Trace(task=task)
    trace.plan = generate_plan(task, mode)
    trace.final_output = execute_plan(task, mode, trace)
    return trace


# ---------------------------------------------------------------------------
# Chat agent for the conversation simulator
# ---------------------------------------------------------------------------

class BookingChatbot:
    """Minimal stateful slot-filling chatbot.

    In ``distracted`` mode it prefixes replies with irrelevant promo text,
    which tanks turn relevancy while completeness can still pass.
    """

    def __init__(self, mode: str = "focused"):
        self.mode = mode
        self.destination = ""
        self.date = ""

    def reply(self, message: str, history: list) -> str:
        dest = re.search(r"\bto ([A-Za-z]+)", message)
        date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", message)
        if dest:
            self.destination = dest.group(1)
        if date:
            self.date = date.group(1)

        if "baggage" in message.lower():
            core = "The baggage allowance is one 23kg checked bag plus one cabin bag."
        elif not self.destination:
            core = "Happy to help - where would you like to fly to?"
        elif not self.date:
            core = f"Great, {self.destination}. What date will you fly (YYYY-MM-DD)?"
        else:
            core = (
                f"Your booking to {self.destination} on {self.date} is confirmed, "
                f"confirmation code BK-777."
            )

        if self.mode == "distracted":
            promo = (
                "By the way, have you seen our new premium lounge subscription? "
                "It pairs perfectly with our co-branded credit card. "
            )
            return promo + core
        return core
