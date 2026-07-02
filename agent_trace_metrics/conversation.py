"""Multi-turn conversation simulation and conversational metrics.

Hand-writing multi-turn test cases does not scale. ``ConversationSimulator``
plays the user side of a conversation from a scenario definition
(``ConversationalGolden``) and stops early once the expected outcome shows
up in an assistant reply. The generated transcript is then scored by:

    * ConversationCompletenessMetric - was every user intention satisfied
      somewhere in the conversation?
    * TurnRelevancyMetric - was each assistant reply relevant to the user
      message immediately before it?

A conversation can complete every intention yet still score low on
relevancy if the assistant wandered off-topic in intermediate turns.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .metrics import MetricResult

_STOPWORDS = {
    "a", "an", "and", "are", "can", "do", "for", "hi", "i", "in", "is", "it",
    "me", "my", "of", "on", "please", "the", "to", "want", "we", "what",
    "with", "you", "your",
}


def _content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9-]+", text.lower()) if w not in _STOPWORDS}


@dataclass
class Turn:
    role: str      # "user" | "assistant"
    content: str


@dataclass
class Intent:
    """One thing the simulated user wants, plus evidence of satisfaction."""

    description: str
    satisfaction_keywords: list  # list[str]; any one appearing in an assistant turn counts


@dataclass
class ConversationalGolden:
    """Scenario definition the simulator expands into a full conversation."""

    scenario: str
    expected_outcome: str
    user_messages: list                       # scripted persona utterances, in order
    outcome_keywords: list                    # early-stop: all present in one reply
    intents: list = field(default_factory=list)   # list[Intent]
    user_description: str = "generic user"
    max_turns: int = 12


class ConversationSimulator:
    """Drives an agent chat function with a scripted persona.

    ``agent_fn(message, history) -> str`` is any callable chatbot. The
    simulator feeds it the golden's persona messages one at a time and
    stops early when every ``outcome_keyword`` appears in a single reply.
    """

    def simulate(self, golden: ConversationalGolden, agent_fn) -> list:
        turns = []
        for message in golden.user_messages:
            if len(turns) >= golden.max_turns:
                break
            turns.append(Turn("user", message))
            reply = agent_fn(message, list(turns))
            turns.append(Turn("assistant", reply))
            lowered = reply.lower()
            if golden.outcome_keywords and all(
                k.lower() in lowered for k in golden.outcome_keywords
            ):
                break  # expected outcome reached - stop early
        return turns


class ConversationCompletenessMetric:
    """Fraction of user intentions satisfied by some assistant turn."""

    name = "conversation_completeness"

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    def score(self, turns: list, golden: ConversationalGolden) -> MetricResult:
        if not golden.intents:
            return MetricResult(self.name, 1.0, "no intents declared", self.threshold)

        assistant_text = " ".join(
            t.content.lower() for t in turns if t.role == "assistant"
        )
        satisfied, unmet = [], []
        for intent in golden.intents:
            if any(k.lower() in assistant_text for k in intent.satisfaction_keywords):
                satisfied.append(intent.description)
            else:
                unmet.append(intent.description)

        score = round(len(satisfied) / len(golden.intents), 3)
        reason = (
            f"unsatisfied intention(s): {unmet}" if unmet
            else "every user intention was addressed"
        )
        return MetricResult(self.name, score, reason, self.threshold)


class TurnRelevancyMetric:
    """Relevance of each assistant reply to the message right before it.

    Per assistant turn the score combines two lexical signals:

    * coverage - how much of the user's message the reply engages with
      (``|user_words & reply_words| / |user_words|``), and
    * focus - the fraction of reply *sentences* that contain at least one
      word from the user message or the scenario. Off-topic digressions
      (promos, tangents) add sentences that fail this test and dilute the
      turn score even when the answer eventually arrives.

    turn score = coverage * (0.5 + 0.5 * focus)
    """

    name = "turn_relevancy"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def score(self, turns: list, golden: ConversationalGolden) -> MetricResult:
        pairs = [
            (turns[i - 1], turns[i])
            for i in range(1, len(turns))
            if turns[i].role == "assistant" and turns[i - 1].role == "user"
        ]
        if not pairs:
            return MetricResult(self.name, 0.0, "no assistant turns", self.threshold)

        scenario_words = _content_words(golden.scenario)
        per_turn, weak = [], []
        for user, assistant in pairs:
            anchor = _content_words(user.content) or scenario_words
            reply_words = _content_words(assistant.content)
            coverage = len(anchor & reply_words) / len(anchor) if anchor else 0.0

            sentences = [s for s in re.split(r"[.?!]+", assistant.content) if s.strip()]
            on_topic_words = anchor | scenario_words
            on_topic = sum(
                1 for s in sentences if _content_words(s) & on_topic_words
            )
            focus = on_topic / len(sentences) if sentences else 0.0

            turn_score = coverage * (0.5 + 0.5 * focus)
            per_turn.append(turn_score)
            if turn_score < 0.4:
                weak.append(assistant.content[:60] + "...")

        score = round(sum(per_turn) / len(per_turn), 3)
        reason = (
            f"low-relevance repl(ies): {weak}" if weak
            else f"replies stayed on topic across {len(pairs)} turn(s)"
        )
        return MetricResult(self.name, score, reason, self.threshold)
