# agent-trace-metrics

Deterministic, dependency-free evaluation metrics for AI agents — scored on
execution **traces**, not just final answers.

## Why

An agent that finishes a task in 3 tool calls and one that takes 9 (retrying,
backtracking, calling the same API twice) can both score 1.0 on task
completion. End-to-end pass/fail never flags the difference — your token bill
and latency do. Meaningful agent evaluation has to look *inside* the run:

- Did the agent produce a sensible plan?
- Did it actually follow that plan?
- Did it pick the right tools, with arguments grounded in the task?
- Did it get there without wasted steps?

This repo implements six single-task metrics plus a conversation simulator
and two multi-turn metrics, all as small transparent heuristics over a plain
`Trace` data structure. Every score comes with a human-readable reason, so a
failing run can be debugged from the report alone. There are **no LLM calls
and no API keys** — everything is deterministic and reproducible, which also
makes the scoring logic itself easy to audit and unit-test. For LLM-judged
versions of the same metric ideas on production frameworks, see
[DeepEval](https://github.com/confident-ai/deepeval) and its
[agent evaluation guide](https://deepeval.com/guides/guides-ai-agent-evaluation).

### The six single-task metrics

| Metric | Level | Reference? | Question it answers |
|---|---|---|---|
| `PlanQualityMetric` | full trace | expected tools | Is the plan complete, detailed, non-redundant? |
| `PlanAdherenceMetric` | full trace | — | Did execution follow the planned tool order? (LCS alignment) |
| `TaskCompletionMetric` | full trace | success keywords | Is the outcome evidenced in the final output? |
| `StepEfficiencyMetric` | full trace | expected tools | Were any steps repeated or off-task? |
| `ToolCorrectnessMetric` | component | expected tools | Right tools selected? (precision/recall F1) |
| `ArgumentCorrectnessMetric` | component | referenceless | Arguments valid per schema and grounded in the task? |

### Conversational layer

`ConversationSimulator` expands a `ConversationalGolden` (scenario, persona
messages, expected outcome) into a full multi-turn transcript against any
`agent_fn(message, history) -> str`, stopping early once the expected outcome
appears. Transcripts are scored by `ConversationCompletenessMetric` (every
user intention satisfied?) and `TurnRelevancyMetric` (each reply on-topic for
the message before it — digressions dilute the score even when the answer
eventually arrives).

## Code map

```
agent-trace-metrics/
├── agent_trace_metrics/
│   ├── __init__.py        # public API re-exports
│   ├── trace.py           # Trace / ToolCall / Golden data model (+ JSON I/O)
│   ├── metrics.py         # the six single-task metrics + MetricResult
│   └── conversation.py    # simulator, ConversationalGolden, 2 conv. metrics
├── sample_agent.py        # toy travel agent (efficient vs sloppy) + chatbot
├── run_evals.py           # entry point: full report on both agent modes
├── requirements.txt       # stdlib only
└── .gitignore
```

## How it fits together

```mermaid
flowchart LR
    subgraph Agent under test
        P[generate_plan] --> E[execute_plan]
        E --> T1[search_flights]
        E --> T2[compare_prices]
        E --> T3[book_flight]
    end
    E --> TR[(Trace: plan + tool calls + final output)]
    G[Golden: expected tools,\nsuccess keywords] --> M
    TR --> M{{6 metrics}}
    M --> R[MetricResult: score + reason]

    CG[ConversationalGolden] --> S[ConversationSimulator]
    B[BookingChatbot] <--> S
    S --> C[Transcript] --> CM{{completeness + relevancy}} --> R
```

## Run it

```bash
python run_evals.py
```

Expected behavior: the **efficient** agent passes everything; the **sloppy**
agent still passes `task_completion` (its final answer looks right!) but
fails `plan_quality`, `plan_adherence` and `step_efficiency`, and gets
flagged by the component metrics for the off-task `get_weather` call and a
booking with a missing passenger argument. In the conversation section, the
**distracted** chatbot satisfies both user intentions yet fails
`turn_relevancy` because of promo digressions.

### Scoring your own agent

Export your run into a `Trace` (or load one with `Trace.from_json`), declare
a `Golden`, and call `metric.score(trace, golden)`:

```python
from agent_trace_metrics import Trace, Golden, StepEfficiencyMetric

trace = Trace.from_json(open("my_run.json").read())
golden = Golden(task="...", expected_tools=["lookup", "write_report"])
print(StepEfficiencyMetric().score(trace, golden))
```
