# AI Voice Interviewer

A voice AI agent that runs structured technical interviews with software engineering candidates. The candidate talks to the agent in real time; it asks questions, listens, evaluates each answer against a scoring rubric, asks focused follow-ups, and ends the interview when the question limit or time limit is reached.

Built with [LiveKit Agents for Python](https://github.com/livekit/agents) and [LiveKit Cloud](https://cloud.livekit.io/).

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Running the agent](#running-the-agent)
- [Configuring the interview](#configuring-the-interview)
- [Testing](#testing)
- [Deployment](#deployment)
- [Known limitations](#known-limitations)

## What it does

The default interview is for a backend engineer with about 3 years of experience:

| Setting | Default |
|---|---|
| Skill areas | Java, Spring Boot, Microservices, System Design |
| Main questions | 6 |
| Follow-ups | At most 1 per main question |
| Difficulty | Questions 1–2 Easy, 3–4 Medium, 5–6 Hard |
| Time limit | 30 minutes |
| Scoring | 0–10 per answer, never revealed to the candidate |

A session goes like this:

1. The agent greets the candidate, introduces itself and asks them to introduce themselves. No technical question is asked yet.
2. It asks one main question at a time, moving between the skill areas and raising the difficulty as the interview goes on.
3. For each reply it first decides whether the candidate actually tried to answer. Acknowledgements ("okay", "right"), requests for clarification, and unclear replies are not scored. The agent repeats or clarifies the question, or asks the candidate to say more.
4. A real answer is scored on correctness, understanding, completeness, practical knowledge, clarity and awareness of trade-offs. The agent records the score along with the strengths and gaps it heard.
5. If the answer leaves a specific gap, the agent may ask one follow-up on the same question. Otherwise it moves to the next question.
6. When the limit is reached, it thanks the candidate and ends the interview.

The agent acts as an interviewer, not a tutor. It does not give hints, explain the expected answer, or correct the candidate during the interview.

## How it works

### Voice pipeline

```
Candidate's microphone
        │
        ▼
 Noise cancellation (ai-coustics)
        │
        ▼
 Speech-to-text (AssemblyAI)  ──►  Turn detector (decides when the candidate has finished speaking)
        │
        ▼
 LLM (Gemma 4 31B)  ◄──►  Interview tools  ◄──►  InterviewState (Python rules)
        │
        ▼
 Text-to-speech (Fish Audio S2.1 Pro, expressive mode)
        │
        ▼
Candidate's speaker
```

All models are served through [LiveKit Inference](https://docs.livekit.io/agents/models/inference/), so no separate provider API keys are needed. Preemptive generation is on: the LLM starts working on a reply before the turn detector confirms the candidate has finished, which lowers response latency.

### The LLM judges answers; Python enforces the rules

The main design decision is how work is split between the model and the code:

- **The LLM** handles anything that requires understanding language: what to ask, whether a reply is a real answer, how good the answer is, and whether a follow-up would help.
- **Python** ([`src/interview_engine.py`](src/interview_engine.py)) owns the interview state and enforces every hard rule: question counts, the follow-up limit, the difficulty level, the time limit, valid score range, and when the interview is over.

The LLM can only change state through two tools, defined in [`src/agent.py`](src/agent.py):

| Tool | Called when | What Python checks |
|---|---|---|
| `track_interview_question(question, is_follow_up)` | Before the agent asks any main question or follow-up | Interview is active and within time; main-question limit not reached; at most one follow-up per main question; question is not empty. Returns the difficulty for the question. |
| `record_candidate_answer(candidate_answer, score, strengths, knowledge_gaps, follow_up_needed)` | After a genuine technical answer | A tracked question is waiting for an answer; score is an integer from 0 to 10. Then decides the next step. |

Each tool returns a short status that tells the LLM what to do next, for example `ANSWER_RECORDED`, `FOLLOW_UP_REJECTED` or `INTERVIEW_COMPLETED`. The prompt tells the model to follow these exactly.

A few consequences of this split:

- **The model can ask for a follow-up but cannot force one.** `follow_up_needed=True` is a request. `InterviewState.next_action()` decides whether a follow-up is allowed, the next main question comes up, or the interview is complete.
- **An answer cannot be recorded without a question.** If the model calls `record_candidate_answer` when no tracked question is waiting (for example, in reply to "okay"), the call is rejected and nothing is stored.
- **Answers are stored against the question Python registered**, not against question text the model supplies when recording.
- **The last main question can still get its follow-up.** The follow-up check is separate from the main-question limit.
- **An answer in progress when time runs out is still recorded**, and the interview then completes.

### Interview state

`InterviewState` keeps, for the length of the session:

- `answers`: a list of `AnswerEvaluation` (question, answer, score, strengths, gaps, follow-up flag)
- `asked_questions` and `skipped_questions`
- counters for main questions and follow-ups, plus `status` (`not_started` → `in_progress` → `completed`)
- `get_average_score()` for a summary

Each recorded answer is also written to the log with its score, the running average and the next action.

## Project structure

```
ai-agent/
├── src/
│   ├── agent.py              # LiveKit agent: system prompt, tools, voice pipeline, entry point
│   └── interview_engine.py   # Interview rules and state (pure Python, no LiveKit dependency)
├── tests/
│   ├── test_interview_engine.py  # Unit tests for the interview rules
│   └── test_agent.py             # Example LLM-judged agent test (commented out)
├── scenarios.yaml            # Simulation scenarios for `lk agent simulate`
├── Dockerfile                # Production image for LiveKit Cloud or any container host
├── pyproject.toml            # Dependencies and tool configuration (uv, ruff, pytest)
├── .env.example              # Environment variables to copy into .env.local
├── AGENTS.md                 # Guidance for coding agents working on this repo
└── .github/workflows/        # CI: ruff lint/format, simulations, template checks
```

## Getting started

### Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/), which manages Python (3.10–3.14) and the dependencies
- The [LiveKit CLI](https://docs.livekit.io/intro/basics/cli/):
  - macOS: `brew install livekit-cli`
  - Linux: `curl -sSL https://get.livekit.io/cli | bash`
  - Windows: `winget install LiveKit.LiveKitCLI`
- A [LiveKit Cloud](https://cloud.livekit.io/) account (the free tier is enough for development)

### Setup

1. Install dependencies:

   ```console
   cd ai-agent
   uv sync
   ```

2. Sign the CLI in to LiveKit Cloud:

   ```console
   lk cloud auth
   ```

3. Create `.env.local` with your project's credentials. Either write them with the CLI:

   ```console
   lk app env -w -d .env.local
   ```

   or copy [`.env.example`](.env.example) to `.env.local` and fill in the values from your LiveKit Cloud project settings:

   ```
   LIVEKIT_URL=wss://<your-project>.livekit.cloud
   LIVEKIT_API_KEY=...
   LIVEKIT_API_SECRET=...
   ```

   `.env.local` is git-ignored. Do not commit it.

4. Download the model files the plugins need (turn detector and similar), once:

   ```console
   uv run src/agent.py download-files
   ```

## Running the agent

**Talk to it in your terminal**, using your microphone and speakers:

```console
lk agent console
```

**Connect it to LiveKit Cloud**, so a web frontend, a phone call or the [Agent Console](https://docs.livekit.io/testing/agent-console/) can reach it:

```console
lk agent dev
```

The agent registers as `ai-agent`. A frontend must dispatch that agent name into the room.

**Test it turn by turn with text** using the [agent debugger](https://docs.livekit.io/testing/debugger/). Each turn prints the agent's reply and any tool calls, which is the quickest way to check that questions and answers are being tracked:

```console
lk agent debugger start
lk agent debugger say "Hi, I'm a backend developer with three years of Java experience."
lk agent debugger say "A HashMap stores key-value pairs in buckets based on the key's hash code..."
lk agent debugger stop
```

**In production**, run the worker directly:

```console
uv run src/agent.py start
```

### Frontend

This repo contains only the agent. To give candidates a browser interface, pair it with a LiveKit frontend starter such as [`agent-starter-react`](https://github.com/livekit-examples/agent-starter-react) and set it to dispatch the `ai-agent` agent. See the [frontend guide](https://docs.livekit.io/frontends/) for other platforms and [telephony](https://docs.livekit.io/telephony/) for phone interviews.

## Configuring the interview

The interview settings live in **two places that must agree**:

1. `InterviewConfig` in [`src/agent.py`](src/agent.py) (inside `Assistant.__init__`). Python enforces these values:

   ```python
   config = InterviewConfig(
       topic="Technical",
       skill_areas=["Java", "Spring Boot", "Microservices", "System Design"],
       duration_minutes=30,
       max_questions=6,
   )
   ```

   `max_follow_ups_per_question` defaults to 1 (see [`src/interview_engine.py`](src/interview_engine.py)).

2. `INTERVIEWER_INSTRUCTIONS` in [`src/agent.py`](src/agent.py): sections 1, 4 and 5 of the prompt repeat the skill areas, question limit and difficulty bands so the model plans its questions accordingly.

If you change one, change the other. Python will still enforce the limits if they drift apart, but the model will then plan for an interview that it isn't allowed to run.

The difficulty bands (2 Easy, 2 Medium, the rest Hard) are hard-coded in `InterviewState.get_next_difficulty()`.

Other settings in `my_agent()` in [`src/agent.py`](src/agent.py):

| What | Where |
|---|---|
| LLM | `inference.LLM(model=...)` in `Assistant.__init__` |
| Speech-to-text model | `stt=inference.STT(...)` |
| Words the STT should recognise (e.g. "Kubernetes", "Kafka") | `STTContextOptions(keyterms=[...])` |
| Voice | `tts=inference.TTS(model=..., voice=...)` |
| Opening line | `session.generate_reply(instructions=...)` at the end of `my_agent` |

See the LiveKit docs for available [LLMs](https://docs.livekit.io/agents/models/llm/), [STT](https://docs.livekit.io/agents/models/stt/) and [TTS](https://docs.livekit.io/agents/models/tts/) models.

## Testing

### Unit tests for the interview rules

[`tests/test_interview_engine.py`](tests/test_interview_engine.py) covers the rules in `InterviewState`: question limits, the difficulty progression, follow-up limits, answer validation, the time limit, and the final-question flow. They run in well under a second and need no LiveKit account or LLM:

```console
uv run pytest tests/test_interview_engine.py
```

Run these after any change to `interview_engine.py`.

### Simulations

Simulations run complete conversations between a simulated candidate and the agent on LiveKit Cloud, then judge each transcript:

```console
lk agent simulate text --scenarios scenarios.yaml
```

The [`Simulations` workflow](.github/workflows/simulations.yml) runs them on every merge to `main` and on demand. It needs `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` as repository secrets. Each run uses real inference, so it does not run on every pull request.

> **Note:** `scenarios.yaml` still contains the scenarios from the LiveKit starter template (a generic greeting, refusing harmful requests). They do not test interview behaviour yet. See [Known limitations](#known-limitations).

### Linting

```console
uv run ruff check .
uv run ruff format .
```

CI runs both on every push.

## Deployment

The [`Dockerfile`](Dockerfile) builds a production image: it installs locked dependencies with uv, pre-downloads model files, and runs the worker as a non-root user.

To deploy to LiveKit Cloud:

```console
lk agent create    # first deployment
lk agent deploy    # later versions
```

Commit `uv.lock` (and `livekit.toml`, once it is created) so builds are reproducible. See the [deployment guide](https://docs.livekit.io/deploy/agents/) for details, and stream logs from a deployed agent with `lk agent logs`.

## Known limitations

- **Results are not saved.** Scores and evaluations exist only in memory for the length of the session, plus in the logs. Nothing is written to a database or sent anywhere, and no report is produced when the interview ends.
- **Configuration is hard-coded.** Skill areas, limits and duration are set in code (in two places, as described above). They cannot yet be set per candidate or per role, for example from room metadata.
- **No skip tool.** The prompt describes skipping a question the candidate doesn't know, and `InterviewState.record_skipped_question()` exists, but no tool exposes it to the LLM. A candidate who says "I don't know" is currently handled by the prompt alone.
- **The timer starts when the session is created**, so the greeting and the candidate's introduction count toward the 30 minutes.
- **The simulation scenarios are still the starter template's**, not interview scenarios.

## Further reading

- [LiveKit Agents documentation](https://docs.livekit.io/agents/)
- [Tools in LiveKit Agents](https://docs.livekit.io/agents/build/tools/)
- [Turn detection](https://docs.livekit.io/agents/logic/turns/turn-detector/)
- [Simulations](https://docs.livekit.io/testing/simulations/)
- [`AGENTS.md`](AGENTS.md): guidance for coding agents (Claude Code, Cursor, Codex) working on this repo
