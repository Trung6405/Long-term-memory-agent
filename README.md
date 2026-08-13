# Long-term Memory Agent

A CLI chat agent (DeepSeek) with persistent long-term memory. After each user
message it extracts durable facts and stores them in SQLite; every new session
injects the stored facts back into the system prompt, so the agent remembers
you across restarts.

## Setup

```sh
uv sync
```

Create a `.env` file in the project root:

```
DEEPSEEK_API_KEY=sk-...
# optional, defaults to deepseek-v4-flash
# DEEPSEEK_MODEL=deepseek-v4-pro
```

## Run

```sh
uv run main.py
```

Commands inside the chat:

- `/memories` — list stored facts
- `/quit` — exit (Ctrl-C also works)

## Demo script

1. `uv run main.py`, tell it something durable: *"I'm Trung, an intern at FPT,
   and I prefer Python."* — watch the `[memory] saved: ...` lines.
2. `/quit`, then start it again.
3. Ask *"what language do I prefer?"* — it answers from memory without being
   told this session.

Memory lives in `memory.db` (git-ignored). Delete the file to reset.

## Roadmap

- **Phase 1 (this):** chat loop + fact extraction + SQLite + prompt injection
- **Phase 2:** semantic retrieval — inject only facts relevant to the current
  question instead of all of them
- **Phase 3:** tool-calling — `remember(fact)` / `recall(query)` tools instead
  of a hidden extraction side-call
- **Phase 4:** freshness — conflict detection and overwrite instead of
  duplicate facts
