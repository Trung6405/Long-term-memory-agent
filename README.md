# Long-term Memory Agent

A CLI chat agent with **persistent long-term memory**. It chats through the
DeepSeek API, silently extracts durable facts about you after every message,
stores them in SQLite, and injects them back into its system prompt on the
next session — so it remembers who you are across restarts.

Built as an internship project exploring how agents can maintain memory that
survives sessions and stays up to date.

## How it works

```
you type a message
        │
        ├──► chat call (DeepSeek, streamed) ──► reply rendered as markdown
        │
        └──► extraction call (JSON mode):
             "extract durable facts worth remembering"
                     │
                     ▼
             SQLite  memories(id, fact, created_at)
                     │
                     ▼  (next session)
             system prompt: "## Known context about the user: ..."
```

Two API calls per turn:

1. **Chat** — your message plus session history, streamed token-by-token and
   live-rendered as markdown.
2. **Extraction** — a second call in DeepSeek's JSON mode asks for durable
   facts (preferences, biography, ongoing projects) in your last message.
   Small talk yields an empty list; anything extracted is saved and shown as
   a green `● memory saved:` line.

On startup, every stored fact is loaded into the system prompt under a
"Known context about the user" block. Memory lives in `memory.db`
(git-ignored) — delete the file to wipe the agent's memory.

## Setup

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
```

Create a `.env` file in the project root:

```
DEEPSEEK_API_KEY=sk-...
# optional, defaults to deepseek-v4-flash
# DEEPSEEK_MODEL=deepseek-v4-pro
```

## Usage

```sh
uv run main.py
```

| Command     | Effect                        |
| ----------- | ----------------------------- |
| `/memories` | List stored facts with ids    |
| `/quit`     | Exit (Ctrl-C works too)       |

### Try the memory

1. Tell it something durable: *"I'm Trung, an intern at FPT, and I prefer
   Python."* — watch the `● memory saved:` lines appear.
2. `/quit`, then run it again.
3. Ask *"what language do I prefer?"* — it answers from memory without being
   told anything this session.

## Tech stack

- **DeepSeek API** (`deepseek-v4-flash`) via the OpenAI Python SDK —
  DeepSeek's API is OpenAI-compatible (`base_url=https://api.deepseek.com`)
- **SQLite** (stdlib `sqlite3`) — zero-setup persistent store
- **Rich** — streamed markdown rendering, spinners, styled output
- **python-dotenv** — loads `.env` config

## Roadmap

- [x] **Phase 1 — bare-bones memory**: chat loop, fact extraction, SQLite,
  prompt injection, Rich UI with streaming
- [ ] **Phase 2 — semantic retrieval**: stop dumping every fact into context;
  retrieve only facts relevant to the current question (RAG-style, on top of
  the long-term store)
- [ ] **Phase 3 — agentic memory**: expose `remember(fact)` / `recall(query)`
  as tools the model calls itself, instead of a hidden extraction side-call
- [ ] **Phase 4 — freshness**: detect when a new fact contradicts an old one
  ("I prefer Python" → "actually, Java now") and update instead of duplicating
