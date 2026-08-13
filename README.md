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
        ▼
   agentic loop (DeepSeek, streamed, tools=[remember, recall])
        │
        ├── model calls recall(query) ──► embed query, cosine-match
        │        ▲                        stored facts, return top-k
        │        └── result fed back      ○ recalled (0.74): ...
        │
        ├── model calls remember(fact) ─► freshness pass:
        │        ▲                        similar memories found?
        │        └── result fed back      ├─ no  → insert  ● memory saved
        │                                 └─ yes → LLM judge decides:
        │                                    duplicate → keep old  ≡ already known
        │                                    update    → overwrite ↻ memory updated
        │                                    new       → insert    ● memory saved
        │
        └── model answers ──► reply rendered as markdown

   SQLite: memories(id, fact, created_at, embedding)
```

The model itself decides when to use memory — there is no hidden extraction
call and no automatic context injection:

1. **`remember(fact)`** — when you share something durable (preferences,
   biography, projects), the model calls this tool with a concise
   third-person fact. The fact is embedded (fastembed, bge-small-en-v1.5)
   and inserted into SQLite. Shown as a green `● memory saved:` line.
2. **`recall(query)`** — before answering anything that might depend on
   stored knowledge, the model searches memory. The query is embedded and
   the top-5 cosine-similar facts come back with scores — RAG applied over
   the memory store. Shown as blue `○ recalled` lines.
3. **Freshness (consolidation)** — remembering is not appending. Before a
   fact is inserted, embedding similarity proposes near-matches from the
   store, and an LLM judge classifies the relationship: *duplicate* (keep
   the old fact, just re-confirm its `updated_at`), *update* (the truth
   changed — "prefers Python" → "prefers Java" — so the stale row is
   overwritten in place and re-embedded), or *new* (insert). Similarity can
   only say "these look related"; deciding contradiction vs. coexistence
   needs language understanding, which is why the judge is an LLM call. If
   the judge fails, the fact is stored as new — redundancy over data loss.
4. The tool loop runs until the model produces a final answer (capped at 5
   rounds), streamed token-by-token and live-rendered as markdown.

Memory lives in `memory.db` (git-ignored) — delete the file to wipe the
agent's memory. Facts saved before Phase 2 are backfilled with embeddings
automatically on startup. The embedding model (~100 MB) downloads once on
first run and is cached in `~/.cache/fastembed`.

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

| Command           | Effect                                            |
| ----------------- | ------------------------------------------------- |
| `/memories`       | List all stored facts with ids                    |
| `/recall <query>` | Rank every fact by similarity to query, with scores |
| `/quit`           | Exit (Ctrl-C works too)                           |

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
- **fastembed** (`BAAI/bge-small-en-v1.5`, ONNX) — local embeddings for
  semantic recall; no PyTorch, no embeddings API needed
- **numpy** — cosine similarity over stored embedding vectors
- **Rich** — streamed markdown rendering, spinners, styled output
- **python-dotenv** — loads `.env` config

## RAG vs. long-term memory — how this project relates the two

These terms get used interchangeably, but they solve different problems, and
this project deliberately demonstrates both:

**Long-term memory is a write-and-persist problem.** The agent decides *what
is worth keeping* from a conversation (the extraction call), stores it
durably (SQLite), and keeps it current over time (Phase 4's conflict
resolution). The knowledge is *generated from interaction* — it didn't exist
anywhere before the user said it.

**RAG (retrieval-augmented generation) is a read-and-select problem.** Given
a store of knowledge and a query, retrieve only the pieces relevant to that
query and put them in the model's context. Classic RAG runs over external
documents, but the technique doesn't care where the store came from.

**This project layers one on top of the other.** Phase 1 is pure long-term
memory: every stored fact is injected into the prompt, which works until the
fact count grows and the context bloats. Phase 2 fixes that scaling problem
by applying RAG-style semantic retrieval *over the memory store itself* —
embed each fact, embed the incoming question, inject only the top-k most
similar facts. Same store, smarter read path.

So: memory storage is the long-term-memory half, and relevance-based
retrieval is the RAG half — the demo shows the boundary between them in a
single system.

## Roadmap

- [x] **Phase 1 — bare-bones memory**: chat loop, fact extraction, SQLite,
  prompt injection, Rich UI with streaming
- [x] **Phase 2 — semantic retrieval**: retrieve only facts relevant to the
  current question via local embeddings + cosine similarity (RAG-style, on
  top of the long-term store)
- [x] **Phase 3 — agentic memory**: `remember(fact)` / `recall(query)` are
  tools the model calls itself, instead of a hidden extraction side-call
- [x] **Phase 4 — freshness**: detect when a new fact duplicates or
  contradicts an old one ("I prefer Python" → "actually, Java now") and
  re-confirm or update in place instead of duplicating
