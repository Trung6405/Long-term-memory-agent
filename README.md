# Long-term Memory Agent

A CLI chat agent with **persistent long-term memory**. It chats through the
DeepSeek API and manages its own memory through tools: it decides when to
store a durable fact about you (`remember`), when to search what it already
knows (`recall`), and whether new information duplicates, updates, or extends
an existing memory — so it remembers who you are across restarts and stays
up to date when the facts change.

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

   on /quit: transcript ──► LLM summary ──► ◇ episode saved (append-only)
   on start: latest episode injected into the system prompt (continuity)

   SQLite: memories(id, fact, created_at, updated_at, embedding)   ← semantic
           episodes(id, summary, started_at, ended_at, embedding)  ← episodic
```

The model itself decides when to use memory — there is no hidden extraction
call and no automatic context injection:

1. **`remember(fact)`** — when you share something durable (preferences,
   biography, projects), the model calls this tool with a concise
   third-person fact. The fact is embedded (fastembed, bge-small-en-v1.5)
   and inserted into SQLite. Shown as a green `● memory saved:` line.
2. **`recall(query)`** — before answering anything that might depend on
   stored knowledge, the model searches memory. The query is embedded and
   the top-5 cosine-similar entries come back with scores — RAG applied
   over the memory store. Recall searches both memory types in one query:
   timeless facts (blue `○ recalled` lines) and dated past-session
   episodes (magenta `◇ recalled episode` lines).
3. **Freshness (consolidation)** — remembering is not appending. Before a
   fact is inserted, embedding similarity proposes near-matches from the
   store, and an LLM judge classifies the relationship: *duplicate* (keep
   the old fact, just re-confirm its `updated_at`), *update* (the truth
   changed — "prefers Python" → "prefers Java" — so the stale row is
   overwritten in place and re-embedded), or *new* (insert). Similarity can
   only say "these look related"; deciding contradiction vs. coexistence
   needs language understanding, which is why the judge is an LLM call. If
   the judge fails, the fact is stored as new — redundancy over data loss.
4. **Episodes (episodic memory)** — when a session ends, one LLM call
   compresses the transcript into a 2–4 sentence past-tense record ("gist,
   not video replay") that is embedded and appended to the `episodes`
   table. Episodes are append-only: history can't become false, so they
   skip the freshness judge entirely — that write-discipline asymmetry is
   the practical difference between episodic and semantic memory. On the
   next start, the latest episode is injected into the system prompt so
   the agent opens with continuity.
5. The tool loop runs until the model produces a final answer (capped at 5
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

| Command           | Effect                                                  |
| ----------------- | ------------------------------------------------------- |
| `/memories`       | List all stored facts with ids and timestamps           |
| `/episodes`       | List all past-session episode records                   |
| `/recall <query>` | Rank every fact and episode by similarity, with scores  |
| `/quit`           | Exit and record this session as an episode (Ctrl-C too) |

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

## Development phases

The agent was built in four phases, each solving the problem the previous
one exposed. The git history follows the same arc (`feat: ... (Phase N)`).

### Phase 1 — bare-bones memory (make it remember at all)

A chat loop with a hidden side-call: after every user message, a second
DeepSeek request (JSON mode) extracted durable facts, which went into a
SQLite table; on the next session, *every* stored fact was injected into the
system prompt as a "known context about the user" block.

- **Concept**: long-term memory as write-and-persist — the knowledge is
  generated from the conversation itself, and the store outlives the
  process while the context window does not.
- **Limitation exposed**: injection doesn't scale. Every new fact grows the
  prompt of every future session.

### Phase 2 — semantic retrieval (make it scale)

Facts get an embedding on write (fastembed, `bge-small-en-v1.5`, running
locally — DeepSeek has no embeddings endpoint). Each turn, the incoming
question is embedded and only the top-5 cosine-similar facts above a
relevance floor enter the prompt.

- **Concept**: RAG applied over the memory store itself — encoding on
  write, associative retrieval on read. Context cost is now constant in
  the size of the store.
- **Code**: `memory.py` (`MemoryStore._rank`, `recall`); `/recall <query>`
  exposes the ranking with scores.
- **Limitation exposed**: extraction and injection are still hidden
  machinery around the model — memory isn't behavior, it's plumbing.

### Phase 3 — agentic memory (make it deliberate)

The side-call and automatic injection are gone. The model gets two
OpenAI-style tools — `remember(fact)` and `recall(query)` — plus a policy
in the system prompt, and decides itself when to store and when to search.
An agentic loop streams each response, reassembles tool-call deltas,
executes the tools, feeds results back, and repeats until a final answer.

- **Concept**: memory formation and retrieval as *decisions* of the agent,
  visible in the transcript (`● memory saved`, `○ recalled`) instead of a
  black box.
- **Code**: `main.py` (`TOOLS`, `stream_turn`, `run_turn`).
- **Limitation exposed**: remembering by appending accumulates stale and
  contradictory facts as the user's life changes.

### Phase 4 — freshness (keep it true)

`remember` now reconciles before it writes. Embedding similarity proposes
near-matching memories; an LLM judge classifies the new fact as *duplicate*
(re-confirm the old row's `updated_at`), *update* ("prefers Python" →
"prefers Java": overwrite the stale row in place, re-embed), or *new*
(insert). Judge failures degrade to insert — redundancy over data loss.

- **Concept**: consolidation — similarity can say "these look related",
  but contradiction vs. coexistence ("works at FPT" vs "works at Google")
  needs language understanding, so the verdict is an LLM call.
- **Code**: `main.py` (`remember_fact`, `judge_conflict`), `memory.py`
  (`find_similar`, `update`, `touch`, `updated_at` migration).
- **Limitation exposed**: everything stored was a timeless fact — the
  agent had no record of *events*, so "what did we do last session?" was
  unanswerable.

### Phase 5 — episodic memory (remember what happened)

At session end, one LLM call compresses the transcript into a short
past-tense episode record, embedded and appended to an `episodes` table.
`recall` searches facts and episodes together (results labeled, episodes
dated), and the latest episode is injected at startup so the agent greets
you with continuity.

- **Concept**: the episodic/semantic taxonomy made operational. The two
  types differ in *write discipline*, not just content: facts can become
  false, so they go through the Phase 4 judge and get overwritten;
  history cannot, so episodes are append-only with no consolidation.
  Summaries rather than raw transcripts — gist, not video replay.
  Procedural memory (learned workflows) remains deliberately out of scope.
- **Code**: `main.py` (`summarize_session`, continuity injection in
  `chat_loop`), `memory.py` (`save_episode`, `recall_all`,
  `latest_episode`).
