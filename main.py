"""Agentic chat loop with long-term memory (DeepSeek + SQLite).

Concept map (how this file relates to long-term memory research):

- WORKING vs LONG-TERM MEMORY. `history` (the message list sent to the
  model) is working memory: fast, complete, but gone when the process
  exits and bounded by the context window. MemoryStore (memory.py) is
  long-term memory: persistent, unbounded, but only useful through
  retrieval.

- MEMORY FORMATION IS A DECISION. Nothing is remembered automatically.
  The model itself chooses what is durable enough to encode by calling
  the `remember` tool (Phase 3 replaced a hidden extraction side-call
  with this — memory became visible, controllable behavior).

- RETRIEVAL IS A DECISION TOO. The model calls `recall` when it judges
  the answer may depend on stored knowledge. The tool runs RAG-style
  semantic search over the store and feeds the top matches back into
  working memory for this one turn.

- EPISODIC MEMORY (Phase 5). Facts are timeless; sessions are events. At
  exit, the transcript is compressed into a short past-tense episode
  record ("gist, not video replay") and appended to an episodes table.
  Episodes are append-only — history can't become false, so they skip
  the consolidation judge entirely. The latest episode is injected at
  startup so the agent opens with continuity, and `recall` searches
  facts and episodes together, labeled by type.

- CONSOLIDATION / FRESHNESS (Phase 4). Remembering is not appending.
  Before a new fact is inserted, we look for near-duplicate memories
  (embedding similarity) and let the LLM judge the relationship:
      duplicate  -> re-confirm the old fact (touch), don't store twice
      update     -> the world changed ("prefers Python" -> "prefers Java");
                    overwrite the stale row in place
      new        -> genuinely new information; insert
  Similarity search can only say "these look related"; deciding
  *contradiction vs. coexistence* ("works at FPT" vs "works at Google")
  requires language understanding, hence the LLM judge.
"""

import json
import os
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown

from memory import MemoryStore

# Windows consoles can default to cp1252, which can't encode ●/○ symbols.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

console = Console()

BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash"
MAX_TOOL_ROUNDS = 5  # safety cap so a confused model can't loop forever

# The system prompt defines the agent's memory *policy*: what counts as
# worth encoding, and when retrieval must happen. The mechanisms live in
# the tools; the judgment lives here.
SYSTEM_PROMPT = """\
You are a helpful personal assistant with persistent long-term memory.
Your memory is accessed ONLY through your tools — nothing is remembered
automatically.

Rules:
- When the user shares durable personal information (preferences, biography,
  ongoing projects, goals, constraints), call `remember` with a concise
  third-person fact, e.g. "User prefers Python". One call per fact.
- Before answering any question that might depend on stored knowledge about
  the user or past sessions, call `recall` with a short search query first.
  Recall searches both stored facts and summaries of past sessions
  (episodes) — episode results carry the date they happened.
- Do not invent memories. If recall returns nothing relevant, say you don't
  know yet.
- Do not remember transient content, small talk, or questions. Session
  narratives are recorded automatically as episodes — `remember` is only
  for durable facts.
"""

# Episode summarizer, run once when a session ends. Plain text output —
# the summary IS the episodic memory record.
SUMMARIZE_PROMPT = """\
Summarize this conversation as a brief episodic memory record for an AI
assistant: 2-4 sentences, past tense, third person ("the user...",
"the agent..."), covering the topics discussed, decisions made, and
outcomes. Return only the summary text.
"""

# Judge prompt for the freshness pass. Runs in DeepSeek's JSON mode, which
# requires the word "json" and an example of the output format in the prompt.
RECONCILE_PROMPT = """\
A new fact about the user has arrived. Compare it against existing memories
and decide the relationship:

- "duplicate": an existing memory already says this. target_id = that memory.
- "update": the new fact contradicts or supersedes an existing memory
  (a changed preference, job, plan...). target_id = the memory to replace.
- "new": it describes something no existing memory covers. target_id = null.

Return json in exactly this format:
{"action": "duplicate" | "update" | "new", "target_id": 3 or null}
"""

# OpenAI-style tool schemas (DeepSeek is API-compatible). These are the
# agent's only interface to its long-term memory.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": (
                "Store one durable fact about the user in long-term memory. "
                "Use a concise third-person statement."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "description": 'The fact to store, e.g. "User prefers Python".',
                    }
                },
                "required": ["fact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall",
            "description": (
                "Search long-term memory for entries relevant to a query. "
                "Returns the most similar stored facts and past-session "
                "episode summaries (dated), with similarity scores."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": 'What to look up, e.g. "programming language preference".',
                    }
                },
                "required": ["query"],
            },
        },
    },
]


# --- Freshness: reconcile a new fact with what's already stored -------------

def judge_conflict(
    client: OpenAI, model: str, new_fact: str, candidates: list[tuple[int, str, float]]
) -> dict:
    """Ask the LLM whether new_fact duplicates/updates an existing memory.

    Returns {"action": ..., "target_id": ...}. Any API or parsing failure
    degrades to {"action": "new"} — worst case we store a redundant fact,
    but we never lose one.
    """
    listing = "\n".join(f"- id {mem_id}: {fact}" for mem_id, fact, _ in candidates)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": RECONCILE_PROMPT},
                {
                    "role": "user",
                    "content": f"New fact: {new_fact}\n\nExisting memories:\n{listing}",
                },
            ],
            response_format={"type": "json_object"},
            max_tokens=256,
        )
        verdict = json.loads(response.choices[0].message.content)
        if verdict.get("action") in ("duplicate", "update", "new"):
            return verdict
    except Exception:
        pass
    return {"action": "new", "target_id": None}


def remember_fact(client: OpenAI, model: str, store: MemoryStore, fact: str) -> dict:
    """Consolidation instead of blind appending (the Phase 4 core).

    1. Embedding similarity proposes candidates that *look* related.
    2. The LLM judge decides duplicate / update / new.
    3. The store executes the verdict.
    """
    candidates = store.find_similar(fact)
    verdict = {"action": "new"} if not candidates else judge_conflict(
        client, model, fact, candidates
    )
    action = verdict["action"]
    target_id = verdict.get("target_id")
    known_ids = {mem_id for mem_id, _, _ in candidates}

    if action == "duplicate" and target_id in known_ids:
        old = next(f for mem_id, f, _ in candidates if mem_id == target_id)
        store.touch(target_id)
        console.print(f"[dim]≡ already known: {old}[/]")
        return {"status": "already_known", "existing_fact": old}

    if action == "update" and target_id in known_ids:
        old = next(f for mem_id, f, _ in candidates if mem_id == target_id)
        store.update(target_id, fact)
        console.print(f"[yellow]↻ memory updated:[/] {old} [dim]→[/] {fact}")
        return {"status": "updated", "old_fact": old, "new_fact": fact}

    store.save([fact])
    console.print(f"[green]● memory saved:[/] {fact}")
    return {"status": "saved", "fact": fact}


# --- Tool dispatch -----------------------------------------------------------

def execute_tool(
    client: OpenAI, model: str, store: MemoryStore, name: str, arguments: dict
) -> str:
    """Run one tool call and return its JSON result for the model."""
    if name == "remember":
        result = remember_fact(client, model, store, arguments["fact"].strip())
        return json.dumps(result)
    if name == "recall":
        query = arguments["query"].strip()
        # One search over both memory types: timeless facts and dated
        # episodes share the embedding space, results are labeled.
        results = store.recall_all(query)
        for r in results:
            if r["type"] == "fact":
                console.print(f"[blue]○ recalled ({r['similarity']:.2f}):[/] {r['text']}")
            else:
                console.print(
                    f"[magenta]◇ recalled episode ({r['similarity']:.2f}, "
                    f"{r['date']}):[/] {r['text']}"
                )
        if not results:
            console.print(f"[dim]○ recall '{query}': nothing relevant[/]")
        return json.dumps(
            {
                "results": [
                    {**r, "similarity": round(r["similarity"], 3)} for r in results
                ]
            }
        )
    return json.dumps({"error": f"unknown tool: {name}"})


# --- Episodic memory: session summarization ----------------------------------

def summarize_session(client: OpenAI, model: str, history: list[dict]) -> str | None:
    """Compress this session's transcript into one episodic record.

    Gist, not video replay: the full transcript (working memory) is
    discarded; only the summary persists. Returns None if the session had
    no real exchange or the API call fails — losing one episode is fine,
    crashing the exit path is not.
    """
    transcript = "\n".join(
        f"{msg['role']}: {msg['content']}"
        for msg in history
        if msg["role"] in ("user", "assistant") and msg.get("content")
    )
    if not any(msg["role"] == "user" for msg in history):
        return None
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SUMMARIZE_PROMPT},
                {"role": "user", "content": transcript},
            ],
            max_tokens=256,
        )
        summary = (response.choices[0].message.content or "").strip()
        return summary or None
    except Exception:
        return None


# --- Streaming + agentic loop --------------------------------------------------

def stream_turn(
    client: OpenAI, model: str, history: list[dict]
) -> tuple[str, list[dict]]:
    """Stream one model response; return (content, tool_calls).

    Content is live-rendered as markdown. Tool-call fragments arrive as
    streamed deltas keyed by index and are reassembled into the standard
    {"id", "type", "function": {"name", "arguments"}} shape.
    """
    stream = client.chat.completions.create(
        model=model, messages=history, tools=TOOLS, stream=True
    )
    content = ""
    calls: dict[int, dict] = {}
    with Live(Markdown(""), console=console, vertical_overflow="visible") as live:
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                content += delta.content
                live.update(Markdown(content))
            for tc in delta.tool_calls or []:
                entry = calls.setdefault(
                    tc.index, {"id": "", "name": "", "arguments": ""}
                )
                if tc.id:
                    entry["id"] = tc.id
                if tc.function and tc.function.name:
                    entry["name"] = tc.function.name
                if tc.function and tc.function.arguments:
                    entry["arguments"] += tc.function.arguments
    tool_calls = [
        {
            "id": entry["id"],
            "type": "function",
            "function": {"name": entry["name"], "arguments": entry["arguments"]},
        }
        for _, entry in sorted(calls.items())
    ]
    return content, tool_calls


def run_turn(
    client: OpenAI, model: str, store: MemoryStore, history: list[dict]
) -> None:
    """One user turn: stream, execute any tool calls, repeat until an answer.

    This loop is what makes it an *agent*: the model may interleave
    thinking, memory reads, and memory writes before committing to a reply.
    """
    for _ in range(MAX_TOOL_ROUNDS):
        content, tool_calls = stream_turn(client, model, history)
        if not tool_calls:
            history.append({"role": "assistant", "content": content})
            return
        history.append(
            {
                "role": "assistant",
                "content": content or None,
                "tool_calls": tool_calls,
            }
        )
        for call in tool_calls:
            try:
                arguments = json.loads(call["function"]["arguments"] or "{}")
                result = execute_tool(
                    client, model, store, call["function"]["name"], arguments
                )
            except (json.JSONDecodeError, KeyError) as exc:
                result = json.dumps({"error": str(exc)})
            # role=tool + tool_call_id is how the result gets back into
            # working memory, tied to the exact call that requested it.
            history.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result}
            )
    console.print("[red]tool-call limit reached; asking for a final answer[/]")
    content, _ = stream_turn(client, model, history)
    history.append({"role": "assistant", "content": content})


# --- CLI ---------------------------------------------------------------------

def chat_loop(client: OpenAI, model: str, store: MemoryStore) -> None:
    started_at = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())

    # Continuity injection: the latest episode enters the system prompt so
    # the agent knows how the previous session ended (recency-based read;
    # everything else goes through similarity-based recall).
    system_prompt = SYSTEM_PROMPT
    last = store.latest_episode()
    if last:
        summary, ended_at = last
        system_prompt += (
            f"\n## Previous session (ended {ended_at})\n{summary}\n"
            "If the user's first message relates to it, continue naturally."
        )

    history: list[dict] = [{"role": "system", "content": system_prompt}]
    console.print(
        f"[bold]Memory agent ready[/] [dim]({model}, {store.count()} facts, "
        f"{store.episode_count()} episodes stored)[/]"
    )
    if last:
        console.print(f"[dim]◇ last session ({last[1]}): {last[0]}[/]")
    console.print(
        "[dim]Commands: /memories facts, /episodes sessions, "
        "/recall <query> ranked search, /quit exit.[/]\n"
    )

    while True:
        try:
            user_input = console.input("[bold cyan]you>[/] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print()
            break
        if not user_input:
            continue
        if user_input == "/quit":
            break
        if user_input == "/memories":
            stored = store.all()
            for mem_id, fact, created, updated in stored:
                stamp = updated or created
                console.print(f"  [dim]\\[{mem_id}] ({stamp})[/] {fact}")
            if not stored:
                console.print("  [dim](no memories yet)[/]")
            continue
        if user_input == "/episodes":
            episodes = store.all_episodes()
            for ep_id, summary, ended_at in episodes:
                console.print(f"  [dim]\\[{ep_id}] ({ended_at})[/] {summary}")
            if not episodes:
                console.print("  [dim](no episodes yet)[/]")
            continue
        if user_input.startswith("/recall "):
            query = user_input.removeprefix("/recall ").strip()
            total = store.count() + store.episode_count()
            ranked = store.recall_all(query, top_k=total, min_similarity=None)
            for r in ranked:
                label = "fact   " if r["type"] == "fact" else "episode"
                console.print(f"  [dim]{r['similarity']:.2f} {label}[/] {r['text']}")
            if not ranked:
                console.print("  [dim](no memories yet)[/]")
            continue

        history.append({"role": "user", "content": user_input})
        console.print("\n[bold magenta]agent>[/]")
        run_turn(client, model, store, history)
        console.print()

    # Session over: consolidate the transcript into one episodic record.
    # The full history (working memory) is discarded; the gist persists.
    with console.status("[dim]recording this session as an episode...[/]"):
        summary = summarize_session(client, model, history)
    if summary:
        store.save_episode(summary, started_at)
        console.print(f"[magenta]◇ episode saved:[/] {summary}")


def main() -> None:
    load_dotenv()
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        sys.exit(
            "DEEPSEEK_API_KEY is not set. Add it to your environment or to a "
            ".env file in the project root."
        )
    model = os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)
    client = OpenAI(api_key=api_key, base_url=BASE_URL)
    with console.status("[dim]loading embedding model (first run downloads ~100 MB)...[/]"):
        store = MemoryStore()
    try:
        chat_loop(client, model, store)
    finally:
        store.close()


if __name__ == "__main__":
    main()
