"""Phase 3: agentic long-term memory via tool calling.

Instead of a hidden extraction side-call, the model itself decides when to
store and search memory through two tools: remember(fact) and recall(query).
Each turn runs an agentic loop — the model may call tools (shown to the
user), receive their results, and only then produce its final answer.
"""

import json
import os
import sys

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
MAX_TOOL_ROUNDS = 5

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
- Do not invent memories. If recall returns nothing relevant, say you don't
  know yet.
- Do not remember transient content, small talk, or questions.
"""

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
                "Search long-term memory for facts relevant to a query. "
                "Returns the most similar stored facts with similarity scores."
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


def execute_tool(store: MemoryStore, name: str, arguments: dict) -> str:
    """Run a tool call against the memory store and return a JSON result."""
    if name == "remember":
        fact = arguments["fact"].strip()
        store.save([fact])
        console.print(f"[green]● memory saved:[/] {fact}")
        return json.dumps({"saved": fact})
    if name == "recall":
        query = arguments["query"].strip()
        results = store.recall(query)
        for fact, score in results:
            console.print(f"[blue]○ recalled ({score:.2f}):[/] {fact}")
        if not results:
            console.print(f"[dim]○ recall '{query}': nothing relevant[/]")
        return json.dumps(
            {"results": [{"fact": f, "similarity": round(s, 3)} for f, s in results]}
        )
    return json.dumps({"error": f"unknown tool: {name}"})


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
    """Agentic loop: stream, execute any tool calls, repeat until an answer."""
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
                result = execute_tool(store, call["function"]["name"], arguments)
            except (json.JSONDecodeError, KeyError) as exc:
                result = json.dumps({"error": str(exc)})
            history.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result}
            )
    console.print("[red]tool-call limit reached; asking for a final answer[/]")
    content, _ = stream_turn(client, model, history)
    history.append({"role": "assistant", "content": content})


def chat_loop(client: OpenAI, model: str, store: MemoryStore) -> None:
    history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    console.print(
        f"[bold]Memory agent ready[/] [dim]({model}, "
        f"{store.count()} memories stored)[/]"
    )
    console.print(
        "[dim]Commands: /memories to list all facts, "
        "/recall <query> to rank facts, /quit to exit.[/]\n"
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
            for mem_id, fact in stored:
                console.print(f"  [dim]\\[{mem_id}][/] {fact}")
            if not stored:
                console.print("  [dim](no memories yet)[/]")
            continue
        if user_input.startswith("/recall "):
            query = user_input.removeprefix("/recall ").strip()
            ranked = store.recall(query, top_k=store.count(), min_similarity=None)
            for fact, score in ranked:
                console.print(f"  [dim]{score:.2f}[/] {fact}")
            if not ranked:
                console.print("  [dim](no memories yet)[/]")
            continue

        history.append({"role": "user", "content": user_input})
        console.print("\n[bold magenta]agent>[/]")
        run_turn(client, model, store, history)
        console.print()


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
