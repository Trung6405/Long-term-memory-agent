"""Phase 1: bare-bones long-term memory agent.

Chat loop -> extract durable facts -> store in SQLite -> inject stored
facts into the system prompt of every new session.
"""

import json
import os
import sqlite3
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown

console = Console()

DB_PATH = Path(__file__).parent / "memory.db"
BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash"

EXTRACTION_PROMPT = """\
Extract durable facts about the user worth remembering long-term from their
message: preferences, biography, ongoing projects, goals, constraints.
Ignore transient content, small talk, and questions.

Return json in exactly this format:
{"facts": ["fact 1", "fact 2"]}

If there is nothing worth remembering, return {"facts": []}.
"""


# --- Memory layer (SQLite) ---------------------------------------------------

def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fact TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
        """
    )
    conn.commit()
    return conn


def load_memories(conn: sqlite3.Connection) -> list[tuple[int, str]]:
    rows = conn.execute("SELECT id, fact FROM memories ORDER BY id").fetchall()
    return rows


def save_facts(conn: sqlite3.Connection, facts: list[str]) -> None:
    conn.executemany(
        "INSERT INTO memories (fact) VALUES (?)", [(f,) for f in facts]
    )
    conn.commit()


# --- Chat + extraction (DeepSeek) --------------------------------------------

def build_system_prompt(memories: list[tuple[int, str]]) -> str:
    if memories:
        known = "\n".join(f"- {fact}" for _, fact in memories)
    else:
        known = "None yet."
    return (
        "You are a helpful personal assistant.\n\n"
        "## Known context about the user (from previous sessions)\n"
        f"{known}"
    )


def extract_facts(client: OpenAI, model: str, user_message: str) -> list[str]:
    """Ask the model for durable facts in the user's message.

    DeepSeek JSON mode can occasionally return empty content; any empty or
    malformed response is treated as "no facts" so the chat never crashes.
    """
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": EXTRACTION_PROMPT},
                {"role": "user", "content": user_message},
            ],
            response_format={"type": "json_object"},
            max_tokens=512,
        )
        content = response.choices[0].message.content
        facts = json.loads(content)["facts"]
        return [f.strip() for f in facts if isinstance(f, str) and f.strip()]
    except (json.JSONDecodeError, KeyError, TypeError, IndexError):
        return []


def stream_reply(client: OpenAI, model: str, history: list[dict]) -> str:
    """Stream the assistant reply, live-rendering it as markdown."""
    stream = client.chat.completions.create(
        model=model, messages=history, stream=True
    )
    reply = ""
    with Live(Markdown(""), console=console, vertical_overflow="visible") as live:
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                reply += chunk.choices[0].delta.content
                live.update(Markdown(reply))
    return reply


def chat_loop(client: OpenAI, model: str, conn: sqlite3.Connection) -> None:
    memories = load_memories(conn)
    history = [{"role": "system", "content": build_system_prompt(memories)}]
    console.print(
        f"[bold]Memory agent ready[/] [dim]({model}, "
        f"{len(memories)} memories loaded)[/]"
    )
    console.print("[dim]Commands: /memories to list stored facts, /quit to exit.[/]\n")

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
            stored = load_memories(conn)
            for mem_id, fact in stored:
                console.print(f"  [dim]\\[{mem_id}][/] {fact}")
            if not stored:
                console.print("  [dim](no memories yet)[/]")
            continue

        history.append({"role": "user", "content": user_input})
        console.print("\n[bold magenta]agent>[/]")
        reply = stream_reply(client, model, history)
        history.append({"role": "assistant", "content": reply})
        console.print()

        with console.status("[dim]checking for facts to remember...[/]"):
            new_facts = extract_facts(client, model, user_input)
        if new_facts:
            save_facts(conn, new_facts)
            for fact in new_facts:
                console.print(f"[green]● memory saved:[/] {fact}")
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
    conn = init_db()
    try:
        chat_loop(client, model, conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
