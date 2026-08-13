"""Phase 2: long-term memory agent with semantic retrieval.

Chat loop -> extract durable facts -> store in SQLite with embeddings.
Each turn, only the facts semantically relevant to the current question
are retrieved (cosine similarity, top-k) and injected into context.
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

console = Console()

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


def build_system_prompt(relevant: list[tuple[str, float]]) -> str:
    if relevant:
        known = "\n".join(f"- {fact}" for fact, _ in relevant)
    else:
        known = "Nothing relevant stored."
    return (
        "You are a helpful personal assistant with long-term memory.\n\n"
        "## Stored memories relevant to the user's current message\n"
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


def chat_loop(client: OpenAI, model: str, store: MemoryStore) -> None:
    # The system message is rebuilt every turn with only the memories
    # relevant to the current question — that's the RAG half of the demo.
    history: list[dict] = [{"role": "system", "content": build_system_prompt([])}]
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

        relevant = store.recall(user_input)
        for fact, score in relevant:
            console.print(f"[blue]○ recalled ({score:.2f}):[/] {fact}")
        history[0] = {"role": "system", "content": build_system_prompt(relevant)}

        history.append({"role": "user", "content": user_input})
        console.print("\n[bold magenta]agent>[/]")
        reply = stream_reply(client, model, history)
        history.append({"role": "assistant", "content": reply})
        console.print()

        with console.status("[dim]checking for facts to remember...[/]"):
            new_facts = extract_facts(client, model, user_input)
        if new_facts:
            store.save(new_facts)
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
    with console.status("[dim]loading embedding model (first run downloads ~100 MB)...[/]"):
        store = MemoryStore()
    try:
        chat_loop(client, model, store)
    finally:
        store.close()


if __name__ == "__main__":
    main()
