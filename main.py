#!/usr/bin/env python3
"""
多模态理解智能体 — 交互式 CLI 入口

基于 Qwen3-VL:30B (Ollama) 的命令行对话界面，
支持图像上传、文档索引、记忆管理等功能。

用法::

    python main.py
"""

import os
import re
import sys
import signal

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from agent import MultimodalAgent

console = Console()

# ━━ 欢迎横幅 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BANNER = r"""
╔═══════════════════════════════════════════════════════════╗
║         Multimodal Understanding Agent                    ║
║         Powered by Qwen3-VL:30B                          ║
║                                                           ║
║  /image <path>   Attach image to next message             ║
║  /doc   <path>   Index document for RAG                   ║
║  /memory         Show memory statistics                   ║
║  /think          Toggle thinking display                  ║
║  /clear          Clear conversation history               ║
║  /save           Force-save memory                        ║
║  /help           Show this help                           ║
║  /quit           Exit                                     ║
║                                                           ║
║  Inline images:  Tell me about [img:photo.jpg]            ║
╚═══════════════════════════════════════════════════════════╝
"""

HELP_MD = """\
## Commands

| Command | Description |
|---------|-------------|
| `/image <path>` | Attach an image to your next message |
| `/doc <path>` | Index a document into the knowledge base |
| `/memory` | Display memory statistics |
| `/think` | Toggle display of model's internal reasoning |
| `/clear` | Clear conversation history (keeps long-term memory) |
| `/save` | Force-save all memory to disk |
| `/help` | Show this help |
| `/quit` | Exit the agent |

## Tips

- Reference images inline: `Tell me about [img:path/to/photo.jpg]`
- The agent **automatically** searches the web when information is lacking.
- Previously analysed images and conversations are **remembered** across sessions.
- Index documents with `/doc` to enable RAG-based Q&A.
"""

# 匹配内联图像引用： [img:path/to/photo.jpg]
_INLINE_IMG_RE = re.compile(r"\[img:(.*?)\]")


def _parse_inline_images(text: str):
    """从文本中提取 [img:xxx] 内联图像路径，返回 (清理后文本, 图像列表)。"""
    images = _INLINE_IMG_RE.findall(text)
    clean = _INLINE_IMG_RE.sub("", text).strip()
    return clean, images


def _tool_callback(name: str, args: dict):
    """工具调用回调：在终端展示当前正在调用的工具及其参数。"""
    arg_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
    console.print(f"  [dim]⚙ {name}({arg_str})[/dim]")


def main():
    """启动交互式 CLI 主循环。"""
    console.print(Panel(BANNER, style="bold cyan", expand=False))

    # Verify ollama connectivity
    try:
        import ollama
        ollama.list()
    except Exception as e:
        console.print(f"[bold red]Cannot connect to Ollama: {e}[/bold red]")
        console.print("[yellow]Make sure Ollama is running (ollama serve).[/yellow]")
        sys.exit(1)

    agent = MultimodalAgent()
    agent.on_tool_call = _tool_callback
    pending_images: list = []

    console.print("[dim]Agent ready. Type your message or /help for commands.[/dim]\n")

    # Graceful Ctrl-C in the main loop
    def _sigint(sig, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, _sigint)

    while True:
        try:
            user_input = console.input("[bold green]You > [/bold green]")
        except (EOFError, KeyboardInterrupt):
            agent.save()
            console.print("\n[yellow]Goodbye! Memory saved.[/yellow]")
            break

        user_input = user_input.strip()
        if not user_input:
            continue

        # ── Command dispatch ─────────────────────────────────────────
        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in ("/quit", "/exit"):
                agent.save()
                console.print("[yellow]Goodbye! Memory saved.[/yellow]")
                break

            elif cmd == "/help":
                console.print(Markdown(HELP_MD))

            elif cmd == "/image":
                if not arg:
                    console.print("[red]Usage: /image <path>[/red]")
                    continue
                img = os.path.expanduser(arg)
                if os.path.exists(img):
                    pending_images.append(os.path.abspath(img))
                    console.print(f"[cyan]✓ Image attached: {img}[/cyan]")
                    console.print("[dim]Type your message about this image.[/dim]")
                else:
                    console.print(f"[red]File not found: {img}[/red]")

            elif cmd == "/doc":
                if not arg:
                    console.print("[red]Usage: /doc <path>[/red]")
                    continue
                doc = os.path.expanduser(arg)
                with console.status("[bold cyan]Indexing document…[/bold cyan]"):
                    result = agent.index_document(doc)
                console.print(f"[cyan]{result}[/cyan]")

            elif cmd == "/memory":
                stats = agent.get_memory_stats()
                table = Table(title="Memory Statistics", show_lines=True)
                table.add_column("Category", style="cyan")
                table.add_column("Count", style="green", justify="right")
                for k, v in stats.items():
                    table.add_row(k.replace("_", " ").title(), str(v))
                console.print(table)

            elif cmd == "/think":
                agent.show_thinking = not agent.show_thinking
                flag = "ON" if agent.show_thinking else "OFF"
                console.print(f"[cyan]Thinking display: {flag}[/cyan]")

            elif cmd == "/clear":
                agent.clear_history()
                pending_images.clear()
                console.print("[yellow]Conversation history cleared.[/yellow]")

            elif cmd == "/save":
                agent.save()
                console.print("[cyan]Memory saved to disk.[/cyan]")

            else:
                console.print(f"[red]Unknown command: {cmd}  (try /help)[/red]")

            continue

        # ── Normal chat ──────────────────────────────────────────────
        user_input, inline_imgs = _parse_inline_images(user_input)
        all_images = pending_images + [
            os.path.abspath(os.path.expanduser(p)) for p in inline_imgs
        ]
        pending_images = []

        # Validate images
        valid_images = []
        for img in all_images:
            if os.path.exists(img):
                valid_images.append(img)
            else:
                console.print(f"[yellow]⚠ Image not found, skipped: {img}[/yellow]")

        if valid_images:
            console.print(
                f"[dim]Processing with {len(valid_images)} image(s)…[/dim]"
            )

        try:
            with console.status("[bold cyan]Thinking…[/bold cyan]"):
                response = agent.chat(
                    user_input,
                    valid_images if valid_images else None,
                )
            console.print()
            console.print("[bold blue]Assistant[/bold blue]")
            console.print(Markdown(response))
            console.print()
        except KeyboardInterrupt:
            console.print("\n[yellow]Generation interrupted.[/yellow]")
        except Exception as e:
            console.print(f"[bold red]Error: {e}[/bold red]")


if __name__ == "__main__":
    main()
