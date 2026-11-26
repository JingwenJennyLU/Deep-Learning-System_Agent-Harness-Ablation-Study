#!/usr/bin/env python3
"""Prompt assembly for the harness ablation experiment (SPEC section 3).

The harness takes a condition name (SPEC section 3.3) and a prompt record and
returns a fully rendered (system_message, user_message) pair.

Blocks (SPEC section 3.1):
    PERSONA     system   ablatable in no_persona    content: persona file
    TASK        system   never ablated               content: fixed string
    PLANNING    system   ablatable in no_planning    content: fixed string
    LENGTH      system   never ablated               content: fixed string
    FORMATTING  system   ablatable in no_formatting  content: fixed string
    MEMORY      user     ablatable in no_memory      content: thread_context field
    POST        user     never ablated               content: post field

Ablated blocks are removed entirely, with no substitute text (SPEC section 3.2).

Also implements the --dump-conditions mode required by SPEC section 10.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration: model ids live here, in exactly one place (SPEC section 2).
# ---------------------------------------------------------------------------
MAIN_MODEL = "qwen3.8-27b"    # every reported result
DEBUG_MODEL = "qwen3-1.7b"    # harness development only

# ---------------------------------------------------------------------------
# Fixed block strings (SPEC section 3.1). Verbatim.
# ---------------------------------------------------------------------------
TASK = (
    "You are participating in a discussion on an online social platform. "
    "Write a single reply to the post shown below."
)

PLANNING = (
    "Before you reply, think through what the post is actually saying, what "
    "your reaction to it is, and what you want your reply to convey. Then "
    "write the reply."
)

LENGTH = "Your reply must be between 80 and 150 words."

FORMATTING = (
    "Write in plain prose. Do not use markdown, headings, bullet points, or "
    "numbered lists. Do not open with a greeting or close with a signature. "
    "Output only the text of the reply itself, with no preamble and no "
    "commentary about the task."
)

# Order is the SPEC section 3.1 order; blocks are joined with a single blank
# line in this order (SPEC section 3.2).
SYSTEM_BLOCK_ORDER = ["persona", "task", "planning", "length", "formatting"]
USER_BLOCK_ORDER = ["memory", "post"]

# Which blocks are present in each condition (SPEC section 3.3).
CONDITIONS: dict[str, dict[str, bool]] = {
    "full":          {"persona": True,  "task": True, "planning": True,
                      "length": True,   "formatting": True, "memory": True,
                      "post": True},
    "no_persona":    {"persona": False, "task": True, "planning": True,
                      "length": True,   "formatting": True, "memory": True,
                      "post": True},
    "no_memory":     {"persona": True,  "task": True, "planning": True,
                      "length": True,   "formatting": True, "memory": False,
                      "post": True},
    "no_planning":   {"persona": True,  "task": True, "planning": False,
                      "length": True,   "formatting": True, "memory": True,
                      "post": True},
    "no_formatting": {"persona": True,  "task": True, "planning": True,
                      "length": True,   "formatting": False, "memory": True,
                      "post": True},
}

# Blocks that must be present in every condition (SPEC section 3.2).
REQUIRED_BLOCKS = ("task", "length", "post")


class HarnessError(RuntimeError):
    """Raised when a rendering would violate the SPEC section 3.2 invariants."""


def load_prompts(path: Path) -> dict[str, dict]:
    """Load prompt records (SPEC section 3.1: prompt_id, category,
    thread_context, post). Returns {prompt_id: record}, preserving file order."""
    prompts: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for field in ("prompt_id", "category", "thread_context", "post"):
                if field not in rec:
                    raise HarnessError(
                        f"{path}:{lineno}: prompt record missing field {field!r}"
                    )
            if rec["prompt_id"] in prompts:
                raise HarnessError(
                    f"{path}:{lineno}: duplicate prompt_id {rec['prompt_id']!r}"
                )
            prompts[rec["prompt_id"]] = rec
    if not prompts:
        raise HarnessError(f"{path}: no prompt records found")
    return prompts


def load_persona(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise HarnessError(f"{path}: persona file is empty")
    return text


def render_blocks(
    condition: str,
    prompt: dict,
    persona: str,
) -> tuple[str, str, dict[str, bool]]:
    """Render (system_message, user_message, blocks_present) for a condition.

    Blocks are joined with a single blank line, in SPEC section 3.1 order.
    Ablated blocks are removed entirely, with no substitute text.

    Raises HarnessError if the rendering would be missing TASK, LENGTH or
    POST (SPEC section 3.2: raise rather than send the request).
    """
    if condition not in CONDITIONS:
        raise HarnessError(
            f"unknown condition {condition!r}; expected one of {sorted(CONDITIONS)}"
        )
    present = CONDITIONS[condition]

    block_texts = {
        "persona": persona,
        "task": TASK,
        "planning": PLANNING,
        "length": LENGTH,
        "formatting": FORMATTING,
        "memory": prompt["thread_context"],
        "post": prompt["post"],
    }

    system_message = "\n\n".join(
        block_texts[name] for name in SYSTEM_BLOCK_ORDER if present[name]
    )
    user_message = "\n\n".join(
        block_texts[name] for name in USER_BLOCK_ORDER if present[name]
    )

    for name in REQUIRED_BLOCKS:
        if not present[name]:
            raise HarnessError(
                f"condition {condition!r} would be rendered without the "
                f"required {name.upper()} block; refusing to send the request"
            )
    if not system_message.strip() or not user_message.strip():
        raise HarnessError(
            f"condition {condition!r} rendered an empty message; refusing to "
            f"send the request"
        )

    return system_message, user_message, dict(present)


# ---------------------------------------------------------------------------
# --dump-conditions mode (SPEC section 10)
# ---------------------------------------------------------------------------

def dump_conditions(
    prompt_id: str,
    prompts: dict[str, dict],
    persona: str,
    out_path: Path,
) -> str:
    """Render all five conditions for one prompt and write them verbatim to
    out_path, with a per-condition header and a visible marker per block."""
    if prompt_id not in prompts:
        raise HarnessError(
            f"prompt_id {prompt_id!r} not found; available: "
            f"{', '.join(prompts)}"
        )
    prompt = prompts[prompt_id]
    lines: list[str] = [
        "# Ablation cleanliness dump (SPEC section 10)",
        f"# prompt_id: {prompt_id}",
        "# Each block is delimited by a '>>> BLOCK: <NAME>' marker line.",
        "# Ablated blocks are listed with [ABLATED] and carry no text.",
        "# Everything between a marker and the next marker is the verbatim",
        "# rendered block content; '<<< end' marks the end of the message.",
        "",
    ]
    for condition in CONDITIONS:
        system_message, user_message, present = render_blocks(
            condition, prompt, persona
        )
        lines.append("=" * 78)
        lines.append(f"CONDITION: {condition}")
        lines.append("=" * 78)
        lines.append("")
        lines.append("--- system_message ---")
        for name in SYSTEM_BLOCK_ORDER:
            if present[name]:
                lines.append(f">>> BLOCK: {name.upper()}")
                lines.append(block_text_for(condition, name, prompt, persona))
            else:
                lines.append(f">>> BLOCK: {name.upper()} [ABLATED]")
        lines.append("<<< end system_message")
        lines.append("")
        lines.append("--- user_message ---")
        for name in USER_BLOCK_ORDER:
            if present[name]:
                lines.append(f">>> BLOCK: {name.upper()}")
                lines.append(block_text_for(condition, name, prompt, persona))
            else:
                lines.append(f">>> BLOCK: {name.upper()} [ABLATED]")
        lines.append("<<< end user_message")
        lines.append("")
    text = "\n".join(lines)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return text


def block_text_for(condition: str, name: str, prompt: dict, persona: str) -> str:
    """Verbatim text of one present block (helper for the dump)."""
    block_texts = {
        "persona": persona,
        "task": TASK,
        "planning": PLANNING,
        "length": LENGTH,
        "formatting": FORMATTING,
        "memory": prompt["thread_context"],
        "post": prompt["post"],
    }
    return block_texts[name]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dump-conditions", action="store_true",
        help="render all five conditions for one prompt (SPEC section 10)",
    )
    parser.add_argument("--prompt-id", help="prompt_id for --dump-conditions")
    parser.add_argument(
        "--prompts", type=Path, default=Path("prompts.jsonl"),
        help="path to the prompts jsonl file (default: prompts.jsonl)",
    )
    parser.add_argument(
        "--persona", type=Path, default=Path("persona.txt"),
        help="path to the persona file (default: persona.txt)",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("evidence/conditions_dump.txt"),
        help="output path for --dump-conditions "
             "(default: evidence/conditions_dump.txt)",
    )
    args = parser.parse_args(argv)

    if not args.dump_conditions:
        parser.error("nothing to do: pass --dump-conditions")
    if not args.prompt_id:
        parser.error("--prompt-id is required with --dump-conditions")

    prompts = load_prompts(args.prompts)
    persona = load_persona(args.persona)
    dump_conditions(args.prompt_id, prompts, persona, args.out)
    print(f"wrote {args.out} ({len(CONDITIONS)} conditions for {args.prompt_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
