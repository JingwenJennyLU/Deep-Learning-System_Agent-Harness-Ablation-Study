#!/usr/bin/env python3
"""Runner for the harness ablation experiment (SPEC sections 4 and 5).

Contract implemented here:
  - Sampling parameters from SPEC section 4, identical for all five
    conditions, including the resolved request shape from SPEC section 2.2.
  - Concurrency 4-8 (CONCURRENCY below), exponential backoff on HTTP 429 and
    5xx and on transient connection-level failures (refusals, read timeouts,
    resets; base 2s, max 5 attempts).
  - Resumable by (prompt_id, condition, sample_index) triples already present
    in the outputs file. A truncated final line (a kill -9 mid-append) is
    dropped at startup with a log message; a corrupt non-final line aborts.
  - Prompts in the outer loop, conditions in the inner loop (interleaved, not
    blocked), samples 0..k-1 within each condition.
  - Append-only writes with a flush after each record.
  - Records that exhaust all attempts are written to the failures file with
    the error; they are never silently dropped.
  - Record schema is exactly SPEC section 5 (plus the 'unclosed' flag that
    SPEC section 6.1 requires on unclosed  records).
  - A record whose model is not the configured model is never appended to
    the outputs file (SPEC section 2 debug-model rule / section 5.1).
  - Reasoning tripwire (SPEC section 5.1): if message.reasoning_content is
    present on more than 1% of calls, the run aborts.

Configuration:
  DLS_QWEN_BASE_URL and DLS_QWEN_API_KEY are read from the environment.
  They are checked only for non-emptiness and are never printed or logged.

Usage (all paths relative to the repository root):
  python run_experiment.py                                  # main run
  python run_experiment.py --debug \\
      --prompts prompts_stub.jsonl --persona persona_stub.txt

Pilot-only flags (the main run uses none of them; with no flags the run is
unchanged): --k, --conditions, --prompt-ids, --out. The effective k,
condition subset and prompt-id subset are recorded in the run log line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from harness import (
    CONDITIONS,
    DEBUG_MODEL,
    MAIN_MODEL,
    HarnessError,
    load_persona,
    load_prompts,
    render_blocks,
)

# ---------------------------------------------------------------------------
# Configuration (SPEC sections 2 and 4)
# ---------------------------------------------------------------------------
TEMPERATURE = 0.8
TOP_P = 0.9
MAX_TOKENS = 400
SAMPLES_PER_PROMPT = 10
CONCURRENCY = 6                  # SPEC section 5.1: 4-8, not higher
RETRY_BASE_S = 2.0               # SPEC section 5.1: exponential backoff base 2s
MAX_ATTEMPTS = 5                 # SPEC section 5.1: max 5 attempts
REASONING_TRIPWIRE = 0.01        # SPEC section 5.1: abort above 1% of calls
REQUEST_TIMEOUT_S = 300

# Resolved request shape for every call (SPEC section 2.2).
REASONING_REQUEST = {"chat_template_kwargs": {"enable_thinking": False}}

RESULTS_DIR = Path("results")
DEBUG_DIR = Path("results/debug")


class RunnerConfig:
    def __init__(self, debug: bool, out: Path | None = None) -> None:
        self.debug = debug
        self.model = DEBUG_MODEL if debug else MAIN_MODEL
        self.run_tag = "debug" if debug else "main"
        self.outputs_dir = DEBUG_DIR if debug else RESULTS_DIR
        self.outputs_file = (
            out if out is not None else self.outputs_dir / "raw_outputs.jsonl"
        )
        self.failures_file = self.outputs_file.parent / "failures.jsonl"


def require_env() -> tuple[str, str]:
    """Read the endpoint and key from the environment.

    Both values are checked only for non-emptiness. They are never printed,
    logged, or otherwise exposed, including on the failure path.
    """
    base_url = os.environ.get("DLS_QWEN_BASE_URL", "")
    api_key = os.environ.get("DLS_QWEN_API_KEY", "")
    missing = [
        name
        for name, value in (
            ("DLS_QWEN_BASE_URL", base_url),
            ("DLS_QWEN_API_KEY", api_key),
        )
        if not value
    ]
    if missing:
        sys.exit(
            "refusing to run: the following environment variables are unset "
            f"or empty: {', '.join(missing)}"
        )
    return base_url.rstrip("/"), api_key


def harness_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def compute_seed(prompt_id: str, condition: str, sample_index: int) -> int:
    """SPEC section 4: seed = int(sha256(f"{prompt_id}|{condition}|{sample_index}").hexdigest()[:8], 16)."""
    digest = hashlib.sha256(
        f"{prompt_id}|{condition}|{sample_index}".encode("utf-8")
    ).hexdigest()
    return int(digest[:8], 16)


def strip_think_tags(text: str) -> tuple[str, bool, bool]:
    """SPEC section 6.1, applied to produce response_text on every record.

    Returns (cleaned_text, had_think_tag, unclosed). A  with no matching
    closing tag is flagged had_think_tag=True, unclosed=True (and, per SPEC
    section 6.1, such a record is excluded from metrics by the metrics step,
    not here).
    """
    had_think_tag = "<think>" in text
    if not had_think_tag:
        return text.strip(), False, False
    cleaned = []
    rest = text
    while "<think>" in rest:
        head, _, tail = rest.partition("<think>")
        cleaned.append(head)
        if "</think>" not in tail:
            return "".join(cleaned).strip(), True, True
        _, _, rest = tail.partition("</think>")
    cleaned.append(rest)
    return "".join(cleaned).strip(), True, False


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def chat_completion(
    base_url: str, api_key: str, body: dict
) -> dict:
    """One request to {base_url}/chat/completions. Returns the parsed JSON
    body. Raises urllib.error.HTTPError on any HTTP error status."""
    req = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_request_body(system_message: str, user_message: str,
                       model: str, seed: int) -> dict:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "seed": seed,
        **REASONING_REQUEST,
    }


def call_with_retries(
    base_url: str, api_key: str, body: dict,
) -> tuple[dict, str | None, str | None, int]:
    """Retry on HTTP 429, 5xx, and transient connection-level errors
    (refusals, read timeouts, resets) with exponential backoff (base 2s, max
    5 attempts). Returns (response, None, None, attempts) on success or
    (None, error_string, error_type, attempts) after the attempts are
    exhausted or on a non-retryable error."""
    delay = RETRY_BASE_S
    last_error = ""
    last_type = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return chat_completion(base_url, api_key, body), None, None, attempt
        except urllib.error.HTTPError as e:
            last_type = f"HTTPError {e.code}"
            last_error = f"HTTP {e.code} (attempt {attempt}/{MAX_ATTEMPTS}): {e.read()[:500]!r}"
            if (e.code == 429 or 500 <= e.code < 600) and attempt < MAX_ATTEMPTS:
                time.sleep(delay)
                delay *= 2
                continue
            return None, last_error, last_type, attempt
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            # Transient connection-level failure (refusal, read timeout,
            # reset): same backoff as 429/5xx.
            last_type = type(e).__name__
            last_error = f"{last_type} (attempt {attempt}/{MAX_ATTEMPTS}): {e}"
            if attempt < MAX_ATTEMPTS:
                time.sleep(delay)
                delay *= 2
                continue
            return None, last_error, last_type, attempt
        except ValueError as e:
            # Malformed response body: not transient; to the failures file.
            return None, f"ValueError (attempt {attempt}/{MAX_ATTEMPTS}): {e}", \
                "ValueError", attempt
    return None, last_error, last_type, MAX_ATTEMPTS


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

class JsonlAppender:
    """Append-only writer with a flush after each record (SPEC section 5.1).
    Thread-safe: one writer lock, one open handle per file."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def append(self, path: Path, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()


def load_done_triples(outputs_file: Path) -> set[tuple[str, str, int]]:
    """(prompt_id, condition, sample_index) triples already present in the
    outputs file (SPEC section 5.1 resumability).

    A kill -9 mid-append can leave a truncated final line. If the final line
    does not parse, it is dropped (the file is rewritten without it) and the
    recovery is logged. A corrupt non-final line still aborts: the file
    would be internally inconsistent and resuming over it is unsafe.
    """
    if not outputs_file.exists():
        return set()
    lines = outputs_file.read_text(encoding="utf-8").splitlines()
    last_nonempty = max(
        (i for i, l in enumerate(lines) if l.strip()), default=None
    )
    done: set[tuple[str, str, int]] = set()
    dropped_index: int | None = None
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            if i == last_nonempty:
                dropped_index = i
                continue
            sys.exit(
                f"aborting: {outputs_file}:{i + 1} is not valid JSON and is "
                "not the final line; refusing to resume over a corrupt "
                "outputs file"
            )
        done.add(
            (rec["prompt_id"], rec["condition"], rec["sample_index"])
        )
    if dropped_index is not None:
        kept = [l for i, l in enumerate(lines) if i != dropped_index]
        outputs_file.write_text(
            "\n".join(kept).rstrip("\n") + "\n", encoding="utf-8"
        )
        print(
            f"resume: dropped a truncated final line at "
            f"{outputs_file}:{dropped_index + 1} that did not parse as JSON; "
            f"rewrote the file without it"
        )
    return done


# ---------------------------------------------------------------------------
# Record construction
# ---------------------------------------------------------------------------

class ReasoningTripwire:
    """SPEC section 5.1: count calls whose response carries
    message.reasoning_content; abort the run above 1% of calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total = 0
        self.with_reasoning = 0
        self.tripped = False

    def observe(self, has_reasoning_content: bool, record_name: str) -> bool:
        with self._lock:
            self.total += 1
            if has_reasoning_content:
                self.with_reasoning += 1
                print(
                    f"WARNING: {record_name}: response carries "
                    "message.reasoning_content; the enable_thinking flag may "
                    "no longer be honored",
                    file=sys.stderr,
                )
            if self.total > 0 and self.with_reasoning / self.total > REASONING_TRIPWIRE:
                self.tripped = True
                print(
                    f"REASONING TRIPWIRE TRIPPED: {self.with_reasoning}/{self.total} "
                    "calls carry reasoning_content (> "
                    f"{REASONING_TRIPWIRE:.0%}); aborting the run",
                    file=sys.stderr,
                )
            return self.tripped


def build_record(
    cfg: RunnerConfig,
    run_id: str,
    commit: str,
    prompt: dict,
    condition: str,
    sample_index: int,
    seed: int,
    system_message: str,
    user_message: str,
    blocks_present: dict[str, bool],
    resp: dict,
    latency_s: float,
) -> dict:
    choice = resp["choices"][0]
    message = choice["message"]
    model_returned = resp.get("model")

    # SPEC section 2 / section 5.1: a record whose model is not the
    # configured model must not be appended to the outputs file.
    if model_returned != cfg.model:
        raise AssertionError(
            f"refusing to append a record: endpoint returned model "
            f"{model_returned!r}, expected {cfg.model!r}"
        )

    raw_response = message["content"]
    has_reasoning_content = "reasoning_content" in message
    reasoning_chars = (
        len(message["reasoning_content"]) if has_reasoning_content else 0
    )
    response_text, had_think_tag, unclosed = strip_think_tags(raw_response)
    usage = resp.get("usage", {})

    return {
        "run_id": run_id,
        "harness_commit": commit,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prompt_id": prompt["prompt_id"],
        "category": prompt["category"],
        "condition": condition,
        "sample_index": sample_index,
        "blocks_present": blocks_present,
        "system_message": system_message,
        "user_message": user_message,
        "model": model_returned,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "seed": seed,
        "reasoning_request": REASONING_REQUEST,
        "raw_response": raw_response,
        "has_reasoning_content": has_reasoning_content,
        "reasoning_chars": reasoning_chars,
        "response_text": response_text,
        "had_think_tag": had_think_tag,
        "unclosed": unclosed,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "latency_s": latency_s,
    }


# ---------------------------------------------------------------------------
# Run loop
# ---------------------------------------------------------------------------

def process_one(
    cfg: RunnerConfig,
    base_url: str,
    api_key: str,
    run_id: str,
    commit: str,
    prompt: dict,
    condition: str,
    sample_index: int,
    persona: str,
    tripwire: ReasoningTripwire,
    appender: JsonlAppender,
) -> str:
    """Process one (prompt, condition, sample_index) triple. Returns
    'ok', 'failed', or 'skipped' is handled by the caller. Raises
    HarnessError on a rendering violation (never sends the request)."""
    prompt_id = prompt["prompt_id"]
    record_name = f"{prompt_id}/{condition}/{sample_index}"
    if tripwire.tripped:
        return "aborted"

    seed = compute_seed(prompt_id, condition, sample_index)
    system_message, user_message, blocks_present = render_blocks(
        condition, prompt, persona
    )
    body = build_request_body(system_message, user_message, cfg.model, seed)

    t0 = time.monotonic()
    resp, error, error_type, attempts_made = call_with_retries(
        base_url, api_key, body
    )
    latency_s = round(time.monotonic() - t0, 3)

    if resp is None:
        appender.append(
            cfg.failures_file,
            {
                "run_id": run_id,
                "harness_commit": commit,
                "timestamp_utc": datetime.now(timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "prompt_id": prompt_id,
                "category": prompt["category"],
                "condition": condition,
                "sample_index": sample_index,
                "model": cfg.model,
                "seed": seed,
                "attempts_made": attempts_made,
                "error_type": error_type,
                "error": error,
            },
        )
        print(f"[FAILED] {record_name}: {error.splitlines()[0]}")
        return "failed"

    record = build_record(
        cfg, run_id, commit, prompt, condition, sample_index, seed,
        system_message, user_message, blocks_present, resp, latency_s,
    )
    # Append the completed record first: a completed call is never dropped,
    # even if this is the call that trips the reasoning tripwire.
    appender.append(cfg.outputs_file, record)
    if tripwire.observe(record["has_reasoning_content"], record_name):
        return "aborted"
    return "ok"


def parse_csv_list(value: str) -> list[str]:
    """Comma-separated CLI list -> de-duplicated list, order preserved."""
    items: list[str] = []
    for item in value.split(","):
        item = item.strip()
        if item and item not in items:
            items.append(item)
    return items


def run(
    cfg: RunnerConfig,
    base_url: str,
    api_key: str,
    prompts: dict[str, dict],
    persona: str,
    k: int,
    condition_list: list[str],
    prompt_id_list: list[str],
) -> None:
    cfg.outputs_file.parent.mkdir(parents=True, exist_ok=True)

    commit = harness_commit()
    run_id = (
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        + "-"
        + cfg.run_tag
    )

    done = load_done_triples(cfg.outputs_file)
    if done:
        print(f"resuming: {len(done)} (prompt_id, condition, sample_index) "
              f"triples already present in {cfg.outputs_file}")

    # Interleaved order (SPEC section 5.1): prompts outer, conditions inner,
    # samples 0..k-1 within each condition. Prompt order is the prompts-file
    # order restricted to the selected ids; condition order is the SPEC
    # section 3.3 order restricted to the selected conditions. Resume keying
    # is unchanged: (prompt_id, condition, sample_index), so a subset run
    # resumes correctly against a file holding records outside the subset.
    tasks: list[tuple[dict, str, int]] = []
    total = 0
    for prompt_id in prompts:
        if prompt_id not in prompt_id_list:
            continue
        prompt = prompts[prompt_id]
        for condition in condition_list:
            for sample_index in range(k):
                total += 1
                if (prompt_id, condition, sample_index) in done:
                    continue
                tasks.append((prompt, condition, sample_index))

    print(f"run {run_id}: {total} total triples, {len(tasks)} to run, "
          f"model={cfg.model}, concurrency={CONCURRENCY}, k={k}, "
          f"conditions={','.join(condition_list)}, "
          f"prompt_ids={','.join(prompt_id_list)}")
    if not tasks:
        print("nothing to do")
        return

    tripwire = ReasoningTripwire()
    appender = JsonlAppender()
    ok = failed = 0
    completed = total - len(tasks)

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = [
            pool.submit(
                process_one, cfg, base_url, api_key, run_id, commit,
                prompt, condition, sample_index, persona, tripwire, appender,
            )
            for prompt, condition, sample_index in tasks
        ]
        for future in as_completed(futures):
            try:
                status = future.result()
            except HarnessError as e:
                # A rendering violation must abort, not be sent or dropped.
                sys.exit(f"aborting: {e}")
            if status == "aborted":
                for f in futures:
                    f.cancel()
                sys.exit(
                    "aborting run: reasoning tripwire tripped; the flag has "
                    "stopped being honored and the remaining records would "
                    "not be comparable"
                )
            completed += 1
            if status == "ok":
                ok += 1
            elif status == "failed":
                failed += 1
            print(f"[{completed}/{total}] "
                  f"ok={ok} failed={failed}")

    print(f"run {run_id} finished: {ok} new records, {failed} failures "
          f"(see {cfg.failures_file if failed else 'no failures'})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--debug", action="store_true",
        help=f"develop against {DEBUG_MODEL}; output goes to {DEBUG_DIR}/",
    )
    parser.add_argument(
        "--prompts", type=Path, default=Path("prompts.jsonl"),
        help="path to the prompts jsonl file (default: prompts.jsonl)",
    )
    parser.add_argument(
        "--persona", type=Path, default=Path("persona.txt"),
        help="path to the persona file (default: persona.txt)",
    )
    parser.add_argument(
        "--k", type=int, default=SAMPLES_PER_PROMPT,
        help=f"samples per (prompt, condition); default {SAMPLES_PER_PROMPT}",
    )
    parser.add_argument(
        "--conditions", type=str, default=None,
        help="comma-separated subset of the five SPEC section 3.3 condition "
             "names (default: all five)",
    )
    parser.add_argument(
        "--prompt-ids", type=str, default=None,
        help="comma-separated prompt_id values (default: all)",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="output path for raw records "
             f"(default: {RESULTS_DIR}/raw_outputs.jsonl, or "
             f"{DEBUG_DIR}/raw_outputs.jsonl under --debug); the failures "
             "file is written next to it",
    )
    args = parser.parse_args(argv)

    if args.k < 1:
        parser.error(f"--k must be >= 1, got {args.k}")

    if args.conditions is not None:
        condition_list = parse_csv_list(args.conditions)
        unknown = [c for c in condition_list if c not in CONDITIONS]
        if unknown:
            parser.error(
                f"unknown condition name(s) {unknown}; valid names: "
                f"{sorted(CONDITIONS)}"
            )
        if not condition_list:
            parser.error("--conditions named no conditions")
    else:
        condition_list = list(CONDITIONS)

    cfg = RunnerConfig(debug=args.debug, out=args.out)
    base_url, api_key = require_env()
    prompts = load_prompts(args.prompts)

    if args.prompt_ids is not None:
        prompt_id_list = parse_csv_list(args.prompt_ids)
        missing = [p for p in prompt_id_list if p not in prompts]
        if missing:
            sys.exit(
                f"prompt_id(s) not present in {args.prompts}: {missing}; "
                f"available: {sorted(prompts)}"
            )
        if not prompt_id_list:
            parser.error("--prompt-ids named no prompt ids")
    else:
        prompt_id_list = list(prompts)

    persona = load_persona(args.persona)
    run(cfg, base_url, api_key, prompts, persona,
        args.k, condition_list, prompt_id_list)
    return 0


if __name__ == "__main__":
    sys.exit(main())
