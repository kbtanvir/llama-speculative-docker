#!/usr/bin/env python3
"""Measure generation speed without and with the draft model on the same prompts.

Restarts the server twice through `make`, so any setting can be passed on the
command line: make bench CTX=16384 NCMOE=15
Standard library only.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = os.environ.get("PORT", "8080")
BASE = f"http://localhost:{PORT}"
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "500"))
RUNS = int(os.environ.get("RUNS", "1"))
DRAFT = os.environ.get("DRAFT_FILE", "Qwen_Qwen3-0.6B-Q8_0.gguf")
PROMPTS = json.loads((ROOT / "bench" / "prompts.json").read_text())


def make(target, *args):
    subprocess.run(["make", "-s", target, *args], cwd=ROOT, check=True)


def wait_ready(timeout=300):
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"{BASE}/health", timeout=5):
                return
        except OSError:
            time.sleep(3)
    sys.exit("server did not become healthy; check `make logs`")


def complete(prompt):
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "seed": 1,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    request = urllib.request.Request(
        f"{BASE}/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)["timings"]


def measure(draft_file):
    make("up", f"DRAFT_FILE={draft_file}")
    wait_ready()
    complete("Say hello.")  # warm-up, not counted
    tokens = ms = drafted = accepted = 0
    for _ in range(RUNS):
        for prompt in PROMPTS:
            t = complete(prompt)
            tokens += t["predicted_n"]
            ms += t["predicted_ms"]
            drafted += t.get("draft_n", 0)
            accepted += t.get("draft_n_accepted", 0)
    return tokens, tokens / (ms / 1000), accepted / drafted if drafted else None


def main():
    if not DRAFT:
        sys.exit("DRAFT_FILE is empty; the benchmark needs a draft model to compare")
    try:
        results = [("off", measure("")), (DRAFT, measure(DRAFT))]
    finally:
        make("down")
    baseline = results[0][1][1]
    print("\n| Draft model | Tokens generated | Tokens/s | Speed-up | Acceptance |")
    print("|---|---|---|---|---|")
    for name, (tokens, speed, rate) in results:
        acceptance = f"{rate:.1%}" if rate is not None else "-"
        print(f"| {name} | {tokens} | {speed:.2f} | {speed / baseline:.2f}x | {acceptance} |")


if __name__ == "__main__":
    main()
