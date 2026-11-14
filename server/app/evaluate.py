"""Turns the recorded questions and answers into test-result numbers.

1. Run the test sessions (with consenting testers only), then, with the server running:
       python -m app.evaluate
   This writes docs/results/qa-log.csv (every question) and prints a summary in Markdown.
2. Open the CSV and fill the `correct` column by hand: y (right), n (wrong), or leave it empty.
3. Run again on the marked file to add accuracy:
       python -m app.evaluate --marked ../docs/results/qa-log.csv
"""

import argparse
import csv
import json
import statistics
import urllib.request
from pathlib import Path

from app.assistant.safety import NOT_SURE_PATTERNS, normalize_language, remove_safety_claims
from app.config import REPO_ROOT

COLUMNS = ["id", "asked_at", "language", "source", "question", "answer", "confidence", "rules",
           "total_ms", "stt_ms", "answer_ms", "correct", "notes"]


def fetch(server: str, limit: int) -> list[dict]:
    with urllib.request.urlopen(f"{server}/ask/history?limit={limit}", timeout=10) as response:
        history = json.load(response)
    return [
        {
            "id": qa["id"], "asked_at": qa["asked_at"], "language": qa["language"], "source": qa["source"],
            "question": qa["question"], "answer": qa["answer"], "confidence": qa["confidence"],
            "rules": " ".join(qa["rules_applied"]), "total_ms": qa["timings"].get("total_ms", ""),
            "stt_ms": qa["timings"].get("stt_ms", ""), "answer_ms": qa["timings"].get("answer_ms", ""),
            "correct": "", "notes": "",
        }
        for qa in reversed(history)  # Oldest first, the order the tests were run
    ]


def says_not_sure(row: dict) -> bool:
    language = normalize_language(row["language"])
    return bool(NOT_SURE_PATTERNS[language].search(row["answer"]))


def seconds(values: list[str]) -> str:
    numbers = sorted(float(v) / 1000 for v in values if v not in ("", None))
    if not numbers:
        return "–"
    p90 = numbers[min(len(numbers) - 1, int(0.9 * len(numbers)))]
    return f"{statistics.median(numbers):.1f} s / {p90:.1f} s"


def percent(part: int, whole: int) -> str:
    return f"{part} / {whole} ({100 * part / whole:.0f}%)" if whole else "–"


def summary(rows: list[dict]) -> str:
    lines = ["| Language | Questions | Voice | Response time (median / 90th pct) | Says \"not sure\" "
             "| \"Safe\" in the final answer | Safety rule rewrote an answer | Correct (marked) |",
             "|---|---|---|---|---|---|---|---|"]
    for language in ["en", "fr", "ar", "all"]:
        group = [r for r in rows if language == "all" or r["language"] == language]
        if not group:
            continue
        marked = [r for r in group if r["correct"].strip().lower() in ("y", "n")]
        right = sum(1 for r in marked if r["correct"].strip().lower() == "y")
        leaked = sum(1 for r in group if remove_safety_claims(r["answer"], r["language"])[1])
        rewritten = sum(1 for r in group if "no_safety_claims" in r["rules"].split())
        lines.append(
            f"| {language.upper() if language != 'all' else '**All**'} | {len(group)} "
            f"| {sum(1 for r in group if r['source'] == 'voice')} | {seconds([r['total_ms'] for r in group])} "
            f"| {percent(sum(1 for r in group if says_not_sure(r)), len(group))} | {leaked} | {rewritten} "
            f"| {percent(right, len(marked))} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="http://localhost:8100")
    parser.add_argument("--limit", type=int, default=200, help="How many of the latest questions (max 200)")
    parser.add_argument("--marked", type=Path, help="A qa-log.csv with the `correct` column filled in")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "results" / "qa-log.csv")
    args = parser.parse_args()

    if args.marked:
        with args.marked.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
    else:
        rows = fetch(args.server, args.limit)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        # utf-8-sig so Excel shows Arabic correctly
        with args.out.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} questions to {args.out}\n")
    print(summary(rows))


if __name__ == "__main__":
    main()
