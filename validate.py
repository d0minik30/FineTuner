"""
validate.py - clean the generated data and split it into train and test sets.

Drops an example when:
  - the teacher's answer was not valid JSON,
  - a field is missing, extra, the wrong type, or a date is not YYYY-MM-DD,
  - a "grounded" field holds a value that does not appear in the input
    (the teacher invented it),
  - the input is a duplicate of an earlier one (ignoring case and diacritics).

Writes, in the chat format that Unsloth / TRL fine-tuning expects:
  data/train.jsonl   - seed examples + most of the clean data
  data/test.jsonl    - held out, NEVER train on it; evaluate.py scores it
  data/rejected.jsonl - what was dropped and why, for a quick human look

The test set is drawn only from --test-source (default "teacher"), because
natural, model-written texts are closer to what real users type than
template-generated ones. Template examples always go to training.

Example (from the repo root):
  python validate.py --task tasks/example_extract.json --test-size 30
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from common import check_output, fold, load_task, read_jsonl, student_messages, write_jsonl


def to_chat_row(task: dict, input_text: str, output: dict) -> dict:
    """One training example: the student's real prompt plus the perfect answer."""
    messages = student_messages(task, input_text)
    messages.append({"role": "assistant", "content": json.dumps(output, ensure_ascii=False)})
    return {"messages": messages}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--raw", nargs="+", default=["data/raw_teacher.jsonl", "data/raw_templates.jsonl"],
                        help="generated files to read (missing ones are skipped)")
    parser.add_argument("--test-source", default="teacher",
                        help='take the test set only from rows with this "source" ("any" = all)')
    parser.add_argument("--test-size", type=int, default=30, help="examples held out for evaluation")
    parser.add_argument("--seed", type=int, default=42, help="random seed for the split")
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()

    task = load_task(args.task)
    reasons: Counter[str] = Counter()
    seen: set[str] = set()
    clean: list[dict] = []
    rejected: list[dict] = []

    # Seed inputs count as "seen", so generated copies of them are dropped.
    for seed in task.get("seed_examples") or []:
        seen.add(fold(seed["input"]))

    for path in args.raw:
        if not Path(path).exists():
            print(f"(skipping {path}: not found)")
            continue
        for row in read_jsonl(path):
            if row.get("task") not in (None, task["name"]):
                continue
            input_text = (row.get("input") or "").strip()
            output = row.get("output")
            problems: list[str] = []
            if not input_text:
                problems.append("empty input")
            elif fold(input_text) in seen:
                problems.append("duplicate input")
            elif not isinstance(output, dict):
                problems.append("answer is not valid JSON")
            else:
                problems = check_output(output, task, input_text)

            if problems:
                for problem in problems:
                    reasons[problem] += 1
                rejected.append({"input": input_text, "output": output, "problems": problems})
                continue
            seen.add(fold(input_text))
            clean.append({"input": input_text, "output": output, "source": row.get("source", "unknown")})

    rng = random.Random(args.seed)
    rng.shuffle(clean)
    if args.test_source == "any":
        pool = clean
    else:
        pool = [r for r in clean if r["source"] == args.test_source]
    if len(pool) < args.test_size:
        raise SystemExit(
            f"Only {len(pool)} clean examples from source '{args.test_source}' for a test set of "
            f"{args.test_size}. Generate more, lower --test-size, or use --test-source any."
        )
    test = pool[: args.test_size]
    test_ids = {id(r) for r in test}
    train = [r for r in clean if id(r) not in test_ids]

    # Hand-written seeds are the best data we have: always train on them.
    for seed in task.get("seed_examples") or []:
        problems = check_output(seed["output"], task, seed["input"])
        if problems:
            raise SystemExit(f"Seed example is inconsistent with the task: {problems}\n{seed['input']}")
        train.append(seed)

    write_jsonl(f"{args.out_dir}/train.jsonl", [to_chat_row(task, r["input"], r["output"]) for r in train])
    write_jsonl(f"{args.out_dir}/test.jsonl", [{"input": r["input"], "expected": r["output"]} for r in test])
    write_jsonl(f"{args.out_dir}/rejected.jsonl", rejected)

    total = len(clean) + len(rejected)
    print(f"Read {total} generated examples: {len(clean)} clean, {len(rejected)} rejected.")
    by_source = Counter(r["source"] for r in clean)
    print("  clean by source: " + ", ".join(f"{k} {v}" for k, v in sorted(by_source.items())))
    for reason, count in reasons.most_common():
        print(f"  rejected - {reason}: {count}")
    print(f"Wrote {len(train)} to train.jsonl (incl. seeds) and {len(test)} to test.jsonl.")
    print("Spot-check about 5% of train.jsonl by hand before training.")


if __name__ == "__main__":
    main()
