"""
evaluate.py - score a model on the held-out test set.

Run it twice with the SAME settings: once on the base model (before
fine-tuning) and once on the fine-tuned model. The difference is your pitch
number, e.g. "fields correct: 61% -> 89%".

Prints:
  valid JSON  - answers that were a usable JSON object
  all correct - answers where every field matched
  per field   - accuracy of each field
Writes every answer to --save so you can see what went wrong.

Example:
  python evaluate.py --task tasks/example_extract.json --model lfm3-1.7b
  python evaluate.py --task tasks/example_extract.json --model lfm3-ours --save data/eval_ours.jsonl
"""
from __future__ import annotations

import argparse
import time
from collections import Counter

from common import chat, extract_json, json_schema_for, load_task, read_jsonl, same_value, student_messages, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--model", required=True, help="model id as the server shows it")
    parser.add_argument("--base-url", default="http://localhost:1234/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--test", default="data/test.jsonl")
    parser.add_argument("--no-schema", action="store_true",
                        help="do not force JSON output (test the model's own formatting)")
    parser.add_argument("--save", default="data/eval_results.jsonl")
    args = parser.parse_args()

    task = load_task(args.task)
    schema = None if args.no_schema else json_schema_for(task)
    rows = read_jsonl(args.test)
    fields = list(task["fields"].keys())
    field_ok: Counter[str] = Counter()
    valid = all_correct = 0
    results = []
    started = time.time()

    for index, row in enumerate(rows, 1):
        try:
            raw = chat(args.base_url, args.model, student_messages(task, row["input"]),
                       temperature=0.0, max_tokens=400, schema=schema, api_key=args.api_key)
        except RuntimeError as error:
            raise SystemExit(f"Call {index} failed: {error}")
        answer = extract_json(raw)
        matches = {}
        if answer is not None:
            valid += 1
            for name in fields:
                matches[name] = same_value(row["expected"].get(name), answer.get(name))
                field_ok[name] += matches[name]
            all_correct += all(matches.values())
        results.append({"input": row["input"], "expected": row["expected"], "answer": answer,
                        "raw": raw if answer is None else None, "matches": matches})

    count = len(rows)
    seconds = (time.time() - started) / max(count, 1)
    write_jsonl(args.save, results)

    def pct(value: int) -> str:
        return f"{100 * value / count:5.1f}%"

    print(f"Model: {args.model}   test examples: {count}   {seconds:.1f}s per answer")
    print(f"  valid JSON : {pct(valid)}")
    print(f"  all correct: {pct(all_correct)}")
    for name in fields:
        print(f"  {name:<12}: {pct(field_ok[name])}")
    print(f"Answers saved to {args.save}")


if __name__ == "__main__":
    main()
