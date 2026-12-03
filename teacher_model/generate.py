"""
generate.py - let a bigger local "teacher" model (e.g. Qwen3.5-9B in LM Studio)
create training examples for the small model (LFM3).

Each example takes two calls:
  1. WRITE: the teacher writes a realistic input text. A random scenario,
     writer, style and length are picked for every example, so the data is
     varied instead of 1,000 near-copies. (temperature 0.9)
  2. LABEL: the teacher answers that input with the task's JSON, guided by
     the hand-written seed examples. (temperature 0, JSON schema)

Results are APPENDED to the output file, so you can stop with Ctrl+C and run
again later to add more. Nothing is checked here: run validate.py next.

Example (PowerShell, from the repo root):
  python teacher_model/generate.py --task tasks/example_extract.json --model qwen3.5-9b --count 500
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root: common.py

from common import append_jsonl, chat, extract_json, json_schema_for, load_task

WRITER_SYSTEM = (
    "You write realistic example texts for a dataset. "
    "Output ONLY the text itself: no title, no quotes, no explanation."
)


def writer_prompt(task: dict, rng: random.Random) -> str:
    """Build a different writing request for every example."""
    lines = [task["input_instruction"], ""]
    for key, label in (("scenarios", "Situation"), ("personas", "Written by"),
                       ("styles", "Style"), ("lengths", "Length")):
        options = task.get(key) or []
        if options:
            lines.append(f"{label}: {rng.choice(options)}")
    field_names = list(task["fields"].keys())
    shown = rng.sample(field_names, k=rng.randint(max(1, len(field_names) // 2), len(field_names)))
    lines.append(f"Information to include (invent realistic values): {', '.join(shown)}.")
    lines.append("Leave out everything else. Use invented details only, never real people.")
    seeds = task.get("seed_examples") or []
    if seeds:
        sample = rng.sample(seeds, k=min(2, len(seeds)))
        lines.append("")
        lines.append("Two examples of the kind of text wanted (do NOT copy them):")
        for seed in sample:
            lines.append(f"- {seed['input']}")
    return "\n".join(lines)


def label_messages(task: dict, input_text: str) -> list[dict[str, str]]:
    """Few-shot prompt for the teacher: rules, then the seed examples as a dialogue."""
    import json

    field_rules = []
    for name, spec in task["fields"].items():
        rule = f"- {name} ({spec['type']})"
        if spec["type"] == "date":
            rule += ": format YYYY-MM-DD"
        if spec["type"] == "enum":
            rule += f": one of {', '.join(spec['values'])}"
        if spec.get("description"):
            rule += f". {spec['description']}"
        field_rules.append(rule)
    system = (
        f"{task['teacher_instruction']}\n\n"
        "Answer with ONE JSON object containing exactly these fields:\n"
        + "\n".join(field_rules)
        + "\nUse null when the information is not in the text. Never guess or invent a value."
    )
    messages = [{"role": "system", "content": system}]
    for seed in task.get("seed_examples") or []:
        messages.append({"role": "user", "content": seed["input"]})
        messages.append({"role": "assistant", "content": json.dumps(seed["output"], ensure_ascii=False)})
    messages.append({"role": "user", "content": input_text})
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, help="task file, e.g. tasks/example_extract.json")
    parser.add_argument("--model", required=True, help="teacher model id as LM Studio shows it")
    parser.add_argument("--base-url", default="http://localhost:1234/v1", help="OpenAI-compatible server")
    parser.add_argument("--api-key", default=None, help="only for servers that need one")
    parser.add_argument("--count", type=int, default=100, help="how many examples to create")
    parser.add_argument("--out", default="data/raw_teacher.jsonl", help="file to append to")
    parser.add_argument("--seed", type=int, default=None, help="random seed, for repeatable runs")
    args = parser.parse_args()

    task = load_task(args.task)
    schema = json_schema_for(task)
    rng = random.Random(args.seed)
    started = time.time()
    ok = failed = 0

    for index in range(1, args.count + 1):
        try:
            input_text = chat(args.base_url, args.model,
                              [{"role": "system", "content": WRITER_SYSTEM},
                               {"role": "user", "content": writer_prompt(task, rng)}],
                              temperature=0.9, max_tokens=400, api_key=args.api_key)
            raw_label = chat(args.base_url, args.model, label_messages(task, input_text),
                             temperature=0.0, max_tokens=400, schema=schema, api_key=args.api_key)
        except RuntimeError as error:
            print(f"[{index}] error: {error}")
            failed += 1
            if failed >= 5 and ok == 0:
                raise SystemExit("Stopping: the first calls all failed. Check the server and model id.")
            continue

        output = extract_json(raw_label)
        append_jsonl(args.out, {
            "task": task["name"],
            "source": "teacher",
            "input": input_text,
            "output": output,
            "raw_label": None if output is not None else raw_label,
        })
        ok += 1
        if index % 10 == 0 or index == args.count:
            per_item = (time.time() - started) / index
            print(f"{index}/{args.count} done, {per_item:.1f}s each, "
                  f"about {per_item * (args.count - index) / 60:.0f} min left")

    print(f"Finished: {ok} written to {args.out}, {failed} failed calls. Next: python validate.py")


if __name__ == "__main__":
    main()
