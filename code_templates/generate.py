"""
code_templates/generate.py - make training examples with CODE ONLY.

No model, no GPU, no internet. A "builder" module (one per task, e.g.
example_extract.py) fills text templates with random invented values and
computes the correct answer itself, so every label is right by construction.
Thousands of examples take a few seconds.

Every example is checked against the task file before it is written: if the
builder produces something the task does not allow, it stops with an error
(that is a bug in the builder, not bad data).

Example (PowerShell, from the repo root):
  python code_templates/generate.py --task tasks/example_extract.json --builder example_extract --count 1000

On theme day: copy example_extract.py to <your_task>.py, rewrite it for the
new task, and pass --builder <your_task>.
"""
from __future__ import annotations

import argparse
import importlib
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # repo root: common.py
sys.path.insert(0, str(HERE))         # this folder: the builder modules

from common import append_jsonl, check_output, load_task  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, help="task file, e.g. tasks/example_extract.json")
    parser.add_argument("--builder", required=True, help="builder module in code_templates/, without .py")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--out", default="data/raw_templates.jsonl", help="file to append to")
    parser.add_argument("--seed", type=int, default=None, help="random seed, for repeatable runs")
    args = parser.parse_args()

    task = load_task(args.task)
    builder = importlib.import_module(args.builder)
    if not hasattr(builder, "make_example"):
        raise SystemExit(f"{args.builder}.py must define make_example(rng) -> (input_text, output_dict).")

    rng = random.Random(args.seed)
    for index in range(1, args.count + 1):
        input_text, output = builder.make_example(rng)
        problems = check_output(output, task, input_text)
        if problems:
            raise SystemExit(
                f"Builder bug in example {index}: {problems}\nInput: {input_text}\nOutput: {output}"
            )
        append_jsonl(args.out, {"task": task["name"], "source": "templates", "input": input_text, "output": output})

    print(f"Wrote {args.count} examples to {args.out}. Next: python validate.py --task {args.task}")


if __name__ == "__main__":
    main()
