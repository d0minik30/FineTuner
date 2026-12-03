# code_templates/ – data made by code only

A **builder** (one Python file per task) invents the answer first, then
writes the text from it with varied templates. Every label is correct by
construction. No model, no GPU, thousands of examples per second.

```powershell
python code_templates/example_extract.py          # print 5 samples to look at
python code_templates/generate.py --task tasks/example_extract.json --builder example_extract --count 1000
```

Output: `data/raw_templates.jsonl`.

## Writing a builder for a new task

Copy `example_extract.py` to `<your_task>.py` and keep one function:

```python
def make_example(rng) -> tuple[str, dict]:
    # 1. invent the answer (leave some fields out -> None)
    # 2. write the text FROM that answer, many different ways
    # 3. return (text, answer)
```

Good builders vary: which fields appear, their order, number and date
formats, upper/lower case, diacritics or not, writing style, small typos in
the filler words (never in the values). `generate.py` checks every example
against the task file and stops if the builder made an invalid one.

Works best for tasks where code can know the answer: extraction, formats,
rule-based classification. For "judge" tasks (urgency, tone, summaries) use
the teacher model instead.
