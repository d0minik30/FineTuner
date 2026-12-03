# FineTuner

Make a fine-tuning dataset for a small local model (e.g. **LFM3-1.7B**),
clean it, and measure the result before and after training. Two ways to make
the data, used together:

| Folder | How the data is made | Needs | Strength |
|---|---|---|---|
| [`code_templates/`](code_templates/) | Code fills templates and computes the answer | Nothing (pure Python) | Always-correct labels, huge volume, exact edge cases |
| [`teacher_model/`](teacher_model/) | A bigger local model (e.g. Qwen3.5-9B) writes and answers texts | LM Studio + a model | Natural, varied wording, any kind of task |

Shared by both, in the repo root:

| File | Job |
|---|---|
| `tasks/<task>.json` | Describes the task: the small model's instruction, the JSON fields, variety lists, hand-written seed examples |
| `validate.py` | Drops bad, invented and duplicate examples; writes `data/train.jsonl` and a held-out `data/test.jsonl` |
| `evaluate.py` | Scores any model on the test set: valid JSON, all fields right, accuracy per field |
| `common.py` | Helpers used by everything above |

**Theme day:** follow [WORKFLOW.md](WORKFLOW.md) to agree on the AI job and the
data format *before* generating anything.

Only Python 3.10+ is needed. Run every command **from the repo root**.
Generated data goes to `data/`, which is in `.gitignore`.

## The whole flow

```powershell
# 0. Describe the task (theme day): copy and edit
copy tasks\example_extract.json tasks\my_task.json

# 1a. Code-generated data (write code_templates\my_task.py first, see its README)
python code_templates/generate.py --task tasks/my_task.json --builder my_task --count 600

# 1b. Teacher-generated data (LM Studio: load Qwen3.5-9B, start the server)
python teacher_model/generate.py --task tasks/my_task.json --model <qwen id> --count 400

# 2. Clean and split (test set = teacher data only, closest to real users)
python validate.py --task tasks/my_task.json --test-size 30

# 3. Score the base model BEFORE training (load LFM3 in LM Studio)
python evaluate.py --task tasks/my_task.json --model <lfm3 id> --save data/eval_base.jsonl

# 4. Unload all models, fine-tune LFM3 on data/train.jsonl (Unsloth / Liquid notebook),
#    export GGUF Q4_K_M, load it in LM Studio

# 5. Score AFTER training: the difference is the number for the pitch
python evaluate.py --task tasks/my_task.json --model <your model id> --save data/eval_ours.jsonl
```

Find a model's id while the LM Studio server runs:
`(Invoke-RestMethod http://localhost:1234/v1/models).data.id`

## Tips

- **Mix, don't flood.** Keep template data at most about 1–2× the teacher
  data (for example 600 + 400). Thousands of template examples can teach the
  model the template style instead of the task.
- **The test set must look like real use.** `validate.py` takes it from
  teacher data only (`--test-source teacher`). Use `--test-source any` only
  if you have no teacher data.
- **Read the data.** Look at ~5% of `data/train.jsonl` and at
  `data/rejected.jsonl` before training.
- **Same instruction everywhere.** `student_system` in the task file is used
  in training and must be the exact instruction the app sends to the model.

## Task file keys

| Key | Meaning |
|---|---|
| `name` | Short id of the task |
| `student_system` | Instruction the small model gets, in training and in the app |
| `teacher_instruction` | Extra rules for the teacher model when it answers |
| `input_instruction` | What kind of text the teacher should write |
| `fields` | Answer fields: `type` = `string`, `date` (YYYY-MM-DD), `number` or `enum` (+ `values`); `"grounded": true` = value must appear in the input |
| `scenarios`, `personas`, `styles`, `lengths` | Lists the teacher generator picks from at random |
| `seed_examples` | 3–10 perfect, hand-written examples: guide the teacher, always in training |

## Rules

- No real personal data anywhere: invent names and numbers.
- Check that the teacher model's license allows using its outputs to train
  another model. Do not use text from cloud AI services as training data
  unless their terms allow it.
- Never train on `data/test.jsonl`.
