# Theme-day workflow: from "what should the AI do?" to training data

The scripts in this repo work for any task, but the **task file** and the
**code builder** are written only after the hackathon theme is known. This is
the agreed order of work. Steps 1–3 take about 30 minutes; skip to the app if
step 3 says the base model is good enough.

## 1. Pick the idea (whole team, first 2 hours)

Choose the idea and its core: the one thing that, if it works live, makes
the project obviously different. Lock the idea 2 hours after the theme is
revealed.

## 2. Agree on the AI job (15 minutes)

Pick **one** job for the small model and write down three answers. Fine-tune
at most one job; everything else uses the plain model or the cloud.

| Question | Example answer |
|---|---|
| **What does the model receive?** (input) | "A citizen's complaint, 1–5 sentences, Romanian, often without diacritics" |
| **What must it answer?** (exact JSON) | `{"department": "roads" \| "lighting" \| "waste" \| "parks" \| "other", "urgency": "low" \| "medium" \| "high", "street": string or null}` |
| **How do we know an answer is right?** | "Department and urgency match what a city-hall clerk would choose; street copied exactly from the text" |

Rules for a good format:
- **Short and flat**: a few fields, no nesting, no long free text.
- **`enum` wherever possible** (fixed list of values): far more reliable than free text.
- **`null` for missing information**, never a guess.
- **Copied values** (names, streets, amounts) are marked `"grounded": true`.
- The format is the contract between the app, the backend task and the training data: the backend task in the app repo (`backend/src/modules/ai/tasks/`) must use the **same fields and the same instruction**.

## 3. Test the base model first (15 minutes)

1. Write 10–20 realistic inputs by hand, with the correct answers.
2. Load the plain LFM3 in LM Studio and try them (AI test screen in the app, or LM Studio's chat).
3. Decide:
   - **Good enough** (most answers right, mistakes harmless): **do not fine-tune.** Improve the prompt, add one example to it, and spend the time on the app.
   - **Same kinds of mistakes again and again** (wrong category, broken format, Romanian confuses it): fine-tune. Keep these hand-written examples: they become seeds and test cases.

## 4. Write the task file (Claude + team, 30–60 minutes)

Give Claude the three answers from step 2 and the mistakes from step 3. Then:

| Who | What |
|---|---|
| **Claude** | Writes `tasks/<task>.json` from the agreed format: `student_system`, `teacher_instruction`, `input_instruction`, `fields`, and long lists of `scenarios`, `personas`, `styles`, `lengths` |
| **Claude** | Writes `code_templates/<task>.py`, **only if code can compute the answer** (extraction, formats, rule-based sorting). Not for judgement tasks such as urgency, tone or summaries. |
| **Team** | Writes **3–10 seed examples** by hand (domain knowledge decides quality). Cover the tricky cases: missing info, unusual wording, borderline categories. |

Check before generating:
- `student_system` is word for word the instruction the app's backend task sends.
- Every seed example passes: `python code_templates/<task>.py` prints sensible samples, and `validate.py` accepts the seeds.

## 5. Generate, clean, train, measure (Person 5, on Dominik's PC)

```powershell
python code_templates/generate.py --task tasks/<task>.json --builder <task> --count 600     # if a builder exists
python teacher_model/generate.py --task tasks/<task>.json --model <qwen id> --count 400     # Qwen in LM Studio
python validate.py --task tasks/<task>.json --test-size 30
python evaluate.py --task tasks/<task>.json --model <lfm3 id> --save data/eval_base.jsonl  # before
#   unload models -> fine-tune LFM3 on data/train.jsonl -> export GGUF Q4_K_M -> load in LM Studio
python evaluate.py --task tasks/<task>.json --model <your model id> --save data/eval_ours.jsonl  # after
```

Read ~5% of `data/train.jsonl` before training. Generation can run in the
background while the team builds the app.

## 6. Use the result

- **Clearly better** than the base model: switch the app to it (one line, `AI_MODEL` in `backend/.env`) and put the before/after number in the pitch, e.g. "fields correct: 61% → 89%".
- **Not clearly better**: keep the base model. Nothing is lost.
- Feature freeze is Saturday evening: no model switch after that.

## Starting a new Claude session for this

A new session does not remember earlier conversations. Start it with:

> Read WORKFLOW.md and README.md in this repo. The theme is "...". Our AI job is: input "...", answer "...". The base model's mistakes were: "...". Write the task file and, if it fits, the code builder.
