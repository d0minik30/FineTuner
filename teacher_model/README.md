# teacher_model/ – data written by a bigger local model

A bigger model (e.g. **Qwen3.5-9B** in LM Studio) writes realistic, varied
input texts and answers them. Natural wording, any task, no code to write:
only the task file changes. Labels can be wrong, so `validate.py` drops
broken JSON and values that are not in the text.

```powershell
# LM Studio: load the teacher model, Developer tab -> start server (localhost:1234)
python teacher_model/generate.py --task tasks/example_extract.json --model <teacher id> --count 500
```

Output: `data/raw_teacher.jsonl` (appended, so you can stop and continue).
Speed: about 3–6 s per example on an RTX 5070 laptop GPU.
Check the teacher model's license allows training on its outputs.
