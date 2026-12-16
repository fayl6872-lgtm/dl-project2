# Teaching Qwen arithmetic with fewer than 1M trainable parameters

NYU Deep Learning (CS-GY 6953) · Fall 2026 · Project 2

**A12** scored **300/300** on validation and **598/600** across both leaderboard splits.
It uses 995,328 LoRA parameters on a frozen Qwen2.5-0.5B-Instruct model.

[Final adapter](adapters/A12) · [Submitted CSV](results/testb_4.csv) · [Inference script](a_columns/full_arch.py) · [Executed notebook](results.ipynb)

| Run | Training | Parameters | Easy | Medium | Hard | Val /300 | Public /180 | Private /420 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A9 | Carry-first continuation | 811,008 | 100 | 100 | 100 | 300 | 178 | 418 |
| A12-sft | Carry-first SFT | 995,328 | 100 | 100 | 99 | 299 | — | — |
| **A12** | **SFT + 16 GRPO steps** | **995,328** | **100** | **100** | **100** | **300** | **180** | **418** |
| B0 | Frozen model | 0 | 95 | 42 | 3 | 140 | — | — |
| B1 | Starter GRPO | 540,672 | 97 | 42 | 3 | 142 | 85 | 196 |
| B7 | Split-product SFT | 540,672 | 100 | 99 | 94 | 293 | 173 | 408 |
| B8b | B7 + filtered GRPO | 540,672 | 100 | 99 | 94 | 293 | 178 | 413 |

Each difficulty has 100 validation questions. Test counts are reconstructed from Kaggle scores.
The [experiment index](results/experiment_manifest.csv) lists 22 submissions and 11 controls.
The [notebook](results.ipynb) re-scores 26 validation runs, checks the final CSV and reproduces the plots and filtering analysis on CPU without course files or model downloads. Seven controls have only log summaries. A2–A8 and A11 are included for re-scoring only.

**Reproduction note.** The table shows the original GPU results. A12 scored 300/300 with seed 2026 and 299/300 with seeds 7 and 11. On CPU, the saved seed 2026 adapter scored 299/300 in both FP32 (missed `validation_0127`) and BF16 (`--bf16`, missed `validation_0209`). CPU inference reproduced the A9 and B8b validation scores and all three submitted CSVs byte for byte.

## Reproduce the submission

Run from the repository root with Python 3.11. Extract the course archive so that
`data/` contains `train.csv`, `validation.csv`, `test.csv` and `sample_submission.csv`.

```bash
python -m pip install -r requirements.txt
python -m zipfile -e project2_data.zip data
python predict.py A12
python a_columns/full_arch.py predict --adapter adapters/A12 --csv predictions/testb_4.csv
```

The first model load downloads the [pinned Qwen revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).
The original submission command writes a new CSV and JSON of raw completions. Compare the CSV with [testb_4.csv](results/testb_4.csv). It requires a fresh output name.

`predict.py` defaults to validation and prints overall accuracy, accuracy by difficulty and parameter count.
It also accepts a new CSV containing `id,expression`. Each pipeline uses one fixed prompt, one greedy completion and the [course parser](reward.py). A12 uses batches of 48 and a 128-token cap.

```bash
python predict.py A12-sft
python predict.py A9
python predict.py B8b
python predict.py A12 --data data/test.csv --out predictions/A12.csv
```

## Train from the frozen model

**A1 · First experiment.** With the A prompt and a 64-token cap, the frozen model scored **2/300** (298 invalid responses). Two epochs of answer-only SFT raised this to **169/300**, and 80 GRPO steps reached **177/300**. Run the original recipe with BF16 CUDA after setting up `data/`. Use `--replay` to check the three recorded scores without Qwen or the course CSVs.

```bash
python a_columns/train_a1.py
python a_columns/train_a1.py --replay
```

**A · [Structured worked solutions](a_columns/)**. The training code builds column operations for the supplied training rows. A12 fits rank-9 query, value and output adapters (alpha 18) for nine epochs. It uses 1,797 retained targets, with each of the 300 product-minus questions included three times. GRPO then samples four completions for each of six prompts per step.

```bash
python a_columns/full_arch.py fit --config qvo9 --seeds 2026 --out runs
python predict.py A12 --adapter runs/qvo9-s2026/adapter
```

**B · [Model-written solutions](b_traces/)**. B7 uses 1,839 filtered demonstrations. B8b continues B7 on the 461 hard questions it missed at least once in eight attempts. The compressed [sample cache](b_traces/samples.json.gz) preserves the original distinct training completions in order and the eight-sample success counts. Training defaults to seed 42.

```bash
python predict.py B0
python -m b_traces.train B1
python predict.py B1
python -m b_traces.train B7
python predict.py B7
python -m b_traces.train B8b
python predict.py B8b --adapter runs/B8b/adapter
```

Use a fresh run directory for training. Pass `--adapter` to evaluate a new fit when the same run ID has a bundled checkpoint.

<details>
<summary>Cross-validation, continuations and B ablations</summary>

```bash
# Five grouped folds for adapter placement and four folds for GRPO schedules
python a_columns/cv_arch.py
python a_columns/cv_grpo.py

# A9 uses 1,440 training rows. A10 adds back the 360 held-out rows.
python a_columns/train_holdout_continuation.py A9
python a_columns/train_holdout_continuation.py A10

# B5a/B5b start from B4. B8a starts from B7.
for run in B4 B5a B5b B6 B8a B9 B9b B13a B11 B11b; do
  python -m b_traces.train "$run"
  python predict.py "$run"
done
for run in B7 B11 B11b B13a; do
  python -m b_traces.train "$run" --seed 43
  python predict.py "$run-s43"
done
```

To regenerate B7 and B8b samples, start in a clean checkout and run the following sequence.
Sampling uses seed 0. Different hardware can change which traces pass filtering.

```bash
python -m b_traces.sample B4
python -m b_traces.sample B7
python -m b_traces.train B7 --fresh
python -m b_traces.sample B8b
python -m b_traces.train B8b --fresh
```

</details>

## Environment and credits

The shared requirements cover both pipelines. A12 was originally trained in BF16 on an RTX 4090 with Python 3.13, PyTorch 2.11.0, Transformers 5.26.0, PEFT 0.15.2 and Accelerate 1.7.0. B7 and B8b used a Tesla T4. Use CUDA for full training. Hardware and library versions can affect generated tokens and training outcomes.

The course starter kit supplies the parser, reward and baseline. The experiments use PyTorch, Transformers, PEFT and TRL. OpenAI Codex and Anthropic Claude assisted with code and verification. ChatGPT assisted with the report.
