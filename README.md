# MODERA

Binary log anomaly detection with ModernBERT-large.

## Backbone

[`answerdotai/ModernBERT-large`](https://huggingface.co/answerdotai/ModernBERT-large) — 395M params, 8K context.

```bash
huggingface-cli download answerdotai/ModernBERT-large --local-dir models/ModernBERT-large
```

## Datasets

Structured CSVs of BGL, HDFS_v1 and Thunderbird from [LogHub](https://github.com/logpai/loghub); Liberty from the [USENIX CFDR](https://www.usenix.org/cfdr-data). Place under `data/{dataset}/{name}.log_structured.csv` (Liberty: `data/Liberty/liberty2_structured.csv`).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## Usage

```bash
python build_dataset.py     # raw structured CSV -> windowed train/test
python train.py             # fine-tune ModernBERT-large
python eval.py              # evaluate the trained checkpoint
```

Hyperparameters and dataset selection live as constants at the top of each script; each constant can also be set through the matching `MODERA_*` environment variable.

## Line labels and probes

Optional settings of `train.py`:

- `MODERA_LINE_LOSS=1.0` trains with line labels: a second head scores every line and its loss is added to the window loss (attention pooling only).
- `MODERA_DEDUP=1` keeps one copy of each repeated line in a window, in first-occurrence order.
- `MODERA_USE_WD_EXEMPT=0` applies weight decay to bias and norm parameters too.

`eval.py` reads these settings and the training dtype from the checkpoint, and also saves line scores for line-label checkpoints; `MODERA_VAL_ONLY=1` scores the validation split only.

```bash
python probe_insert.py      # insert anomalous lines into normal windows and score them
python coverage_probe.py    # move, remove or swap anomalous lines in test windows and rescore with fixed weights
```

`coverage_probe.py` runs in two stages: `MODERA_STAGE=facts` first, then `MODERA_STAGE=score`.

## Lexical line classifiers

```bash
python lexical_baselines.py
```

Scores every line with four simple classifiers trained on line labels (line lookup, word and character TF-IDF logistic regression, window rate), takes the maximum over the lines of a window, picks the threshold on validation, and reports test F1, best F1 over all thresholds, regret, average precision, recall by window kind and F1 outside windows of categories unseen in training. Run `build_dataset.py` first; set `MODERA_DATASET` to `BGL`, `Liberty` or `Thunderbird`.
