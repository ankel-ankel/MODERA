import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, logging as hf_logging

hf_logging.set_verbosity_error()

from data_loader import JOIN_SEP, LogCollator, mask_log
from line_data import LineCollator, STRUCTURED, token_line_index, window_lines
from line_model import LineSupervisedClassifier
from model import ModernBertClassifier

ROOT = Path(__file__).resolve().parent
# chèn dòng bất thường của từng loại vào cửa sổ bình thường rồi chấm bằng checkpoint MODERA_CKPT
DATASET = os.environ.get("MODERA_DATASET", "Liberty")
CKPT = os.environ["MODERA_CKPT"]
TAG = os.environ.get("MODERA_PROBE_TAG", "probe")
N_PER_CAT = int(os.environ.get("MODERA_PROBE_N", "200"))
SEED = int(os.environ.get("MODERA_PROBE_SEED", "0"))
DOSE = os.environ.get("MODERA_PROBE_DOSE", "typical")
BATCH = 8
W = 100


def period_lines():
    s = pd.read_csv(ROOT / STRUCTURED[DATASET], usecols=["Label", "Content"]).dropna(subset=["Content"]).reset_index(drop=True)
    lab = np.asarray(s["Label"].astype(str).tolist(), dtype=object)
    con = np.asarray(s["Content"].astype(str).tolist(), dtype=object)
    n = (len(lab) - W) // W + 1
    return lab, con, int(n * 0.7), int(n * 0.8)


def masked_label_counts(lab, con, cut_train):
    counts = {}
    for k in range(cut_train * W):
        counts.setdefault(mask_log(con[k]), Counter())[lab[k]] += 1
    return counts


def category_table(lab, con, cut_train, masked_counts):
    alone, seen, example, counts = Counter(), Counter(), {}, {}
    for i in range(cut_train):
        l = lab[i * W:(i + 1) * W]
        cs = set(x for x in l if x != "-")
        for c in cs:
            seen[c] += 1
            alone[c] += len(cs) == 1
            counts.setdefault(c, []).append(int((l == c).sum()))
        for j in np.where(l != "-")[0]:
            example.setdefault(l[j], Counter())[con[i * W + j]] += 1
    rows = []
    for c in sorted(seen):
        raw = example[c].most_common(1)[0][0]
        mc = masked_counts[mask_log(raw)]
        rows.append({"category": c, "train_windows": seen[c], "train_windows_alone": alone[c],
                     "identifiable_from_window_labels": alone[c] > 0,
                     "typical_dose": max(1, int(round(float(np.median(counts[c]))))), "line": raw,
                     "masked_line_train_normal": int(mc["-"]), "masked_line_train_this_category": int(mc[c])})
    return rows


def null_lines(lab, con, cut_train, cut_val, base_masked, masked_counts):
    freq = Counter()
    for i in range(cut_train):
        if (lab[i * W:(i + 1) * W] == "-").all():
            freq.update(con[i * W:(i + 1) * W])
    null_freq = next(l for l, _ in freq.most_common() if mask_log(l) not in base_masked)
    novel = Counter()
    for i in range(cut_train, cut_val):
        if (lab[i * W:(i + 1) * W] == "-").all():
            novel.update(con[i * W:(i + 1) * W])
    null_novel = next(l for l, _ in novel.most_common()
                      if mask_log(l) not in masked_counts and mask_log(l) not in base_masked)
    return [{"category": "NULL_FREQ", "line": null_freq, "null": True},
            {"category": "NULL_NOVEL", "line": null_novel, "null": True}]


def dose_of(row):
    return 1 if DOSE == "1" else row["typical_dose"]


def insert_positions(rng, n_windows, k):
    span = min(W, max(10, 2 * k))
    return [sorted(rng.choice(span, size=k, replace=False).tolist()) for _ in range(n_windows)]


class ProbeDataset(Dataset):
    def __init__(self, windows, tok, max_len, dedup, line_mode):
        self.items = []
        for lines in windows:
            flags = [False] * len(lines)
            if line_mode:
                ml, anom = window_lines(lines, flags, dedup)
                enc = tok(JOIN_SEP.join(ml), max_length=max_len, truncation=True, return_offsets_mapping=True)
                self.items.append({"input_ids": enc["input_ids"], "token_line": token_line_index(ml, enc["offset_mapping"]),
                                   "line_anom": np.array(anom, dtype=bool), "label": "normal", "masked": ml})
            else:
                enc = tok(JOIN_SEP.join(mask_log(m) for m in lines), max_length=max_len, truncation=True)
                self.items.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "label": "normal"})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return {k: v for k, v in self.items[i].items() if k != "masked"}


def visible_copies(ds, windows, line, tok, max_len):
    target = mask_log(line)
    out = []
    for item, lines in zip(ds.items, windows):
        if "masked" in item:
            tl = np.asarray(item["token_line"])
            out.append(int(sum(1 for j, m in enumerate(item["masked"]) if m == target and (tl == j).any())))
        else:
            ml = [mask_log(m) for m in lines]
            enc = tok(JOIN_SEP.join(ml), max_length=max_len, truncation=True, return_offsets_mapping=True)
            last = max(b for a, b in enc["offset_mapping"])
            start, count = 0, 0
            for m in ml:
                count += m == target and start < last
                start += len(m) + len(JOIN_SEP)
            out.append(int(count))
    return out


@torch.no_grad()
def score(model, ds, collator, anomaly_id, normal_id, device):
    margin, linemargin = [], []
    for batch in DataLoader(ds, batch_size=BATCH, shuffle=False, collate_fn=collator):
        batch.pop("labels")
        inputs = {k: v.to(device) for k, v in batch.items()}
        res = model(**inputs)
        lg = res.logits.float()
        margin.append((lg[:, anomaly_id] - lg[:, normal_id]).cpu().numpy())
        if getattr(res, "line_logits", None) is not None:
            ll = res.line_logits.float()
            lm = (ll[..., anomaly_id] - ll[..., normal_id]).masked_fill(inputs["line_labels"] == -100, float("-inf"))
            linemargin.append(lm.max(dim=1).values.cpu().numpy())
    z = np.concatenate(margin)
    zl = np.concatenate(linemargin) if linemargin else None
    return z, zl


def record(z, zl):
    p = 1.0 / (1.0 + np.exp(-z))
    out = {"margin": z.astype(float).tolist(), "probs": p.round(6).tolist(), "line_margin": None, "linemax": None}
    if zl is not None:
        out["line_margin"] = zl.astype(float).tolist()
        out["linemax"] = (1.0 / (1.0 + np.exp(-zl))).round(6).tolist()
    return out


def main():
    device = torch.device(os.environ.get("MODERA_PROBE_DEVICE", "cuda:0"))
    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    meta = ckpt.get("config", {})
    assert meta.get("dataset") == DATASET, (meta.get("dataset"), DATASET)
    label2id = ckpt["label2id"]
    anomaly_id, normal_id = label2id["anomaly"], label2id["normal"]
    max_len = int(meta.get("max_token_len", 2048))
    dedup = bool(meta.get("dedup", False))
    line_loss = float(meta.get("line_loss", 0.0))
    line_mode = dedup or line_loss > 0
    tok = AutoTokenizer.from_pretrained(str(ROOT / meta.get("model_path", "models/ModernBERT-large")))
    cls = LineSupervisedClassifier if line_loss > 0 else ModernBertClassifier
    kw = {"line_loss_weight": line_loss} if line_loss > 0 else {}
    model = cls(**kw, model_path=str(ROOT / meta.get("model_path", "models/ModernBERT-large")), num_labels=len(label2id),
                pooling=meta.get("pooling", "attention")).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    collator = LineCollator(tok, label2id, with_lines=line_loss > 0) if line_mode else LogCollator(tok, label2id)

    lab, con, cut_train, cut_val = period_lines()
    masked_counts = masked_label_counts(lab, con, cut_train)
    cats = category_table(lab, con, cut_train, masked_counts)
    rng = np.random.default_rng(SEED)
    normal_val = [i for i in range(cut_train, cut_val) if (lab[i * W:(i + 1) * W] == "-").all()]
    base_ids = rng.choice(normal_val, size=min(N_PER_CAT, len(normal_val)), replace=False)
    base = [list(con[i * W:(i + 1) * W]) for i in base_ids]
    base_masked = set(mask_log(m) for w in base for m in w)
    nulls = null_lines(lab, con, cut_train, cut_val, base_masked, masked_counts)

    clean_ds = ProbeDataset(base, tok, max_len, dedup, line_mode)
    z, zl = score(model, clean_ds, collator, anomaly_id, normal_id, device)
    clean = record(z, zl)
    result = {"dataset": DATASET, "ckpt": CKPT, "max_len": max_len, "dedup": dedup, "line_loss": line_loss,
              "dose": DOSE, "n_windows": len(base), "seed": SEED, "base_ids": [int(i) for i in base_ids],
              "clean_probs": clean["probs"], "clean_margin": clean["margin"],
              "clean_linemax": clean["linemax"], "clean_line_margin": clean["line_margin"],
              "clean_distinct_lines": [len(set(mask_log(m) for m in w)) for w in base],
              "categories": [], "nulls": []}
    positions_by_k = {}
    for ci, row in enumerate(cats):
        k = dose_of(row)
        positions = insert_positions(np.random.default_rng([SEED, ci]), len(base), k)
        positions_by_k.setdefault(k, positions)
        result["categories"].append(probe_one(model, row, k, positions, base, tok, max_len, dedup, line_mode,
                                               collator, anomaly_id, normal_id, device, clean["probs"]))
    for row in nulls:
        for k in sorted(positions_by_k):
            result["nulls"].append(probe_one(model, row, k, positions_by_k[k], base, tok, max_len, dedup, line_mode,
                                             collator, anomaly_id, normal_id, device, clean["probs"]))
    out = ROOT / "runs" / f"probe_{TAG}_{DATASET}_dose{DOSE}.json"
    out.write_text(json.dumps(result))
    print("wrote", out)


def probe_one(model, row, k, positions, base, tok, max_len, dedup, line_mode, collator, anomaly_id, normal_id, device, clean_p):
    windows = []
    for w, pos in zip(base, positions):
        w2 = list(w)
        for j in pos:
            w2[j] = row["line"]
        windows.append(w2)
    ds = ProbeDataset(windows, tok, max_len, dedup, line_mode)
    z, zl = score(model, ds, collator, anomaly_id, normal_id, device)
    rec = record(z, zl)
    vis = visible_copies(ds, windows, row["line"], tok, max_len)
    distinct = [len(set(mask_log(m) for m in w)) for w in windows]
    print(f"{row['category']:14s} dose={k:3d} visible_median={int(np.median(vis)):3d} "
          f"median p={np.median(rec['probs']):.4f} (clean median {np.median(clean_p):.4f})", flush=True)
    return {**row, "dose": k, "positions": positions, "visible_copies": vis, "distinct_lines": distinct, **rec}


if __name__ == "__main__":
    main()
