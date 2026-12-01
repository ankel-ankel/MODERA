import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

from data_loader import mask_log

ROOT = Path(__file__).resolve().parent

# đổi dataset ở đây
DATASET = "BGL"
STRUCT = {"BGL": "data/BGL/BGL.log_structured.csv", "Liberty": "data/Liberty/liberty2_structured.csv",
          "Thunderbird": "data/Thunderbird/Thunderbird.log_structured.csv"}
W = 100
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
LR_C = 10.0
LR_MAX_ITER = 5000
CHAR_NGRAMS = (3, 5)
WORD_TOKEN = r"[A-Za-z][A-Za-z_]+"
BAND = 0.01

DATASET = os.environ.get("MODERA_DATASET", DATASET)
DATA_ROOT = Path(os.environ.get("MODERA_DATA_ROOT", ROOT))
OUT = ROOT / "runs" / "lexical"


def clean(t):
    return re.sub(r"<\*>", " ", t)


# đọc nhãn từng dòng, mã hoá mỗi dòng (đã mask) thành một id, cắt cửa sổ 100 dòng
def load():
    s = pd.read_csv(DATA_ROOT / STRUCT[DATASET], usecols=["Label", "Content"]).dropna(subset=["Content"]).reset_index(drop=True)
    n = (len(s) - W) // W + 1
    ct, cv = int(n * TRAIN_RATIO), int(n * (TRAIN_RATIO + VAL_RATIO))
    s = s.iloc[:n * W]
    lab = np.asarray(s.Label.astype(str).tolist(), dtype=object)
    uniq, inv = np.unique(s.Content.astype(str).to_numpy(dtype=object), return_inverse=True)
    codes, text = pd.factorize(np.array([mask_log(x) for x in uniq], dtype=object))
    return lab, codes[inv].reshape(n, W), np.asarray(text, dtype=object), ct, cv, n


# loại cửa sổ theo các nhãn alert có trong train: unseen_cat, cooccur_only, seen_alone
def window_kinds(lab, ct, lo, hi):
    alone, seen = Counter(), Counter()
    for i in range(ct):
        cs = set(x for x in lab[i * W:(i + 1) * W] if x != "-")
        for c in cs:
            seen[c] += 1
            alone[c] += len(cs) == 1
    kinds = []
    for i in range(lo, hi):
        cs = set(x for x in lab[i * W:(i + 1) * W] if x != "-")
        if not cs:
            kinds.append("normal")
        elif any(seen[c] == 0 for c in cs):
            kinds.append("unseen_cat")
        elif all(alone[c] == 0 for c in cs):
            kinds.append("cooccur_only")
        else:
            kinds.append("seen_alone")
    return np.array(kinds)


# hồi quy logistic trên TF-IDF của từng dòng, trọng số theo số lần dòng xuất hiện
def lexical_lr(vec, text, cnt, cnt_a):
    seen = np.where(cnt > 0)[0]
    xs = vec.fit_transform([clean(text[i]) for i in seen])
    pos, neg = cnt_a[seen], cnt[seen] - cnt_a[seen]
    x = vstack([xs[pos > 0], xs[neg > 0]])
    y = np.concatenate([np.ones(int((pos > 0).sum())), np.zeros(int((neg > 0).sum()))])
    sw = np.log1p(np.concatenate([pos[pos > 0], neg[neg > 0]]).astype(float))
    clf = LogisticRegression(C=LR_C, max_iter=LR_MAX_ITER, class_weight="balanced").fit(x, y, sample_weight=sw)
    return clf.predict_proba(vec.transform([clean(t) for t in text]))[:, 1]


# điểm của từng dòng theo bốn cách: tra bảng dòng, TF-IDF từ, TF-IDF ký tự, tỉ lệ cửa sổ
def line_scores(anom, tid, text, ct):
    n_t = len(text)
    tr_t, tr_a = tid[:ct].ravel(), anom[:ct * W]
    cnt = np.bincount(tr_t, minlength=n_t)
    cnt_a = np.bincount(tr_t[tr_a], minlength=n_t)
    wy = anom[:ct * W].reshape(ct, W).any(1)
    a, nn = np.zeros(n_t), np.zeros(n_t)
    for i in range(ct):
        u = np.unique(tid[i])
        if wy[i]:
            a[u] += 1
        else:
            nn[u] += 1
    return {"L1_line_lookup": np.where(cnt > 0, cnt_a / np.maximum(cnt, 1), 0.0),
            "L2_tfidf_word_lr": lexical_lr(TfidfVectorizer(token_pattern=WORD_TOKEN, sublinear_tf=True), text, cnt, cnt_a),
            "L3_tfidf_char_lr": lexical_lr(TfidfVectorizer(analyzer="char_wb", ngram_range=CHAR_NGRAMS, sublinear_tf=True), text, cnt, cnt_a),
            "W1_window_rate": a / (a + nn + 1)}


def csv_labels(split):
    c = pd.read_csv(DATA_ROOT / "data" / DATASET / f"{split}.csv", usecols=["Label", "Content"]).dropna(subset=["Content"])
    return (c["Label"].astype(str) != "normal").to_numpy()


# ngưỡng chọn trên val: điểm cắt cho F1 val cao nhất
def tune(p, y):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[int(np.nanargmax(f1[:-1]))])


def f1_at(pred, y):
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1), tp, fp, fn


# F1 tại tau, F1 tốt nhất trên mọi ngưỡng, regret, AP, recall theo loại cửa sổ, F1 ngoài loại chưa gặp
def report(p, tau, y, kinds):
    pred = p >= tau
    f1, tp, fp, fn = f1_at(pred, y)
    prec, rec, _ = precision_recall_curve(y, p)
    best = float(np.nanmax(2 * prec * rec / (prec + rec + 1e-12)))
    keep = kinds != "unseen_cat"
    out = {"tau": round(tau, 6), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn,
           "best_f1": round(best, 4), "regret": round(max(best - f1, 0.0), 4),
           "ap": round(float(average_precision_score(y, p)), 4),
           "misses_in_band_below_tau": int((y & (p >= tau - BAND) & (p < tau)).sum()),
           "f1_outside_unseen": round(f1_at(pred[keep], y[keep])[0], 4)}
    for k in ("unseen_cat", "cooccur_only", "seen_alone"):
        m = kinds == k
        out[f"recall_{k}"] = f"{int((pred & m).sum())}/{int(m.sum())}"
    return out


def main():
    lab, tid, text, ct, cv, n = load()
    anom = lab != "-"
    vy = anom[ct * W:cv * W].reshape(-1, W).any(1)
    ty = anom[cv * W:n * W].reshape(-1, W).any(1)
    for split, y in (("val", vy), ("test", ty)):
        c = csv_labels(split)
        assert len(c) == len(y) and (c == y).all(), f"{split} windows differ from data/{DATASET}/{split}.csv"
    kinds = window_kinds(lab, ct, cv, n)
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"dataset": DATASET, "windows": {"train": ct, "val": cv - ct, "test": n - cv}}
    for name, sc in line_scores(anom, tid, text, ct).items():
        pv, pt = sc[tid[ct:cv]].max(1), sc[tid[cv:n]].max(1)
        r = report(pt, tune(pv, vy), ty, kinds)
        result[name] = r
        np.save(OUT / f"{DATASET}_{name}_test.npy", pt)
        print(f"{DATASET:12s} {name:18s} test F1 {r['f1']:.4f}  best {r['best_f1']:.4f}  regret {r['regret']:.4f}  "
              f"AP {r['ap']:.4f}  F1 outside unseen {r['f1_outside_unseen']:.4f}", flush=True)
    (OUT / f"{DATASET}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
