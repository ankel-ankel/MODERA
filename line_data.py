from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from data_loader import JOIN_SEP, LOG_SEP, mask_log

# file structured gốc, có nhãn của từng dòng
STRUCTURED = {
    "BGL": "data/BGL/BGL.log_structured.csv",
    "Liberty": "data/Liberty/liberty2_structured.csv",
    "Thunderbird": "data/Thunderbird/Thunderbird.log_structured.csv",
}
WINDOW = 100
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
NORMAL = "-"


# cắt cửa sổ 100 dòng, chia train/val/test theo thời gian
def split_line_flags(root, dataset, split):
    s = pd.read_csv(Path(root) / STRUCTURED.get(dataset, f"data/{dataset}/{dataset}_structured.csv"), usecols=["Label", "Content"])
    s = s.dropna(subset=["Content"]).reset_index(drop=True)
    n = (len(s) - WINDOW) // WINDOW + 1
    cut_train = int(n * TRAIN_RATIO)
    cut_val = int(n * (TRAIN_RATIO + VAL_RATIO))
    lo, hi = {"train": (0, cut_train), "val": (cut_train, cut_val), "test": (cut_val, n)}[split]
    flags = (np.asarray(s["Label"].astype(str).tolist(), dtype=object) != NORMAL)[lo * WINDOW:hi * WINDOW].reshape(-1, WINDOW)
    content = np.asarray(s["Content"].astype(str).tolist(), dtype=object)[lo * WINDOW:hi * WINDOW].reshape(-1, WINDOW)
    return flags, content


# mask từng dòng; dedup thì mỗi dòng lặp chỉ giữ bản xuất hiện đầu tiên
def window_lines(raw_lines, flags, dedup):
    masked = [mask_log(m) for m in raw_lines]
    if not dedup:
        return masked, [bool(f) for f in flags]
    order, anom = [], {}
    for m, f in zip(masked, flags):
        if m not in anom:
            order.append(m)
            anom[m] = False
        anom[m] = anom[m] or bool(f)
    return order, [anom[m] for m in order]


# token nào thuộc dòng nào trong cửa sổ
def token_line_index(lines, offsets):
    lens = np.array([len(x) for x in lines])
    starts = np.concatenate(([0], np.cumsum(lens[:-1] + len(JOIN_SEP))))
    ends = starts + lens
    offs = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
    a, b = offs[:, 0], offs[:, 1]
    out = np.full(len(offs), -1, dtype=np.int64)
    for pos in (a, b - 1):
        j = np.clip(np.searchsorted(starts, pos, side="right") - 1, 0, len(lines) - 1)
        hit = (b > a) & (out < 0) & (pos >= starts[j]) & (pos < ends[j])
        out[hit] = j[hit]
    return out


# cửa sổ kèm nhãn của từng dòng
class LineDataset(Dataset):
    def __init__(self, root, dataset, split, tokenizer, max_token_len, dedup=True):
        csv = pd.read_csv(Path(root) / "data" / dataset / f"{split}.csv").dropna(subset=["Content"]).reset_index(drop=True)
        flags, content = split_line_flags(root, dataset, split)
        assert len(csv) == len(flags), f"{dataset}/{split}: {len(csv)} windows vs {len(flags)} in the structured log"
        self.labels = csv["Label"].astype(str).values
        self.input_ids, self.token_line, self.line_anom = [], [], []
        texts, all_lines = [], []
        for i in range(len(csv)):
            raw = str(csv["Content"].iloc[i]).split(LOG_SEP)
            assert raw == list(content[i]), f"{dataset}/{split} window {i} misaligned"
            assert bool(flags[i].any()) == (self.labels[i] != "normal"), f"{dataset}/{split} window {i} label mismatch"
            lines, anom = window_lines(raw, flags[i], dedup)
            all_lines.append(lines)
            texts.append(JOIN_SEP.join(lines))
            self.line_anom.append(np.array(anom, dtype=bool))
        enc = tokenizer(texts, max_length=max_token_len, truncation=True, padding=False,
                        return_offsets_mapping=True)
        for i, lines in enumerate(all_lines):
            idx = token_line_index(lines, enc["offset_mapping"][i])
            self.input_ids.append(enc["input_ids"][i])
            self.token_line.append(idx)
        n_tok = np.array([len(x) for x in self.input_ids])
        print(f"[{dataset}/{split}] n={len(csv)} anom={int((self.labels != 'normal').sum())} dedup={dedup} "
              f"tokens median={int(np.median(n_tok))} p90={int(np.percentile(n_tok, 90))} max={int(n_tok.max())}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {"input_ids": self.input_ids[idx], "token_line": self.token_line[idx],
                "line_anom": self.line_anom[idx], "label": self.labels[idx]}


# gom batch, gắn chỉ số dòng và nhãn dòng cho token
@dataclass
class LineCollator:
    tokenizer: object
    label2id: dict
    with_lines: bool = True

    def __call__(self, batch):
        unknown = {b["label"] for b in batch} - set(self.label2id)
        if unknown:
            raise KeyError(f"labels not in label2id: {sorted(unknown)}")
        anom_id, norm_id = self.label2id["anomaly"], self.label2id["normal"]
        T = max(len(b["input_ids"]) for b in batch)
        L = max(1, max(len(b["line_anom"]) for b in batch))
        pad = self.tokenizer.pad_token_id
        ids = torch.full((len(batch), T), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), T), dtype=torch.long)
        tl = torch.full((len(batch), T), -1, dtype=torch.long)
        ll = torch.full((len(batch), L), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            mask[i, :n] = 1
            tl[i, :n] = torch.from_numpy(b["token_line"])
            seen = np.unique(b["token_line"][b["token_line"] >= 0])
            lab = np.where(b["line_anom"], anom_id, norm_id)
            ll[i, seen] = torch.from_numpy(lab[seen])
        out = {"input_ids": ids, "attention_mask": mask,
               "labels": torch.tensor([self.label2id[b["label"]] for b in batch], dtype=torch.long)}
        if self.with_lines:
            out["token_line"] = tl
            out["line_labels"] = ll
        return out
