import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_curve
from transformers import AutoTokenizer, logging as hf_logging

ROOT = Path(__file__).resolve().parent

from data_loader import JOIN_SEP, LOG_SEP, mask_log
from model import ModernBertClassifier

hf_logging.set_verbosity_error()

# facts: vị trí các dòng bất thường so với ngân sách token; score: chấm lại test với trọng số cố định
DATASET = "BGL"
STAGE = "facts"
CKPTS = "1"
# mỗi arm là <cách sửa cửa sổ>@<ngân sách token>, native là độ dài lúc train
ARMS = ("none@native,none@2048,none@1024,none@512,aa@native,aa@512,move_front@512,move_back@512,"
        "remove@native,remove_ctrl@native,donor_normal@native,swap_anom@native,delete@native,"
        "shuffle0@native,shuffle1@native,shuffle2@native,shuffle3@native,shuffle4@native,"
        "chunk_max@native,chunk_mean@native,chunkline_max@native,chunkline_mean@native,single@native")
LIMIT = 0
OUT_TAG = "coverage"
DEVICE = "cuda"
MAX_BATCH = 8
MAX_BATCH_TOKENS = 32768
BUDGETS = (512, 1024, 2048, 4096)
CHUNK = 512
N_CHUNKS = 8
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
WINDOW = 100
NORMAL = "-"
MODEL_PATH = "models/ModernBERT-large"
STRUCTURED = {
    "BGL": "data/BGL/BGL.log_structured.csv",
    "Thunderbird": "data/Thunderbird/Thunderbird.log_structured.csv",
    "Liberty": "data/Liberty/liberty2_structured.csv",
}
VIS_CODE = {"visible": 0, "hidden": 1, "partial": 2, "no_tokens": 3}
ANOM_KINDS = ("remove", "remove_ctrl", "swap_anom", "delete", "move_front", "move_back")

DATASET = os.environ.get("MODERA_DATASET", DATASET)
STAGE = os.environ.get("MODERA_STAGE", STAGE)
CKPTS = [int(c) for c in os.environ.get("MODERA_CKPTS", CKPTS).split(",") if c.strip()]
ARMS = [a for a in os.environ.get("MODERA_ARMS", ARMS).split(",") if a.strip()]
LIMIT = int(os.environ.get("MODERA_LIMIT", LIMIT))
OUT_TAG = os.environ.get("MODERA_OUT_TAG", OUT_TAG)
DEVICE = os.environ.get("MODERA_DEVICE", DEVICE)
MAX_BATCH = int(os.environ.get("MODERA_MAX_BATCH", MAX_BATCH))
MAX_BATCH_TOKENS = int(os.environ.get("MODERA_MAX_BATCH_TOKENS", MAX_BATCH_TOKENS))
GPU_FRACTION = float(os.environ.get("MODERA_GPU_FRACTION", 0.0))
OUT_DIR = ROOT / "runs" / f"intervene_{OUT_TAG}_{DATASET}"
SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def load_split_lines(split):
    df = pd.read_csv(ROOT / "data" / DATASET / f"{split}.csv").dropna(subset=["Content"]).reset_index(drop=True)
    lines = [str(c).split(LOG_SEP) for c in df["Content"].values]
    return lines, df["Label"].astype(str).values != "normal"


def load_line_labels(test_lines, window_anom):
    s = pd.read_csv(ROOT / STRUCTURED[DATASET], usecols=["Label", "Content"])
    s = s.dropna(subset=["Content"]).reset_index(drop=True)
    n_win = (len(s) - WINDOW) // WINDOW + 1
    cut_val = int(n_win * (TRAIN_RATIO + VAL_RATIO))
    assert n_win - cut_val == len(test_lines), "test window count mismatch"
    content = s["Content"].astype(str).values
    lab = s["Label"].astype(str).values
    out = []
    for i, lines in enumerate(test_lines):
        lo = (cut_val + i) * WINDOW
        assert list(content[lo:lo + WINDOW]) == lines, f"window {i} misaligned"
        flags = lab[lo:lo + WINDOW] != NORMAL
        assert bool(flags.any()) == bool(window_anom[i]), f"window {i} label mismatch"
        out.append(flags)
    return out


def encode(tok, list_of_lines, offsets=False):
    texts = [JOIN_SEP.join(mask_log(m) for m in lines) for lines in list_of_lines]
    return tok(texts, add_special_tokens=False, return_offsets_mapping=offsets)


def line_extents(text_lines, offs):
    lens = np.array([len(mask_log(m)) for m in text_lines])
    starts = np.concatenate(([0], np.cumsum(lens[:-1] + len(JOIN_SEP))))
    ends = starts + lens
    offs = np.asarray(offs, dtype=np.int64).reshape(-1, 2)
    first = np.full(len(lens), np.iinfo(np.int64).max)
    last = np.full(len(lens), -1)
    if len(offs) and len(lens):
        pos = np.maximum(offs[:, 1] - 1, offs[:, 0])
        k = np.searchsorted(starts, pos, side="right") - 1
        kk = np.clip(k, 0, len(lens) - 1)
        ok = (k >= 0) & (offs[:, 0] < ends[kk]) & (offs[:, 1] > starts[kk])
        idx = np.nonzero(ok)[0]
        np.minimum.at(first, kk[idx], idx)
        np.maximum.at(last, kk[idx], idx)
    return first, last


def visibility(first, last, line_anom, content_budget):
    a = np.asarray(line_anom, dtype=bool) & (last >= 0)
    if not a.any():
        return "no_tokens"
    if (last[a] < content_budget).any():
        return "visible"
    if (first[a] >= content_budget).all():
        return "hidden"
    return "partial"


def window_facts(tok, test_lines, line_anom, window_anom):
    enc = encode(tok, test_lines, offsets=True)
    rows = []
    for i, lines in enumerate(test_lines):
        row = {"idx": i, "anomalous": bool(window_anom[i]), "content_tokens": len(enc["input_ids"][i]),
               "n_anom_lines": int(line_anom[i].sum())}
        if window_anom[i]:
            first, last = line_extents(lines, enc["offset_mapping"][i])
            a = line_anom[i] & (last >= 0)
            row["first_anom_tok"] = int(first[a].min()) if a.any() else -1
            row["normal_tokens"] = int(sum(last[k] - first[k] + 1 for k in np.nonzero(~line_anom[i] & (last >= 0))[0]))
            for b in BUDGETS:
                row[f"vis{b}"] = visibility(first, last, line_anom[i], b - 2)
        rows.append(row)
    return pd.DataFrame(rows)


def run_facts(tok):
    test_lines, window_anom = load_split_lines("test")
    line_anom = load_line_labels(test_lines, window_anom)
    facts = window_facts(tok, test_lines, line_anom, window_anom)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    facts.to_csv(OUT_DIR / "window_facts.csv", index=False)
    anom = facts[facts["anomalous"]]
    episodes = int((np.diff(np.concatenate(([0], facts["anomalous"].astype(int).values, [0]))) == 1).sum())
    summary = {"script_sha256": SCRIPT_SHA256, "test_windows": len(facts), "anomalous": len(anom),
               "anomalous_episodes": episodes,
               "content_tokens_median": float(facts["content_tokens"].median()),
               "anomalous_content_tokens_median": float(anom["content_tokens"].median()),
               "visibility": {str(b): anom[f"vis{b}"].value_counts().to_dict() for b in BUDGETS}}
    (OUT_DIR / "window_facts_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def with_specials(tok, ids, budget):
    return [tok.cls_token_id] + list(ids[:budget - 2]) + [tok.sep_token_id]


def token_chunks(tok, ids):
    body = CHUNK - 2
    ids = list(ids[:N_CHUNKS * body])
    pieces = [ids[k:k + body] for k in range(0, len(ids), body)] or [[]]
    return [[tok.cls_token_id] + p + [tok.sep_token_id] for p in pieces]


def line_chunks(tok, ids, first, last):
    body = CHUNK - 2
    spans, start, end = [], None, None
    for k in np.nonzero(last >= 0)[0]:
        s, e = int(first[k]), int(last[k]) + 1
        if start is None:
            start, end = s, e
        elif e - start <= body:
            end = e
        else:
            spans.append((start, end))
            start, end = s, e
        while end - start > body:
            spans.append((start, start + body))
            start += body
    if start is not None:
        spans.append((start, end))
    spans = spans[:N_CHUNKS] or [(0, 0)]
    return [[tok.cls_token_id] + list(ids[a:b]) + [tok.sep_token_id] for a, b in spans]


@torch.no_grad()
def score(model, seqs, pad_id, anomaly_id, device, descending=False):
    keys = [tuple(s) for s in seqs]
    uniq = {}
    for k in keys:
        uniq.setdefault(k, len(uniq))
    useqs = list(uniq)
    lens = np.array([len(s) for s in useqs])
    order = np.lexsort((np.arange(len(useqs)), lens))
    if descending:
        order = order[::-1]
    probs = np.empty(len(useqs), dtype=np.float32)
    i = 0
    while i < len(order):
        width = lens[order[i]]
        batch = [order[i]]
        i += 1
        while i < len(order) and len(batch) < MAX_BATCH and lens[order[i]] == width \
                and (len(batch) + 1) * width <= MAX_BATCH_TOKENS:
            batch.append(order[i])
            i += 1
        ids = torch.tensor([useqs[j] for j in batch], dtype=torch.long, device=device)
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
        probs[batch] = F.softmax(out.logits.float(), dim=-1)[:, anomaly_id].cpu().numpy()
    return probs[[uniq[k] for k in keys]]


def score_grouped(model, groups, pad_id, anomaly_id, device):
    sizes = np.array([len(g) for g in groups])
    p = score(model, [c for g in groups for c in g], pad_id, anomaly_id, device)
    starts = np.concatenate(([0], np.cumsum(sizes[:-1])))
    return np.maximum.reduceat(p, starts), np.add.reduceat(p, starts) / sizes


def tune(probs, is_anom):
    prec, rec, thr = precision_recall_curve(is_anom, probs)
    f1 = (2 * prec * rec / (prec + rec + 1e-12))[:-1]
    if len(f1) == 0:
        return 0.5, 0.0
    k = int(np.nanargmax(f1))
    return float(thr[k]), float(f1[k])


def load_model(n, device):
    ckpt = torch.load(ROOT / "runs" / f"checkpoint{n}" / "best.pt", map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    assert cfg.get("dataset") in (None, DATASET), f"checkpoint{n} is {cfg.get('dataset')}"
    label2id = ckpt["label2id"]
    model = ModernBertClassifier(
        str(ROOT / cfg.get("model_path", MODEL_PATH)), num_labels=len(label2id),
        pooling=cfg.get("pooling", "mean"), use_mlp_head=bool(cfg.get("use_mlp_head", False)),
        head_hidden=int(cfg.get("head_hidden", 512)), head_dropout=float(cfg.get("head_dropout", 0.2)),
        use_proj_head=bool(cfg.get("use_proj_head", False)), proj_hidden=int(cfg.get("proj_hidden", 256)),
        proj_out=int(cfg.get("proj_out", 128)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    normal_id = label2id.get("normal", 0)
    return model, label2id.get("anomaly", 1 - normal_id), int(cfg.get("max_token_len", 2048)), cfg


def nearest(i, pool):
    before = pool[pool < i]
    return int(before[-1]) if len(before) else int(pool[pool > i][0])


def build_donors(window_anom, test_lines, line_anom):
    normal_idx = np.nonzero(~window_anom)[0]
    anom_idx = np.nonzero(window_anom)[0]
    donor_of = {i: nearest(i, normal_idx[normal_idx != i]) for i in range(len(test_lines))}
    r1_pool = np.array(sorted({donor_of[int(i)] for i in anom_idx}))
    pc1_donor = {int(j): nearest(int(j), r1_pool[r1_pool != j]) for j in normal_idx}
    anom_donor = {}
    for i in anom_idx:
        j = nearest(int(i), anom_idx[anom_idx != i])
        anom_donor[int(i)] = [test_lines[j][k] for k in np.nonzero(line_anom[j])[0]]
    counts_low = np.array([int(line_anom[i].sum()) for i in anom_idx if line_anom[i].sum() <= WINDOW // 2])
    return {"donor_of": donor_of, "pc1_donor": pc1_donor, "anom_donor": anom_donor, "counts_low": counts_low}


def applies(kind, is_anom):
    if kind.startswith("shuffle"):
        return True
    if kind == "donor_normal":
        return not is_anom
    return is_anom


def perturb(kind, i, ctx):
    lines, flags = ctx["test_lines"][i], ctx["line_anom"][i]
    anom, norm = np.nonzero(flags)[0], np.nonzero(~flags)[0]
    if kind.startswith("shuffle"):
        perm = np.random.default_rng(5 * i + int(kind[len("shuffle"):])).permutation(len(lines))
        return [lines[p] for p in perm], flags[perm]
    if kind == "delete":
        return [lines[k] for k in norm], flags[norm]
    if kind in ("move_front", "move_back"):
        order = np.concatenate([anom, norm]) if kind == "move_front" else np.concatenate([norm, anom])
        return [lines[k] for k in order], flags[order]
    new, new_flags = list(lines), flags.copy()
    rng = np.random.default_rng(i)
    if kind == "remove":
        slots, source = anom, ctx["test_lines"][ctx["donor_of"][i]]
        new_flags[:] = False
    elif kind == "remove_ctrl":
        slots = rng.choice(norm, size=min(len(anom), len(norm)), replace=False)
        source = ctx["test_lines"][ctx["donor_of"][i]]
    elif kind == "donor_normal":
        k = int(min(rng.choice(ctx["counts_low"]), len(lines)))
        slots, source = rng.choice(len(lines), size=k, replace=False), ctx["test_lines"][ctx["pc1_donor"][i]]
    else:
        src = ctx["anom_donor"][i]
        for j, k in enumerate(anom):
            new[k] = src[j % len(src)]
        return new, new_flags
    for k in slots:
        new[k] = source[k]
    return new, new_flags


def parse_arm(arm, native):
    kind, budget = arm.split("@")
    return kind, native if budget == "native" else min(int(budget), native)


def subset_indices(anom_flags, hidden=None):
    if LIMIT <= 0:
        return np.arange(len(anom_flags))
    anom = np.nonzero(anom_flags)[0]
    if hidden is None:
        a = anom[:LIMIT // 2]
    else:
        h = anom[hidden[anom]][:LIMIT // 4]
        a = np.concatenate([h, anom[~hidden[anom]][:LIMIT // 2 - len(h)]])
    n = np.nonzero(~anom_flags)[0][:LIMIT - len(a)]
    return np.sort(np.concatenate([a, n]))


def perturbed_arm(model, tok, kind, budget, ctx, clean_p, aid, device):
    idx = ctx["idx"]
    changed = [int(i) for i in idx if applies(kind, ctx["window_anom"][i])]
    pairs = [perturb(kind, i, ctx) for i in changed]
    enc = encode(tok, [p[0] for p in pairs], offsets=True)
    p_changed = score(model, [with_specials(tok, x, budget) for x in enc["input_ids"]],
                      tok.pad_token_id, aid, device)
    pos = {int(i): r for r, i in enumerate(idx)}
    p = clean_p.copy()
    lengths = np.full(len(idx), -1)
    vis = np.full(len(idx), -1)
    diff = np.zeros(len(idx), dtype=bool)
    for r, i in enumerate(changed):
        p[pos[i]] = p_changed[r]
        lengths[pos[i]] = len(enc["input_ids"][r])
        diff[pos[i]] = pairs[r][0] != ctx["test_lines"][i]
        if pairs[r][1].any():
            first, last = line_extents(pairs[r][0], enc["offset_mapping"][r])
            vis[pos[i]] = VIS_CODE[visibility(first, last, pairs[r][1], budget - 2)]
    return p, lengths, vis, diff


def single_line_arm(model, tok, budget, ctx, aid, device, arrays):
    owners, texts = [], []
    normal_counts = {}
    for r, i in enumerate(ctx["idx"]):
        for k, line in enumerate(ctx["test_lines"][i]):
            if ctx["line_anom"][i][k]:
                owners.append(r)
                texts.append(mask_log(line))
            else:
                m = mask_log(line)
                normal_counts[m] = normal_counts.get(m, 0) + 1
    anom_counts = {}
    for t in texts:
        anom_counts[t] = anom_counts.get(t, 0) + 1
    uniq, normal_uniq = sorted(anom_counts), sorted(normal_counts)
    enc = tok(uniq + normal_uniq, add_special_tokens=False)["input_ids"]
    p = score(model, [with_specials(tok, x, budget) for x in enc], tok.pad_token_id, aid, device)
    lookup = dict(zip(uniq, p[:len(uniq)]))
    out = np.full(len(ctx["idx"]), -np.inf, dtype=np.float32)
    np.maximum.at(out, np.array(owners, dtype=int), np.array([lookup[t] for t in texts], dtype=np.float32))
    out[np.isinf(out)] = np.nan
    arrays["single|anom_line_p"] = p[:len(uniq)]
    arrays["single|normal_line_p"] = p[len(uniq):]
    arrays["single|anom_line_n"] = np.array([anom_counts[t] for t in uniq])
    arrays["single|normal_line_n"] = np.array([normal_counts[t] for t in normal_uniq])
    arrays["single|strings_in_both"] = np.array([len(set(uniq) & set(normal_uniq))])
    return out


def chunk_groups(tok, ids_list, extents, kind):
    if kind.startswith("chunkline"):
        return [line_chunks(tok, ids, *ext) for ids, ext in zip(ids_list, extents)]
    return [token_chunks(tok, ids) for ids in ids_list]


def val_taus(model, tok, ctx, budgets, aid, device, arrays, meta):
    v = ctx["vidx"]
    y = ctx["val_anom"][v]
    for b in budgets:
        pv = score(model, [with_specials(tok, ctx["val_ids"][i], b) for i in v], tok.pad_token_id, aid, device)
        meta["tau"][f"none@{b}"] = tune(pv, y)
        arrays[f"val|none@{b}"] = pv
    for fam in ("chunk", "chunkline"):
        if any(a.startswith(fam + "_") for a in ARMS):
            groups = chunk_groups(tok, [ctx["val_ids"][i] for i in v], [ctx["val_ext"][i] for i in v], fam)
            vmax, vmean = score_grouped(model, groups, tok.pad_token_id, aid, device)
            meta["tau"][f"{fam}_max"], meta["tau"][f"{fam}_mean"] = tune(vmax, y), tune(vmean, y)
            arrays[f"val|{fam}_max"], arrays[f"val|{fam}_mean"] = vmax, vmean


def score_checkpoint(n, tok, ctx, device):
    model, aid, native, cfg = load_model(n, device)
    arrays = {"idx": ctx["idx"], "vidx": ctx["vidx"]}
    meta = {"checkpoint": n, "seed": cfg.get("seed"), "native": native, "tau": {}, "arms": ARMS,
            "script_sha256": SCRIPT_SHA256, "max_batch": MAX_BATCH}
    parsed = [(a, *parse_arm(a, native)) for a in ARMS]
    budgets = sorted({b for _, k, b in parsed if k in ("none", "aa") or k in ANOM_KINDS
                      or k == "donor_normal" or k.startswith("shuffle")})
    val_taus(model, tok, ctx, budgets, aid, device, arrays, meta)
    test_seqs = {b: [with_specials(tok, ctx["test_ids"][i], b) for i in ctx["idx"]] for b in budgets}
    clean = {b: score(model, test_seqs[b], tok.pad_token_id, aid, device) for b in budgets}
    for arm, kind, b in parsed:
        if kind == "none":
            arrays[arm] = clean[b]
        elif kind == "aa":
            arrays[arm] = score(model, test_seqs[b], tok.pad_token_id, aid, device, descending=True)
        elif kind in ANOM_KINDS or kind == "donor_normal" or kind.startswith("shuffle"):
            arrays[arm], arrays[f"{arm}|len"], arrays[f"{arm}|vis"], arrays[f"{arm}|changed"] = perturbed_arm(
                model, tok, kind, b, ctx, clean[b], aid, device)
        elif kind == "single":
            arrays[arm] = single_line_arm(model, tok, b, ctx, aid, device, arrays)
    arrays["donor_of"] = np.array([ctx["donor_of"][int(i)] for i in ctx["idx"]])
    for fam in ("chunk", "chunkline"):
        if any(k.startswith(fam + "_") for _, k, _ in parsed):
            groups = chunk_groups(tok, [ctx["test_ids"][i] for i in ctx["idx"]],
                                  [ctx["test_ext"][i] for i in ctx["idx"]], fam)
            arrays[f"{fam}|covered"] = np.array([sum(len(c) - 2 for c in g) for g in groups])
            arrays[f"{fam}_max@native"], arrays[f"{fam}_mean@native"] = score_grouped(
                model, groups, tok.pad_token_id, aid, device)
    del model
    torch.cuda.empty_cache()
    return arrays, meta


def extents_for(tok, lines_list):
    enc = encode(tok, lines_list, offsets=True)
    return enc["input_ids"], [line_extents(l, o) for l, o in zip(lines_list, enc["offset_mapping"])]


def run_score(tok):
    device = torch.device(DEVICE)
    if device.type == "cuda" and GPU_FRACTION > 0:
        torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, 0)
    test_lines, window_anom = load_split_lines("test")
    val_lines, val_anom = load_split_lines("val")
    line_anom = load_line_labels(test_lines, window_anom)
    test_ids, test_ext = extents_for(tok, test_lines)
    val_ids, val_ext = extents_for(tok, val_lines)
    hidden = np.array([bool(a) and visibility(f, l, la, 510) == "hidden"
                       for a, (f, l), la in zip(window_anom, test_ext, line_anom)])
    ctx = {"test_lines": test_lines, "window_anom": window_anom, "val_anom": val_anom, "line_anom": line_anom,
           **build_donors(window_anom, test_lines, line_anom),
           "test_ids": test_ids, "test_ext": test_ext, "val_ids": val_ids, "val_ext": val_ext,
           "idx": subset_indices(window_anom, hidden), "vidx": subset_indices(val_anom)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for n in CKPTS:
        arrays, meta = score_checkpoint(n, tok, ctx, device)
        np.savez_compressed(OUT_DIR / f"ckpt{n}.npz", **arrays)
        (OUT_DIR / f"ckpt{n}.json").write_text(json.dumps(meta, indent=1))
        print(f"checkpoint{n} done: tau {meta['tau']}", flush=True)


def main():
    tok = AutoTokenizer.from_pretrained(str(ROOT / MODEL_PATH))
    if STAGE == "facts":
        run_facts(tok)
    elif STAGE == "score":
        run_score(tok)
    else:
        raise ValueError(STAGE)


if __name__ == "__main__":
    main()
