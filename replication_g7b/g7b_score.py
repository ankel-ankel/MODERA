import hashlib
import json
import os
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path("E:/AI/MODERA")
SCRIPT = Path(__file__).resolve()
FRAMING = ROOT / "revision/framing_g7r"
FROZEN = {"g6_threshold.py": "5396bb779ac39d6c03aaee094b70b6af22bfacb867c485ad12e8673050f24d95",
          "g6_inputs.py": "e0222708df466cb4fe236a0d400e3b2ac8fddbe4a86d31915eba286167b7be56",
          "g0a_common.py": "a0556ef2cc008b2ef6db68c0331eb7173736a0b56833e4c7287412a2f184b598"}
INFER_SHA256 = "ab26e82d9419b8e21775018ae7ce541f67f98fda481af867832625ca9b79f93c"
G7_DIR = ROOT / "runs/framing/g7"
G6_DIR = ROOT / "runs/framing"
G7B_DIR = ROOT / "runs/framing/g7b"
INDEX = {ROOT / "runs/framing/g0a_label_index.json": "6818b7bbe735fb7bd8c22ee0df1643cda930cc655bd26f183cb1f4e883262c63",
         ROOT / "runs/framing/g7_label_index_j20.json": "a9f22e0f7330c7bc4e441e80eacbbcb2617118bc9a88f61c906261cd247582cb"}
PB = ROOT / "revision/PREREG_BATCH.md"
DEV_HEAD = "## Deviations (append-only)"
PUSH_RE = re.compile(r"(?:- )?G7b pushed ([0-9a-f]{40}) \(PREREG_G7B\)\.")
DS = "Thunderbird_B4"
WINDOWS = (10000, 20000)
TEST_ANOM = 355
SETS = (("j20_E1T", "j18_E1T", "rel"), ("j20_M1TB_M", "j18_M1TB_M", "dev"), ("j20_M1TB_C", "j18_M1TB_C", "dev"),
        ("j20_PUB", "j18_PUB", "rel"))
UNIT_FILES = ("report.json", "labels.npy", "test_probs.npy")
DEVIATION = "none"
LOSS = Fraction(1, 50)
BIG_LOSS = Fraction(1, 10)
RECOVER = Fraction(1, 2)
HARM = Fraction(1, 50)
HARM_SHARE = Fraction(1, 5)
MIN_HARM_RUNS = 3
PRIMARY = "P-M"
SECONDARY = {"p05": "P-0.5", "pn": "P-N", "plow": "P-low"}
NOT_INFORMATIVE = "not informative"
OUT_DIR = G7B_DIR
SUMMARY = "g7b_score.json"


class Stop(Exception):
    pass


def need(cond: object, msg: str) -> None:
    if not cond:
        raise Stop(msg)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def pushed() -> str:
    lines = PB.read_text(encoding="utf-8").splitlines()
    need(DEV_HEAD in lines, "PREREG_BATCH.md has no deviations heading")
    hits = [m.group(1) for x in lines[lines.index(DEV_HEAD) + 1:] if (m := PUSH_RE.fullmatch(x.strip()))]
    need(len(hits) == 1, "PB needs exactly one line 'G7b pushed <commit> (PREREG_G7B).' before scoring")
    return hits[0]


def load_frozen() -> object:
    for name, want in FROZEN.items():
        need(sha256(FRAMING / name) == want, f"{name} differs from its pin")
    need(not any(k.upper().startswith("G6_") for k in os.environ), "a G6_ variable is set")
    sys.path.insert(0, str(FRAMING))
    import g6_threshold as gt
    for mod in (gt, gt.gi, gt.gc):
        need(Path(mod.__file__).resolve().parent == FRAMING.resolve(), f"{mod.__name__} was not loaded from framing_g7r")
    gt.gi.SPLIT_WINDOWS[DS] = WINDOWS
    gt.gi.TEST_ANOM[DS] = TEST_ANOM
    return gt


def j18_output(gt: object, sid: str, inputs: dict) -> dict:
    d = gt.gc.read_json(G6_DIR / f"g6_{sid}.json", inputs)
    same = (d["script_sha256"], d["inputs_module_sha256"], d["common_sha256"]) == tuple(FROZEN.values())
    need(same, f"g6_{sid}.json was not written by the pinned G6 code")
    need(d["deviation_units"] == DEVIATION, f"g6_{sid}.json used other deviation units")
    return d


def attempt(backend: str, inputs: dict, gt: object) -> dict:
    sdir = G7B_DIR / backend
    done = [p for p in sorted(sdir.glob("a*")) if (p / "done.json").is_file()]
    need(len(done) == 1, f"{sdir}: {len(done)} complete attempts; exactly one is required")
    adir = done[0]
    d = gt.gc.read_json(adir / "done.json", inputs)
    for name in ("start.json", "gate.json"):
        need(d["files"].get(name) == gt.gc.track(adir / name, inputs), f"{adir / name} differs from done.json")
    start = read_json(adir / "start.json")
    need(start["driver_sha256"] == INFER_SHA256 and start["plan"]["g7b_mode"] == "run", f"{adir}: not a run of the pinned driver")
    return {"dir": adir, "files": d["files"], "gate": read_json(adir / "gate.json")["models"]}


def j20_member(m: dict, att: dict, inputs: dict, gt: object) -> dict:
    if m["status"] != "ok":
        return m
    model = Path(str(m["test_dir"])).name
    udir = att["dir"] / DS / model
    if not udir.is_dir():
        tier = (att["gate"].get(model) or {}).get("tier")
        return {**m, "status": "G7b gate failed" if tier == "fail" else "G7b not run"}
    for name in UNIT_FILES:
        rel = f"{DS}/{model}/{name}"
        need(att["files"].get(rel) == gt.gc.track(udir / name, inputs), f"{rel} differs from done.json")
    return {**m, "test_dir": udir}


def boot(gt: object) -> dict:
    return {"resamples": gt.N_BOOT, "seed": gt.BOOT_SEED, "cluster": "run", "percentiles": list(gt.CI_PERCENTILES),
            "arithmetic": "exact medians and type-7 percentiles; numpy.percentile cross-check within 1e-9"}


def score_set(gt: object, sid: str, base: str, att: dict, cfg: dict, inputs: dict, g7b: dict) -> dict:
    sp = gt.SET_TABLE[base]
    mode, members, info = gt.gi.resolve_members(base, sp, cfg, inputs, gt.SET_TABLE)
    members = [j20_member(m, att, inputs, gt) for m in members]
    status = gt.effective_status(sp, mode)
    sp20 = {**sp, "test_ds": DS}
    data = gt.gi.load_data(sp20, cfg, inputs)
    body = gt.score_members(sid, sp20, status, members, data, inputs)
    return {"rule": "G6", "set": sid, "unit": sp.get("unit"), "status_label": status, "role": sp["role"], "mode": mode, **info,
            "test_dataset": DS, "val_dataset": sp["val_ds"], "ls01_raw_input": sp["ls01"],
            "index_script_sha256": data["index_script_sha256"], **body, "boot": boot(gt), **gt.provenance(cfg, inputs),
            "g7b": {**g7b, "base_set": base}}


def exact(x: dict | None) -> Fraction | None:
    return None if x is None else Fraction(x["exact"])


def run_rows(sets: list) -> list:
    rows = []
    for s in sets:
        for r in s.get("runs", []):
            reg = {p: exact(row["regret"]) if row.get("defined") else None for p, row in r["policies"].items()}
            rows.append({"set": s["set"], "tag": r["tag"], "regret": reg})
    return rows


def fx(x: Fraction | None) -> dict | None:
    return None if x is None else {"value": float(x), "exact": f"{x.numerator}/{x.denominator}"}


def verdict(rows: list, pol: str, gt: object) -> dict:
    loss = [r for r in rows if r["regret"]["P-F1"] >= LOSS]
    rest = [r for r in rows if r["regret"]["P-F1"] < LOSS]
    rec = [(r, (r["regret"]["P-F1"] - r["regret"][pol]) / r["regret"]["P-F1"]) for r in loss if r["regret"][pol] is not None]
    harm = [(r, r["regret"][pol] - r["regret"]["P-F1"]) for r in rest if r["regret"][pol] is not None]
    med = gt.gc.median_frac([x for _, x in rec]) if rec else None
    k = sum(1 for _, h in harm if h > HARM)
    v1 = NOT_INFORMATIVE if med is None else ("recovers" if med >= RECOVER else "does not recover")
    v2 = NOT_INFORMATIVE if len(harm) < MIN_HARM_RUNS else ("harm" if Fraction(k) > HARM_SHARE * len(harm) else "no harm")
    if v1 == "recovers" and v2 == "no harm":
        label = "transfers better on block 20"
    elif v1 == "does not recover" or v2 == "harm":
        label = "does not transfer better on block 20"
    else:
        label = f"recovery {v1}; harm {v2}"
    left = [f"{r['set']}/{r['tag']}" for r in rows if r["regret"][pol] is None]
    return {"policy": pol, "label": label, "recovery": v1, "harm": v2, "loss_runs": len(loss), "runs": len(rows),
            "recovery_median": fx(med), "recovery_share": {f"{r['set']}/{r['tag']}": fx(x) for r, x in rec},
            "harm_runs_over": k, "harm_runs": len(harm), "harm_delta": {f"{r['set']}/{r['tag']}": fx(x) for r, x in harm},
            "left_out": left}


def describe(rows: list, j18: dict) -> dict:
    per = {}
    for r in rows:
        x = per.setdefault(r["set"], {"runs": 0, "loss": 0, "big_loss": 0})
        x["runs"] += 1
        x["loss"] += int(r["regret"]["P-F1"] >= LOSS)
        x["big_loss"] += int(r["regret"]["P-F1"] >= BIG_LOSS)
    old = [(Fraction(r["policies"]["P-F1"]["regret"]["exact"]), sid, r["tag"]) for sid, d in j18.items() for r in d["runs"]]
    top = max(old)
    now = next((r["regret"]["P-F1"] for r in rows if r["tag"] == top[2]), None)
    return {"per_set": per, "j18_top_run": {"set": top[1], "tag": top[2], "j18_regret": fx(top[0]), "j20_regret": fx(now)}}


def score() -> tuple[list, dict, list]:
    commit = pushed()
    gt = load_frozen()
    inputs = {}
    for p, h in INDEX.items():
        need(gt.gc.track(p, inputs) == h, f"{p} differs from its pin")
    cfg = gt.with_deviation({**gt.config(), "index": list(INDEX), "g7_dir": G7_DIR, "deviation_raw": DEVIATION}, inputs)
    j18 = {base: j18_output(gt, base, inputs) for _, base, _ in SETS}
    atts = {b: attempt(b, inputs, gt) for b in sorted({b for _, _, b in SETS})}
    g7b = {"score_sha256": sha256(SCRIPT), "infer_sha256": INFER_SHA256, "pushed_commit": commit}
    sets = [score_set(gt, sid, base, atts[b], cfg, inputs, g7b) for sid, base, b in SETS]
    rows = run_rows(sets)
    doc = {"rule": "G7b", **g7b, "frozen": FROZEN, "sets": [{"set": s["set"], "file": f"g6_{s['set']}.json",
                                                             "line": gt.set_line(s["set"], s)} for s in sets],
           "primary": verdict(rows, PRIMARY, gt), "secondary": {k: verdict(rows, p, gt) for k, p in SECONDARY.items()},
           "describe": describe(rows, j18),
           "constants": {"loss": "1/50", "big_loss": "1/10", "recover": "1/2", "harm": "1/50", "harm_share": "1/5",
                         "min_harm_runs": MIN_HARM_RUNS},
           "inputs": dict(sorted(inputs.items())), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    lines = [s["line"] for s in doc["sets"]] + [f"G7b pooled {PRIMARY}: {doc['primary']['label']}"]
    lines += [f"G7b pooled {p} (secondary): {doc['secondary'][k]['label']}" for k, p in SECONDARY.items()]
    return sets, doc, lines


def write_x(path: Path, obj: dict) -> None:
    with open(path, "x", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=1))


def main() -> int:
    outs = [OUT_DIR / SUMMARY] + [OUT_DIR / f"g6_{sid}.json" for sid, _, _ in SETS]
    if any(p.exists() for p in outs):
        print(f"STOP: an output of G7b exists in {OUT_DIR}; G7b is scored once")
        return 1
    try:
        sets, doc, lines = score()
    except Exception as e:
        print(f"STOP: {type(e).__name__}: {e}")
        return 1
    for s in sets:
        write_x(OUT_DIR / f"g6_{s['set']}.json", s)
        print(OUT_DIR / f"g6_{s['set']}.json")
    write_x(OUT_DIR / SUMMARY, doc)
    print(OUT_DIR / SUMMARY)
    for x in lines:
        print(x)
    return 0


if __name__ == "__main__":
    sys.exit(main())
