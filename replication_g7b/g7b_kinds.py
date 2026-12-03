import hashlib
import importlib.util
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path("E:/AI/MODERA")
WK_PATH = ROOT / "revision/framing/window_kinds.py"
WK_SHA256 = "ef885cf016a8fa25079d1fc9b069d3fca9e49ef3e679dbcfacf48c73ffc3bfdc"
DS = "Thunderbird_B4"
REF = "Thunderbird"
STRUCT_B4 = "Thunderbird_B4/Thunderbird_B4_structured.csv"
WINDOWS_B4 = {"train": 69999, "val": 10000, "test": 20000}
FACTS_B4 = {"kept_lines": 9999995, "anomalous": {"train": 23232, "val": 27, "test": 355}}
OUT = ROOT / "runs/framing/g7_label_index_j20.json"


class Stop(Exception):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_wk() -> object:
    if sha256(WK_PATH) != WK_SHA256:
        raise Stop(f"{WK_PATH} differs from its pin")
    spec = importlib.util.spec_from_file_location("window_kinds", WK_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ref_kinds(wk: object, cache: dict) -> dict:
    st = wk.passes(cache, DS)
    n, cats, _ = wk.window_facts(st["kept"], st["anom"])
    _, cv = wk.cuts(n)
    rs, ra = wk.ref_counts(cache, REF)
    kinds = [wk.kind_of(c, rs, ra) for c in cats[cv:n]]
    return {"reference_train": REF, "test": {k: [i for i, x in enumerate(kinds) if x == k] for k in wk.KINDS}}


def block_checks(wk: object, entry: dict, checks: dict) -> None:
    t = entry["test"]["summary"]
    got = {"train": entry["train_anomalous"], "val": entry["val"]["summary"]["anomalous"], "test": t["anomalous"]}
    wk.check(checks, f"{DS}_kept_lines", FACTS_B4["kept_lines"], entry["kept_lines"])
    wk.check(checks, f"{DS}_anomalous", FACTS_B4["anomalous"], got)
    wk.check(checks, f"{DS}_test_all_seen_alone", t["anomalous"], t["kinds"]["seen_alone"])


def build(wk: object) -> tuple[dict, dict]:
    wk.STRUCT[DS] = STRUCT_B4
    wk.WINDOWS[DS] = WINDOWS_B4
    checks, cache = {}, {}
    wk.mask_checks(checks)
    entry, _ = wk.dataset_entry(DS, cache, checks, wk.read_klist())
    entry = {**entry, "kind_ref": ref_kinds(wk, cache)}
    block_checks(wk, entry, checks)
    return entry, checks


def input_files(wk: object) -> list:
    d = wk.DATA_ROOT
    return [wk.KLIST, wk.DATA_LOADER, d / STRUCT_B4, d / DS / "val.csv", d / DS / "test.csv", d / wk.STRUCT[REF]]


def main() -> int:
    if OUT.exists():
        print(f"STOP: {OUT} exists; the index is built once")
        return 1
    try:
        wk = load_wk()
        entry, checks = build(wk)
    except (Stop, KeyError) as e:
        print(f"STOP: {type(e).__name__}: {e}")
        return 1
    failed = [k for k, c in checks.items() if not c["pass"]]
    for k in failed:
        print(f"STOP: {k} (expected {wk.short(checks[k]['expected'])}, got {wk.short(checks[k]['got'])})")
    if failed:
        return 1
    doc = {"script_sha256": sha256(Path(__file__)), "window_kinds_sha256": WK_SHA256,
           "inputs": {str(p): sha256(p) for p in input_files(wk)}, "window": wk.W, "datasets": {DS: entry}, "bgl": None,
           "checks": checks}
    wk.write_exclusive(OUT, doc)
    print(OUT)
    print(f"checks passed: {len(checks)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
