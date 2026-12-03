import hashlib
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path("E:/AI/MODERA")
G7_PINS = ROOT / "runs/framing/g0c/g7_pins_20261126_203218.json"
G7_PINS_SHA256 = "c0a61c0dcb2885f8d69690e75c389f3399b7929d008cc8509e24073e49b0b050"
STAGE2 = ROOT / "runs/framing/g7/stage2_rel/a1"
PB = ROOT / "revision/PREREG_BATCH.md"
DEV_HEAD = "## Deviations (append-only)"
PIN_RE = re.compile(r"(?:- )?G7 pin ([A-Za-z0-9_.+-]+) ([0-9a-f]{64}) \(PREREG_FRAMING G0c\)\.")
NEW_DATA = ("Thunderbird_B4/test.csv", "Thunderbird_B4/Thunderbird_B4_structured.csv")
J20_INDEX = ROOT / "runs/framing/g7_label_index_j20.json"
COPY_KEYS = ("roots_manifest", "versions", "data_root", "ckpt_roots", "backends")
WANT_ROLES = sorted(["d0"] + ["pub"] * 3 + ["m1"] * 6 + ["e1t"] * 3)
OUT = ROOT / "revision/g7b/g7b_pins.json"


class Stop(Exception):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def need(cond: object, msg: str) -> None:
    if not cond:
        raise Stop(msg)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def pb_pins() -> dict:
    lines = PB.read_text(encoding="utf-8").splitlines()
    need(DEV_HEAD in lines, "PREREG_BATCH.md has no deviations heading")
    tail = lines[lines.index(DEV_HEAD) + 1:]
    return {m.group(1): m.group(2) for x in tail if (m := PIN_RE.fullmatch(x.strip()))}


def e1t_models() -> dict:
    done = read_json(STAGE2 / "done.json")
    need(done["files"].get("start.json") == sha256(STAGE2 / "start.json"), "stage-2 start.json differs from its done.json hash")
    models = read_json(STAGE2 / "start.json")["plan"]["models"]
    pins = pb_pins()
    for tag, m in models.items():
        need(m["role"] == "e1t" and pins.get(tag) == m["ckpt_sha256"], f"{tag}: no PB pin line with its checkpoint hash")
    return models


def check_models(models: dict) -> None:
    need(sorted(m["role"] for m in models.values()) == WANT_ROLES, "the pins need the D0 reference and 12 models")
    for mid, m in models.items():
        need(sha256(Path(m["ckpt_path"])) == m["ckpt_sha256"], f"{mid}: checkpoint differs from its pin")
        for name, h in m["ref_files"].items():
            need(sha256(Path(m["ref_eval"]) / name) == h, f"{mid}: reference {name} differs from its pin")


def build() -> dict:
    need(sha256(G7_PINS) == G7_PINS_SHA256, "the G7 pins file differs from its hash")
    g7 = read_json(G7_PINS)
    models = {**g7["models"], **e1t_models()}
    check_models(models)
    data = {**g7["data"], **{f: sha256(ROOT / "data" / f) for f in NEW_DATA}}
    index = {"j18": g7["label_index"]["j18"], "j20": {"path": str(J20_INDEX), "sha256": sha256(J20_INDEX)}}
    return {**{k: g7[k] for k in COPY_KEYS}, "data": data, "label_index": index, "models": models,
            "sources": {"g7_pins": [str(G7_PINS), G7_PINS_SHA256], "stage2_start": [str(STAGE2 / "start.json"),
                                                                                    sha256(STAGE2 / "start.json")]}}


def main() -> int:
    if OUT.exists():
        print(f"STOP: {OUT} exists")
        return 1
    try:
        pins = build()
    except (Stop, KeyError, OSError) as e:
        print(f"STOP: {type(e).__name__}: {e}")
        return 1
    with open(OUT, "x", encoding="utf-8") as f:
        f.write(json.dumps(pins, indent=1))
    print(OUT)
    print(sha256(OUT))
    print("models:", ", ".join(sorted(pins["models"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
