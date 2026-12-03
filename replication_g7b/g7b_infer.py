import hashlib
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path("E:/AI/MODERA")
SCRIPT = Path(__file__).resolve()
WRAPPER_SHA256 = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
G0C = ROOT / "revision/g0c"
FROZEN = {"g7_infer.py": "0c766ca9281e61db333f2e0ad779905cb4480d35cfa012f1c96b885613d9397e",
          "g7_common.py": "eb2ebc4401f85598243b15778ec52232a16a755cfb2a7b9d9803f8405db76bd3"}
PINS = ROOT / "revision/g7b/g7b_pins.json"
PINS_SHA256 = "752ee7cc862f0fb0a03553af997b36327dbb039e2542d658ba2142e110ef52f1"
OUT = ROOT / "runs/framing/g7b"
FREEZE_LOG = ROOT / "revision/FREEZE_LOG.md"
FREEZE_HEAD = "## Freeze G7b"
PB = ROOT / "revision/PREREG_BATCH.md"
DEV_HEAD = "## Deviations (append-only)"
PUSH_RE = re.compile(r"(?:- )?G7b pushed ([0-9a-f]{40}) \(PREREG_G7B\)\.")
STAGE_TAG = "j20"
SPLITS = {"run": ("Thunderbird_B4", "test", 20000, "j20"), "smoke": ("Thunderbird_B2", "test", 20000, "j18")}
UNIT_ROLES = ("pub", "m1", "e1t")
WANT_ROLES = sorted(["d0"] + ["pub"] * 3 + ["m1"] * 6 + ["e1t"] * 3)
PIN_KEYS = ("roots_manifest", "versions", "data_root", "ckpt_roots", "backends", "data", "label_index", "models")
PROTECTED = (ROOT, Path("E:/AI/MODERA_dev"), Path("E:/AI/MODERA_G0C"))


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


def load_driver() -> tuple:
    for name, want in FROZEN.items():
        need(sha256(G0C / name) == want, f"{name} differs from its pin")
    sys.path.insert(0, str(G0C))
    import g7_infer as gi
    need(Path(gi.__file__).resolve().parent == G0C.resolve(), "g7_infer was not loaded from revision/g0c")
    return gi, gi.cm


def read_env(environ: dict) -> dict:
    mode, backend = environ.get("G7B_MODE", ""), environ.get("G7B_BACKEND", "")
    need(mode in SPLITS and backend in ("rel", "dev"), "G7B_MODE must be run or smoke and G7B_BACKEND rel or dev")
    need(environ.get("CUDA_VISIBLE_DEVICES") != "-1", "G7b needs the GPU; CUDA_VISIBLE_DEVICES is -1")
    models = [x.strip() for x in environ.get("G7B_MODELS", "").split(",") if x.strip()]
    out = environ.get("G7B_OUT", "").strip()
    need(bool(models) == (mode == "smoke") and bool(out) == (mode == "smoke"),
         "G7B_MODELS and G7B_OUT are required in smoke mode and refused in run mode")
    return {"mode": mode, "backend": backend, "models": models, "out": Path(out) if out else OUT}


def check_pins(cm: object, pins: dict) -> None:
    need(all(k in pins for k in PIN_KEYS), "g7b_pins.json lacks a key")
    need(set(pins["label_index"]) == {"j18", "j20"}, "g7b_pins.json label_index needs j18 and j20")
    need(sorted(m["role"] for m in pins["models"].values()) == WANT_ROLES, "g7b_pins.json needs the D0 reference and 12 models")
    for mid, m in pins["models"].items():
        cm.validate_model(mid, m, pins)


def select(cm: object, pins: dict, env: dict) -> dict:
    every = cm.backend_models(cm.ordered(pins["models"]), env["backend"])
    if env["mode"] == "run":
        return every
    bad = [m for m in env["models"] if m not in every or every[m]["role"] not in UNIT_ROLES]
    need(not bad, f"smoke mode: not a scored model of backend {env['backend']}: {', '.join(bad)}")
    return {k: v for k, v in every.items() if k in env["models"]}


def set_split(cm: object, mode: str) -> tuple:
    split = SPLITS[mode]
    cm.UNIT_DATA[split[0]] = split
    for role in UNIT_ROLES:
        cm.ROLE_UNITS[role] = (split[0],)
    return split


def pushed() -> str:
    lines = PB.read_text(encoding="utf-8").splitlines()
    need(DEV_HEAD in lines, "PREREG_BATCH.md has no deviations heading")
    hits = [m.group(1) for x in lines[lines.index(DEV_HEAD) + 1:] if (m := PUSH_RE.fullmatch(x.strip()))]
    need(len(hits) == 1, "PB needs exactly one line 'G7b pushed <commit> (PREREG_G7B).' before block 20 is run")
    return hits[0]


def check_out(cm: object, env: dict) -> Path:
    out = env["out"]
    if env["mode"] == "run":
        text = FREEZE_LOG.read_text(encoding="utf-8")
        need(any(x.startswith(FREEZE_HEAD) for x in text.splitlines()), "G7b is not frozen (no '## Freeze G7b' entry)")
        return OUT
    need(out.is_dir(), f"{out} must exist in smoke mode")
    need(not any(cm.is_under(out, p) for p in PROTECTED), f"{out}: smoke mode writes outside the project only")
    return out


def run(environ: dict) -> None:
    gi, cm = load_driver()
    gi.refuse_modera_env(environ)
    need(gi.common_ok(), "g7_common.py is not the copy g7_infer.py pins")
    env = read_env(environ)
    inputs = {}
    pins_sha, pins = cm.load_pinned((str(PINS), PINS_SHA256), "G7b pins", inputs)
    check_pins(cm, pins)
    models = select(cm, pins, env)
    split = set_split(cm, env["mode"])
    out = check_out(cm, env)
    bs = gi.batchstate()
    gi.batch_gate(bs)
    sdir = out / env["backend"]
    states = cm.attempt_states(sdir)
    need(not any(s["complete"] for s in states), f"{sdir} holds a complete attempt; G7b is never run again")
    k = cm.next_k(states)
    ctx = gi.make_ctx({"mode": "stage", "stage": STAGE_TAG, "backend": env["backend"]}, pins, pins_sha, out, inputs, models)
    commit = pushed() if env["mode"] == "run" else None
    plan = {"g7b_mode": env["mode"], "split": list(split), "frozen": dict(FROZEN), "pushed_commit": commit}
    cur = gi.prepared({**ctx, "driver": WRAPPER_SHA256, "plan": plan})
    gi.gpu_gate(bs)
    adir = cm.start_attempt(sdir, k, gi.start_doc(cur, k))
    print(adir)
    gi.run_attempt(cur, adir, k)


def main() -> int:
    try:
        run(dict(os.environ))
    except Exception as e:
        kind = type(e).__name__
        if kind == "Stop" or kind == "AttemptFailed":
            print(f"STOP: {e}")
            return getattr(e, "code", 1)
        print(f"STOP: {kind} outside any attempt folder")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
