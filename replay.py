"""Replay the corpus: was the gate green on code that was wrong?

Three states per case, each test script in a fresh process:

  old = old code   + old tests         the gate the author saw (must be GREEN)
  new = old code   + the fix's tests   the defect made visible (must be RED)
  fix = fixed code + the fix's tests   control: the environment works (must be GREEN)

Needs Python 3.12 and requirements.txt. No GPU, network, database or git. It writes only to --work.

  python replay.py --work <empty dir> [--only <case> ...] [--slow] [--jobs 6]

Modes (field `mode` in corpus.json):
  plain   torch / transformers are blocked, which makes the start fast
  torch   the test needs torch and panns_inference (requirements-torch.txt); run with --torch
  compat  names the old code lacks become stubs that raise, unknown keyword arguments are dropped
  step    compat, and the test runs one statement at a time past the ones that need a stub
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import synthetic_voice

HERE = Path(__file__).resolve().parent
VOICE_TEST = "verify_chunked_lang_unit.py"
SLOW = ("verify_text_properties.py", VOICE_TEST)
FAIL_LINE = re.compile(r"^\s*(\[?FAIL|STEPFAIL)\b")
KEEP = ("SYSTEMROOT", "PATH", "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "COMSPEC", "LANG",
        "LD_LIBRARY_PATH", "VIRTUAL_ENV")
WANT = {"old": "green", "new": "red", "fix": "green"}


def prepare(case: str, states: dict, work: Path) -> None:
    for state, files in states.items():
        for path, file_id in files.items():
            dest = work / f"{case}_{state}" / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HERE / "files" / f"{file_id}.py", dest)
            if dest.name == VOICE_TEST:
                synthetic_voice.write(dest.parents[1] / "tests" / "fixtures" / "sample_speech.wav")


def run(job: tuple[str, str, dict], work: Path) -> dict:
    case, state, suite = job
    mode = suite.get("mode", "plain")
    # The gate state is always the untouched test: stubs are for reading the new checks only.
    if state == "old" and mode in ("compat", "step"):
        mode = "plain"
    path = [suite.get("side", "worker"), "."]
    if mode != "torch":
        path.insert(0, str(HERE / "shims" / ("plain" if mode == "plain" else "compat")))
    tmp = work / "tmp" / f"{case}_{state}_{Path(suite['suite']).stem}"
    tmp.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k.upper() in KEEP}
    env.update(
        PYTHONPATH=os.pathsep.join(path), PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
        HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="-1", SUPABASE_URL="http://127.0.0.1:9",
        SUPABASE_SERVICE_ROLE_KEY="dummy", SUPABASE_ANON_KEY="dummy",
        TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp),
    )
    cmd = [sys.executable, *([str(HERE / "shims" / "step.py")] if mode == "step" else []),
           f"tooling/{suite['suite']}"]
    try:
        proc = subprocess.run(cmd, cwd=work / f"{case}_{state}", env=env, capture_output=True,
                              timeout=600)
    except subprocess.TimeoutExpired:
        return {"case": case, "state": state, "suite": suite["suite"], "result": "timeout",
                "failing": []}
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    failing = [" ".join(x.split()) for x in out.splitlines() if FAIL_LINE.match(x)]
    failing += [x for x in err.splitlines() if x.startswith(("AssertionError", "KeyError"))]
    red = bool(failing) if mode == "step" else proc.returncode != 0
    last = err.strip().splitlines()[-1:] if red and not failing else []
    return {"case": case, "state": state, "suite": suite["suite"],
            "result": "red" if red else "green", "failing": failing[:6], "error": last}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--slow", action="store_true", help="add the two slow tests (minutes)")
    ap.add_argument("--torch", action="store_true", help="add the one test that needs torch")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    started = time.time()
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    cases = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))["confirmed"]
    missing = sorted({i for states in manifest.values() for files in states.values()
                      for i in files.values() if not (HERE / "files" / f"{i}.py").exists()})
    if missing:
        raise SystemExit(f"the package is incomplete, files missing: {', '.join(missing)}")

    def wanted(suite: dict) -> bool:
        return ((args.slow or suite["suite"] not in SLOW)
                and (args.torch or suite.get("mode") != "torch"))

    picked = [c for c in cases if not args.only or c["fix"] in args.only]
    suites = [(c["fix"], s) for c in picked for s in c["suites"]]
    jobs = [(case, state, s) for case, s in suites if wanted(s) for state in WANT]
    work = args.work.resolve()
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"{work} is not empty")
    work.mkdir(parents=True, exist_ok=True)
    for case in sorted({j[0] for j in jobs}):
        prepare(case, manifest[case], work)
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda j: run(j, work), jobs))
    by: dict[tuple[str, str], dict] = {}
    for r in rows:
        by.setdefault((r["case"], r["suite"]), {})[r["state"]] = r
    bad = 0
    for (case, suite), st in by.items():
        ok = all(st[s]["result"] == WANT[s] for s in WANT) and bool(st["new"]["failing"])
        bad += not ok
        print("ok  " if ok else "DIFF", case, f"{suite:<38}", "old/new/fix =",
              "/".join(st[s]["result"] for s in WANT))
        if ok:
            print(f"       {st['new']['failing'][0][:150]}")
        else:
            for s in WANT:
                if st[s]["result"] != WANT[s] or s == "new":
                    print(f"       {s}: {(st[s]['failing'] or st[s].get('error') or ['-'])[0][:200]}")
    print(f"\n{len(by)} test(s), {bad} not as recorded, {len(suites) - len(by)} skipped, "
          f"{time.time() - started:.0f}s")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
