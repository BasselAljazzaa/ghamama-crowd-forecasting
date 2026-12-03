"""Round 18 Task D: the clean-copy reproduction check of final_package/ (reports/round_18_designs.md, section 4).

    python methods/r18_package_check.py

1. Removes the package's own run products (work/, output/, __pycache__/, data/*.csv) so that it ships without caches or data.
2. Lists the package files and checks: no pickle, no probe file, no sample_submission.csv, no data file.
3. Copies the package to cache/r18_cleancopy/ (a fresh folder inside the project), puts ONLY train.csv and test.csv in its
   data/, and runs `python -I build.py --check --audit` there (isolated: no project module, no PYTHONPATH, no user site).
4. Compares the two outputs with the uploaded files in submissions/ byte for byte (SHA-256 shown), then deletes the copy.
Output: reports/figures/round18_package.txt
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "final_package")
COPY = os.path.join(ROOT, "cache", "r18_cleancopy")
OUT = os.path.join(ROOT, "reports", "figures", "round18_package.txt")
FILES = ("sub_r14_fri_jumua.csv", "sub_r13_nocomb_hedge.csv")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def strip(folder):
    for d in ("work", "output"):
        shutil.rmtree(os.path.join(folder, d), ignore_errors=True)
    for dp, dn, fn in os.walk(folder):
        for d in list(dn):
            if d == "__pycache__":
                shutil.rmtree(os.path.join(dp, d))
    for f in os.listdir(os.path.join(folder, "data")):
        if f.endswith(".csv"):
            os.remove(os.path.join(folder, "data", f))


def main():
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    strip(PKG)
    say("# Round 18 Task D: final_package/ contents (after removing run products)")
    bad = []
    for dp, dn, fn in os.walk(PKG):
        for f in sorted(fn):
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, PKG).replace(os.sep, "/")
            say(f"   {rel:42s} {os.path.getsize(p):8d} bytes")
            if f.endswith((".pkl", ".pickle")) or f.startswith("probe") or "sample_submission" in f or \
                    (rel.startswith("data/") and f.endswith(".csv")):
                bad.append(rel)
    say(f"   forbidden files (pickle, probe, sample, data): {bad if bad else 'none'}")

    shutil.rmtree(COPY, ignore_errors=True)
    shutil.copytree(PKG, COPY)
    for f in ("train.csv", "test.csv"):
        shutil.copy2(os.path.join(ROOT, "data", f), os.path.join(COPY, "data", f))
    say(f"\n# Clean copy: cache/r18_cleancopy/ with data/ = {sorted(os.listdir(os.path.join(COPY, 'data')))}")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MADINAH_DATA")}
    env["PYTHONIOENCODING"] = "utf-8"
    t = time.time()
    r = subprocess.run([sys.executable, "-I", "build.py", "--check", "--audit"], cwd=COPY, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    say(f"   python -I build.py --check --audit: exit code {r.returncode}, {time.time() - t:.0f} s")
    for s in r.stdout.splitlines():
        say("   | " + s)
    if r.stderr.strip():
        say("   stderr (last 15 lines):")
        for s in r.stderr.strip().splitlines()[-15:]:
            say("   ! " + s)
    say("\n# Outputs vs the uploaded files in submissions/")
    ok = r.returncode == 0
    for f in FILES:
        a, b = os.path.join(COPY, "output", f), os.path.join(ROOT, "submissions", f)
        same = os.path.exists(a) and open(a, "rb").read() == open(b, "rb").read()
        ok &= same
        say(f"   {f}: identical {same}; sha256 {sha(a) if os.path.exists(a) else '-'}")
    say(f"\nRESULT: {'PASS' if ok and not bad else 'FAIL'}")
    shutil.rmtree(COPY)
    say("(the clean copy was deleted after the check)")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
