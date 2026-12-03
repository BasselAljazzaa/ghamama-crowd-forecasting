"""Round 46 section 6: trial-run every flag combination on throw-away package copies (sequential: the clean-copy folder is
shared). The recommended combination runs LAST, so the repo's compose block and submissions/sub_r46_pick*_final.csv end in it."""
import os, shutil, subprocess, sys, re
ROOT = os.getcwd()
env = dict(os.environ, PYTHONIOENCODING="utf-8")
COMBOS = {
    "fallback_nohfog": [],                                                       # = round 44 base pair (HF-OG fails compliance)
    "hfog_today": ["--hfog", "shrunk"],                                          # = the 03:00 provisional pair
    "hfog_pair_today_dampp2": ["--hfog", "shrunk", "--damp", "p2"],
    "hfog_opt_dampp2": ["--hfog", "shrunk", "--d1", "1.08", "--d2", "1.20", "--damp", "p2"],
    "hfog_rec_dampboth": ["--hfog", "shrunk", "--d1", "1.06", "--d2", "1.16", "--damp", "both"],
    "hfog_rec_nodamp": ["--hfog", "shrunk", "--d1", "1.06", "--d2", "1.16"],
    "RECOMMENDED": ["--hfog", "shrunk", "--d1", "1.06", "--d2", "1.16", "--damp", "p2"],
}
only = sys.argv[1:] or list(COMBOS)
res = []
for name in only:
    flags = COMBOS[name]
    pkg = os.path.join(ROOT, "tmp", "pkg_" + name)
    if os.path.exists(pkg):
        shutil.rmtree(pkg)
    shutil.copytree(os.path.join(ROOT, "final_package"), pkg)
    r1 = subprocess.run([sys.executable, "-W", "ignore", "methods/r44_final.py", pkg] + flags, cwd=ROOT, env=env, capture_output=True, text=True)
    fri = re.findall(r"Friday rows vs the current package files: max \|diff\| (\S+) (\S+)", r1.stdout)
    sat = re.findall(r"Saturday rows changed vs the current package files: (.*)", r1.stdout)
    r2 = subprocess.run([sys.executable, "-W", "ignore", "methods/r40_package_check.py", pkg], cwd=ROOT, env=env, capture_output=True, text=True)
    ok = "RESULT: PASS" in r2.stdout
    aud = [l.strip() for l in r2.stdout.splitlines() if "audit" in l and "max |change|" in l]
    sha = [l.strip() for l in r2.stdout.splitlines() if "sha256" in l]
    line = f"{name}: flags {' '.join(flags) or '(none)'} | repo exit {r1.returncode}, Friday rows max |diff| {fri} | package {'PASS' if ok else 'FAIL'} | {sat}"
    res.append(line)
    print(line, flush=True)
    for a in aud + sha:
        print("    " + a, flush=True)
    if r1.returncode or not ok:
        print(r1.stdout[-1500:], r1.stderr[-1500:], r2.stdout[-1500:], r2.stderr[-1500:], flush=True)
    shutil.rmtree(pkg)
open(os.path.join(ROOT, "reports", "figures", "round46_trials.txt"), "a", encoding="utf-8").write("\n".join(res) + "\n")
