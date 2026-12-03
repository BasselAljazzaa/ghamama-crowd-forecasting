"""Round 6, task A2: rebuild the cached sources of the composed files from scratch and audit the
forward rows. Run from the project root:  python methods/r6_verify.py
Writes reports/figures/round6_verify.txt."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from baselines import V2Algorithm  # noqa: E402
from methods import compose as C  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round6_verify.txt")
lines = []
t0 = time.time()
res = C.verify_sources()
lines.append(f"verify_sources: {res}  ({time.time() - t0:.0f} s)")
t0 = time.time()
aud = ev.scramble_audit(lambda s: V2Algorithm(s), real=True)
lines.append("scramble audit of v2 on the real test (forecast + hidden-future rows of every upload file "
             "come from v2; the Saturday D hidden-future x 1.07 is a constant):")
lines.append(aud.to_string(index=False) + f"  ({time.time() - t0:.0f} s)")
lines.append("composer byte-for-byte check:")
lines.append(C.check().to_string(index=False))
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
