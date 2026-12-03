"""Round 40: the round-24 clean-copy check for any package folder; the files checked = the package's expected/ listing.
    python methods/r40_package_check.py [package folder]   (default final_package) -> reports/figures/round40_package.txt
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r24_package_check as R  # noqa: E402

if __name__ == "__main__":
    pkg = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(R.ROOT, "final_package")
    assert pkg.startswith(R.ROOT)
    R.PKG = pkg
    R.COPY = os.path.join(R.ROOT, "cache", "r40_cleancopy")
    R.OUT = os.path.join(R.ROOT, "reports", "figures", "round40_package_" + os.path.basename(pkg) + ".txt")
    R.FILES = tuple(sorted(os.listdir(os.path.join(pkg, "expected"))))
    print("checking", ascii(pkg), R.FILES)
    R.main()
