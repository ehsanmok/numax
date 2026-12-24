"""Build every program in `tests/compile_fail/` and require each to fail
with the message it names.

A mistake numax promises to stop at compile time -- an operator between
two dtypes, two compile-time shapes that do not broadcast, an oversized
`Array`-tier matrix -- is a claim `std.testing` cannot check, since a test
that does not compile does not run. Each file here is one such mistake,
headed by one or more `# expect: <text>` lines; the check passes when
`mojo build -I .` exits non-zero and every expected text appears in its
output, and fails when a program builds (the guard is gone) or fails
with a different message (the guard no longer speaks).

    python3 tools/check_compile_fail.py
"""

import glob
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from jobs import jobs


def check(path, scratch):
    """What is wrong with one program, as printable lines; empty if it fails
    to build with every message it names."""
    expected = re.findall(r"(?m)^# expect: (.+)$", open(path).read())
    if not expected:
        return ["no `# expect:` line"]
    out = os.path.join(scratch, os.path.basename(path)[:-5])
    result = subprocess.run(
        ["mojo", "build", "-j", "4", "-I", ".", path, "-o", out],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return ["built, and was meant not to"]
    log = result.stdout + result.stderr
    missing = [f"missing: {e}" for e in expected if e not in log]
    if missing:
        missing += [l for l in log.split("\n") if "error" in l or "constraint" in l][:5]
    return missing


def main():
    paths = sorted(glob.glob("tests/compile_fail/*.mojo"))
    if not paths:
        print("no programs under tests/compile_fail/")
        sys.exit(1)
    failures = 0
    with tempfile.TemporaryDirectory() as scratch, ThreadPoolExecutor(jobs()) as pool:
        for path, wrong in zip(paths, pool.map(lambda p: check(p, scratch), paths)):
            print(f"{'FAIL' if wrong else 'ok  '} {path}")
            for line in wrong:
                print("    " + line)
            failures += bool(wrong)
    print(f"{len(paths) - failures} of {len(paths)} programs failed as expected")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
