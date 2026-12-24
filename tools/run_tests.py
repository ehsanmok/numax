#!/usr/bin/env python3
"""Build and run the test suite in shards sized to the machine.

    python3 tools/run_tests.py                          # everything but the device suite
    python3 tools/run_tests.py tests/gpu                # the `gpu=True` suite
    python3 tools/run_tests.py tests/linalg             # one area
    python3 tools/run_tests.py tests/core/test_dual.mojo
    python3 tools/run_tests.py tests/gpu --build-only   # compile, do not run

The cost is compilation, not the test bodies, and a binary's fixed share of
it (parsing `numax`, linking) is about two seconds. So the tests are cut
into shards, each a generated `main` that imports some `def test_*` and
registers them, and the shards build concurrently. Each runs as soon as it
is built; device shards take turns on the accelerator.

A shard holds up to `SHARD_LINES` of test source, weighted by area, which
tracks compile time well enough to balance by. Larger shards share more
instantiations and smaller ones overlap better; the value is where the two
met on 192 cores (72 s cold, against 353 s for one binary per area), and it
keeps a shard's compile near 2 GB, which is what a CI runner has per job.

Shards are generated from the tree on every run, so a new test file is
picked up by being there and nothing can go stale. Two shapes would lose
tests silently and are errors instead: a file with no plain `def test_*`,
and a parameterized `def test_*[...]`, which a shard cannot import by name.
Each shard's report must also name as many tests as were registered in it.
"""

import glob
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from jobs import jobs

GPU_ROOT = "tests/gpu"
# Programs that must not build; `tools/check_compile_fail.py` has them.
NOT_TESTS = "tests/compile_fail"

TEST_DEF = re.compile(r"^def (test_\w*)\s*(.)", re.M)
TOP_LEVEL = re.compile(r"^(?:def|struct|comptime|@|trait)\b|^@", re.M)

# The Mojo runtime can segfault on a fresh process before any user code
# runs, inside `libKGENCompilerRTShared`; a real failure fails every time.
ATTEMPTS = 3

SHARD_LINES = int(os.environ.get("SHARD_LINES", 600))

# Compile time per test line, relative to the other areas: what these
# instantiate (MAX's `matmul`, factorizations) costs more than their length.
WEIGHT = {"linalg": 3, "sparse": 3, "optimize": 2, "spatial": 2}

device = threading.Lock()


def fail(message):
    sys.exit(f"ERROR: {message}")


def test_files(targets):
    """The test files under `targets`; `tests` alone leaves out the device
    suite, which only builds for a machine with an accelerator."""
    files = []
    for target in targets:
        if target.endswith(".mojo"):
            files.append(target)
            continue
        found = sorted(glob.glob(f"{target}/**/*.mojo", recursive=True))
        if not target.startswith(GPU_ROOT):
            found = [f for f in found if not f.startswith(GPU_ROOT + "/")]
        files += [f for f in found if not f.startswith(NOT_TESTS + "/")]
    if not files:
        fail(f"no test files under {' '.join(targets)}")
    return files


def tests_in(path):
    """`(name, source lines)` for each test function in `path`."""
    source = open(path).read()
    found = []
    for m in TEST_DEF.finditer(source):
        if m.group(2) == "[":
            fail(
                f"{path}: `{m.group(1)}` is parameterized, so a shard cannot"
                " import it; give it a plain `def test_*() raises` wrapper"
            )
        after = TOP_LEVEL.search(source, m.end())
        end = after.start() if after else len(source)
        found.append((m.group(1), source.count("\n", m.start(), end)))
    if not found:
        fail(f"{path} has no module-level `def test_*`, so nothing would run")
    return found


def area_of(path):
    """The directory a shard's bare module names resolve against."""
    parts = path.split("/")
    depth = 3 if path.startswith(GPU_ROOT + "/") else 2
    return "/".join(parts[: min(depth, len(parts) - 1)])


def shards(files, budget):
    """`(area, [(module, test)])` per shard, in file order within an area,
    each holding at most `budget` weighted lines unless one test is longer."""
    out = []
    for area in sorted({area_of(f) for f in files}):
        shard, used = [], 0
        for path in (f for f in files if area_of(f) == area):
            module = path[len(area) + 1 : -len(".mojo")].replace("/", ".")
            for name, lines in tests_in(path):
                lines *= WEIGHT.get(os.path.basename(area), 1)
                if shard and used + lines > budget:
                    out.append((area, shard))
                    shard, used = [], 0
                shard.append((module, name))
                used += lines
        out.append((area, shard))
    return out


def render(tests):
    """A shard's `main`. Registration is explicit: `discover_tests` would
    find this module's own functions, of which there are none, and pass."""
    names = [f"{module.replace('.', '__')}__{test}" for module, test in tests]
    lines = ["from std.testing import TestSuite\n"]
    lines += [f"from {m} import {t} as {n}\n" for (m, t), n in zip(tests, names)]
    lines += ["\n\ndef main() raises:\n    var suite = TestSuite()\n"]
    lines += [f"    suite.test[{n}]()\n" for n in names]
    lines += ["    suite^.run()\n"]
    return "".join(lines)


def build(source, binary, area, debug=False):
    if os.path.exists(binary):
        os.remove(binary)
    command = ["mojo", "build", "--Werror", *os.environ.get("TEST_BUILD_FLAGS", "").split()]
    command += ["-j", "4", "-I", ".", "-I", area, source, "-o", binary]
    if not area.startswith(GPU_ROOT):
        command += ["-D", "NUMAX_CPU_ONLY"]
    if debug:
        command += ["-debug-level=line-tables"]
    return subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )


def run(binary, area, expected):
    """None if the shard passed, else its output."""
    if area.startswith(GPU_ROOT):
        with device:
            return run_unlocked(binary, expected)
    return run_unlocked(binary, expected)


def run_unlocked(binary, expected):
    result = subprocess.run(
        [binary], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    if result.returncode != 0:
        return f"{result.stdout}\n(exit status {result.returncode})"
    if f"Running {expected} tests" not in result.stdout:
        return f"{result.stdout}\n(expected {expected} tests to run)"
    return None


def excerpt(log):
    """The errors and the first one's notes. The log opens with other
    modules' output, so its head says nothing about the failure."""
    lines = log.split("\n")
    errors = [i for i, l in enumerate(lines) if " error: " in l]
    if not errors:
        return "\n".join(lines[-40:])
    return "\n".join([lines[i] for i in errors[:20]] + ["..."] + lines[errors[0] :][:80])


def do(shard, stem, build_only):
    """`(what failed or None, output, seconds)` for one shard."""
    area, tests = shard
    source, start = stem + ".mojo", time.time()
    open(source, "w").write(render(tests))
    built = build(source, stem, area)
    if built.returncode != 0:
        # A compiler killed for memory writes no error: -9 says so.
        message = f"{excerpt(built.stdout)}\n(mojo exited with {built.returncode})"
        return "BUILD FAILED", message, time.time() - start
    if build_only:
        return None, "", time.time() - start
    for _ in range(ATTEMPTS):
        output = run(stem, area, len(tests))
        if output is None:
            return None, "", time.time() - start
    # Line tables triple the compile's memory, so only a failure pays for
    # them: they name the function a crash died in.
    if build(source, stem, area, debug=True).returncode == 0:
        output = run(stem, area, len(tests)) or output
    return "FAILED", output, time.time() - start


def main():
    args = sys.argv[1:]
    build_only = "--build-only" in args
    targets = [a.rstrip("/") for a in args if not a.startswith("-")] or ["tests"]
    if stray := [d for d in glob.glob("test*/") if d != "tests/"]:
        fail(f"tests outside tests/ are never run; move {', '.join(stray)} there")

    count = jobs()
    work = shards(test_files(targets), SHARD_LINES)
    # Heaviest areas first, so no long build is left running alone at the end.
    work.sort(key=lambda shard: -WEIGHT.get(os.path.basename(shard[0]), 1))
    out = os.environ.get("BUILD_DIR", "build/" + targets[0].replace("/", "_"))
    os.makedirs(out, exist_ok=True)
    for old in glob.glob(f"{out}/shard_*"):
        os.remove(old)

    total = sum(len(tests) for _, tests in work)
    print(f"{total} tests in {len(work)} shards, {count} at a time", flush=True)
    start, bad = time.time(), 0

    def one(item):
        i, shard = item
        return shard, do(shard, f"{out}/shard_{i:03}", build_only)

    timings = []
    with ThreadPoolExecutor(count) as pool:
        for (area, tests), (problem, output, seconds) in pool.map(one, enumerate(work)):
            modules = sorted({m for m, _ in tests})
            label = f"{area}: {', '.join(modules)}"
            timings.append((seconds, label, len(tests)))
            if problem:
                bad += 1
                print(f"{problem} {label}\n{output}\n", flush=True)
    for seconds, label, n in sorted(timings, reverse=True)[: int(os.environ.get("SLOWEST", 5))]:
        print(f"  {seconds:6.1f}s  {n:3} tests  {label[:100]}")
    verb = "built" if build_only else "passed"
    print(f"{len(work) - bad} of {len(work)} shards {verb} in {time.time() - start:.0f}s")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
