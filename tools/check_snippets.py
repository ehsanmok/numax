"""Compile every fenced `mojo` block in the given Markdown files.

A block with a `def main` is compiled as written. One that only declares
(`def`, `struct`, `trait`, `comptime`) gets an empty `main`; any other is a
statement list, whose imports are hoisted and whose rest becomes the body of
a `def main() raises`. A block preceded by `<!-- doc-check: continues -->`
extends the program of the block above it, so prose can split a long
listing. Each block is compiled with `mojo build -I . --emit llvm`
(every instantiation, no machine code) into a scratch directory, and the script exits non-zero if any block fails, printing the
file, the block's first line number and the compiler error.

A block that asks for the device (`gpu=True`, or a `DeviceContext()`) is compiled with
`--target-accelerator sm_80`, as `examples-gpu-build` compiles the GPU
examples: nothing here runs a block, and without a named target a
GPU-less machine -- CI's Linux runner -- cannot instantiate the device
path at all.

Blocks are independent, so they build concurrently (`tools/jobs.py`).

    python3 tools/check_snippets.py docs README.md
"""

import glob
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from jobs import jobs

CONTINUES = "<!-- doc-check: continues -->"


def blocks(path):
    """`(line, code)` for each fenced `mojo` block in `path`."""
    text = open(path).read()
    previous = ""
    for m in re.finditer(r"(?ms)^```mojo\n(.*?)^```", text):
        code = m.group(1)
        if text[: m.start()].rstrip().endswith(CONTINUES):
            code = previous + "\n\n" + code
        previous = code
        yield text[: m.start()].count("\n") + 2, code


def program(code):
    if re.search(r"(?m)^def main\(", code):
        return code
    # Declarations cannot nest in a `main`; give the module an empty one.
    if re.search(r"(?m)^(def|struct|trait|comptime) ", code):
        return code + "\n\ndef main():\n    pass\n"
    imports = [l for l in code.split("\n") if re.match(r"(from|import) ", l)]
    body = [l for l in code.split("\n") if not re.match(r"(from|import) ", l)]
    lines = ["    " + l if l.strip() else "" for l in body]
    return "\n".join(imports) + "\n\n\ndef main() raises:\n" + "\n".join(lines) + "\n    pass\n"


def check(job):
    """The error lines of one block's build, or None if it compiled."""
    src, path, line, code = job
    open(src, "w").write(program(code))
    command = ["mojo", "build", "--Werror", "-j", "4", "--emit", "llvm", "-I", ".", src, "-o", src[:-5] + ".ll"]
    if "gpu=True" in code or "DeviceContext()" in code:
        command[2:2] = ["--target-accelerator", "sm_80"]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode == 0:
        return None
    log = (result.stdout + result.stderr).split("\n")
    errors = [l.replace(src, f"{path}:{line}") for l in log if "error" in l]
    return errors or [f"mojo exited with status {result.returncode}"]


def main():
    paths = []
    for arg in sys.argv[1:]:
        found = glob.glob(f"{arg}/**/*.md", recursive=True)
        paths += sorted(found) if os.path.isdir(arg) else [arg]
    failures = 0
    with tempfile.TemporaryDirectory() as scratch:
        work = [
            (os.path.join(scratch, f"snippet_{i}.mojo"), path, line, code)
            for i, (path, line, code) in enumerate(
                (p, line, code) for p in paths for line, code in blocks(p)
            )
        ]
        if not work:
            print("no `mojo` blocks found")
            sys.exit(1)
        with ThreadPoolExecutor(jobs()) as pool:
            for (_, path, line, _), errors in zip(work, pool.map(check, work)):
                if errors is None:
                    print(f"ok   {path}:{line}")
                    continue
                failures += 1
                print(f"FAIL {path}:{line}")
                for l in errors[:5]:
                    print("    " + l)
    print(f"{len(work) - failures} of {len(work)} blocks compiled")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
