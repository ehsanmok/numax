# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

νMAX (`numax`) is a numerical computing library for Mojo built on MAX: special
functions, dense linear algebra, quadrature, ODE solvers, FFTs, distributions,
statistics, interpolation, signal processing, and a NumPy-named array surface.
Requires `max-core ==26.8` and `mojo >=1.3.0,<2.0.0` via pixi -- `max-core`
rather than the `max` metapackage, since numax imports the Mojo kernel
packages and nothing Python-facing. `numpy` is in the default environment
for one example only (`npy_to_cholesky.mojo`, which checks the `.npy` round
trip against real NumPy); nothing under `numax/` imports it. `max 26.8` is
what solves; a capability claim in the tree citing `max ==26.5` records the
version it was surveyed at, which is a different fact.

## Commands

Everything runs through pixi tasks (see `pixi.toml`). **Every `mojo`
invocation needs this directory on the import path** — the tasks all spell out
`-I .`; a bare `pixi run mojo <file>` cannot find `numax`.

```bash
pixi run tests                    # all suites (aggregate task)
pixi run tests-gpu                # gpu=True vs host, tests/gpu/ (needs a device)
pixi run test-dual                # one suite; there is a test-<name> task per file
pixi run run tests/core/test_dual.mojo   # arbitrary file with -I . supplied
pixi run examples-cpu             # every example that does not need a GPU
pixi run examples                 # + the GPU ones (needs real Metal/CUDA)
pixi run accuracy                 # max error per function vs. checked-in mpmath refs
pixi run typecheck                # mojo doc over the whole generic surface
pixi run doc-check                # compile every mojo block in docs/quickstart.md and README.md
pixi run compile-fail-check       # each tests/compile_fail/ program fails with its `# expect:` message
pixi run bench                    # map vs. a hand-rolled raw-SIMD loop
pixi run -e dev format            # mojo format over numax examples tests bench
pixi run -e dev format-check      # format + git diff --exit-code
pixi run -e dev docs-build        # mojodoc → target/doc/
```

Cross-language baselines live in separate environments so the default install
stays lean: `pixi run -e bench-python bench-numpy|bench-torch|bench-mlx|bench-cupy`,
`pixi run -e bench-rust bench-thermite`, and
`pixi run -e bench-python accuracy-gen` to regenerate
`bench/accuracy/reference_data.mojo`.

`mojodoc` is installed in the `dev` environment (`pixi.toml` `[feature.dev.dependencies]`) from `ehsanmok/mojodoc` (`branch = "main"`).

### Adding a test suite

Create `tests/<subpkg>/test_<name>.mojo`, then run `pixi run tests-gen`. The
aggregates are generated from the tree, so the new file is picked up by being
there; `pixi run tests` re-checks them and fails if they are stale, which is
what stops a new suite from silently not running. Commit the regenerated
`tests/_agg/agg_<subpkg>.mojo` with the test.

**Every test lives under `tests/`, and nowhere else.** The device suite is
`tests/gpu/` and the compile-time-guard programs are `tests/compile_fail/`;
a new kind of test gets a subdirectory there, never a sibling `tests_*`
directory at the root. `tools/gen_test_aggregates.py` (which `pixi run tests`
runs with `--check`) fails on any root-level `test*` directory other than
`tests/`, `.gitignore` ignores one, and a subtree that is not an area of
`tests` is listed in `NESTED` there so the `tests` root skips it.

Adding a `test-<name>` task and a `tests-per-file` entry is optional and only
buys the one-file spelling used when bisecting.

**Device tests live in `tests/gpu/`**, same layout and same generator
(`pixi run tests-gen` writes `tests/gpu/_agg/` too). `tests/` outside `tests/gpu/`
never names `gpu=True`, because a GPU-less CI runner cannot compile the device path;
`tests/gpu/` compares each `gpu=True` routine against its host answer at
`float32` (Metal has no `double`). `pixi run tests-gpu` runs it on a machine
with an accelerator; CI only compiles it for `sm_80` (`tests-gpu-build`),
serially and without line tables, because compile memory adds up over an
area's files: `tests/gpu/linalg` is split into parts by `SPLIT` in
`tools/gen_test_aggregates.py` so no part passes ~5 GB on the 7 GB macOS
runner. A new heavy device suite in a split area goes into a group there.
Anything a device kernel evaluates at `comptime` must avoid `float64`
`std.math` transcendentals: an `sm_80` build rejects them even at compile
time, where Metal does not.

Test files use `std.testing`: `def test_*() raises` functions plus
`TestSuite.discover_tests[__functions_in_module()]().run()` in `main`. Keep
tests **plain** `def test_x()` — the generator imports them by name and
rejects a parameterized `def test_x[...]()` rather than skipping it.

**How `tests` runs.** One binary per area of `tests/`, built in parallel,
rather than one `mojo` invocation per file. The per-file chain re-elaborated
the whole source graph 89 times, and that was the entire cost — the 1437 test
bodies run in under a second. It is the dominant term in CI: the unit-test
step was 22.9 min on macos-15 and 27.4 min on ubuntu-latest before this
(run 35066346719). Locally and warm, 5:30 against 35s.

`pixi run tests-per-file` is the old chain, for bisecting to one file.
`examples-cpu` is the same trick for the build phase only, since each example
is its own `main`: 1:19 to 23s locally, against 2.4–3.1 min on CI.

**CI is always cold**, which is a different regime from any local
measurement: a fresh pixi environment means an empty Mojo compilation cache,
and locally the eleven aggregate builds took 3:21 cold against 56s warm.
Caching `$MODULAR_HOME/cache` across runs is the remaining lever; the number
to get first is what one clean CI run writes there.

### Type-check gate for generics

Mojo instantiates generics lazily, so tests do **not** type-check
uninstantiated generic code — and this library is almost entirely generic.
`mojo doc -I . numax` walks the whole public generic surface and catches
breakage tests cannot. Run it after touching generic signatures:
`pixi run typecheck`, which CI runs as its own step.

## Architecture

`docs/architecture.md` is the long form; `docs/parity.md` records what numax
absorbs from NumPy/SciPy, what it routes to MAX, and what it leaves out.
`docs/features.md` is the full public inventory.

Two co-equal axes:

1. **Composable type layer.** One kernel written against the `FloatLike` trait
   (`numax/core/numeric.mojo`) means several things depending on the conformer
   it is instantiated with: `Plain` (value), `Dual` (forward-mode derivative),
   `Gradient` (full gradient), `Compensated` (double-double precision),
   `Decimal` (exact base-10 fixed point), `Complex`, `Interval`. They nest —
   `Gradient[Dual[Plain]]` is a Hessian, `Complex[Dual[Plain]]` differentiates
   holomorphically — so no kernel needs a per-type copy.
2. **NumPy/SciPy parity, MAX-first.** MAX's `TileTensor`, the top-level
   `linalg`/`nn`/`algorithm` roots and `max.algorithm` are the substrate (there
   is no `max.linalg` and no `max.random`; RNG is `std.random`). MAX-first is a
   gate, not a preference: re-implementing something MAX already ships is a
   defect. The gate is below and `docs/parity.md` is the per-area survey the
   dispositions rest on.

**The MAX-first gate.** Before writing any kernel that runs on a `Tensor`,
search for the MAX one — the `user-max-docs` MCP against `stable`, plus the
`~/workspace/modular-oss` checkout — and record the result in
`docs/parity.md`. Search **every** top-level kernel root, not the one the
subsystem's name suggests: `linalg` (the GEMM family), `nn` (graph
operators), `layout` (`TileTensor` itself), and `algorithm` — which is a
reduction library, the `reduce_op` monoids driven by the `rowwise` CPU/GPU
scaffolder. Checking a `max.*` path is not checking the root:
`max.algorithm.functional` exports `elementwise` and little else, while the
top-level `algorithm` root is where the reductions live. Reading the first as
the second is what let numax hand-write a reduction engine MAX already
shipped, the same `max.linalg`-vs-`linalg` distinction one paragraph up.

The same trap runs one level down: **a kernel family is not one module.**
`nn.pad` has no `target` and no `DeviceContext`, so reading it alone says
padding is host-only — but `nn.pad_gpu` sits beside it with the device path
for the constant mode, spelled in raw pointers instead of `TileTensor`.
Grep the whole root for the operation's name (`rg -l pad max/kernels/src/nn/`)
before concluding a path does not exist; a `_gpu` sibling, a differently
spelled entry point, or a second module is the common case, not the rare one.

Then label it:

- **Delegate.** MAX has it, on `TileTensor`. Call it.
- **Extend.** MAX lacks it, or ships it only on the old `LayoutTensor`. numax
  writes it *in MAX's idiom* — `TileTensor` in and out, a
  `target: StaticString = "cpu"` parameter, `ctx: Optional[DeviceContext]`,
  optional `elementwise_lambda_fn`/`elementwise_compute_lambda_fn` epilogues —
  so it stays upstreamable. Cholesky, LU, solve, QR, SVD, eig and the forward
  FFT are all this case.
- **Diverge.** MAX cannot express it. Only the `Array[T, n*n]` `FloatLike`
  tier, and only where conformer genericity or register residency is the
  actual reason.

Two rules hold the boundary. **Interop is `TileTensor`-only**: a MAX API that
takes the older `LayoutTensor` is denied, not bridged — `linalg.qr_factorization`
(with `apply_q`/`form_q`) and `outer_product_acc` are the ones met so far, and
`rg LayoutTensor numax/` stays free of code. And **the user-facing tensor
types are `Tensor` and `TensorView`, both `TensorLike`** (`numax/core/tensorlike.mojo`):
`Tensor` owns a `DeviceBuffer`, `TensorView` borrows a `TileTensor` plus the device
it lives on, and a public routine takes either through the trait bound
(`def f[T: TensorLike](a: T)`, spelling extents as `dim[T, i]` and guarding a
flattening walk with `is_row_major[T]`). A bare `TileTensor` appears at the
interop boundary (`.tile()`, which borrows at the mutability of the binding
and erases to `MutAnyOrigin` through MAX's implicit cast), inside `TensorView`, and
in the kernel-author primitives of `numax/core/functional.mojo`, never as the
thing a user of `numax.linalg` passes. `Tensor` is also `DevicePassable`, so
`enqueue_function` takes the tensor and the kernel receives its view.

Mojo 1.1 trap behind that trait: a struct parameter does **not** satisfy a
trait's associated `comptime` member of the same name, so `Tensor`'s
parameters are `dtype_`/`LayoutType_` re-exposed as `comptime dtype`/
`LayoutType`, the way MAX's `KVCacheT` conformers do. Positional spellings
are unaffected; keep it that way and never name them by keyword.

**Never write per-arch code.** `matmul` already dispatches Apple simdgroup,
SM100, SM90, Ampere/CDNA, vendor cuBLAS/rocBLAS/hipBLASLt, AMD RDNA and a naive
fallback behind one entry point; numax's whole part is passing `target="gpu"`.
There is no `has_nvidia_gpu_accelerator`, `has_amd_gpu_accelerator` or Apple
branch anywhere in numax. Keep it that way.

Verify signatures against the pinned release, not the checkout —
`~/workspace/modular-oss` tracks MAX 26.6.0.dev/Mojo 1.1.0.dev and its `linalg`
module list already differs from `stable`. Note also that the MCP's
`docs_check_imports` reports false `not_found` for nested Mojo kernel paths
(it rejects `linalg.matmul` and even `max.gpu.host`); `docs_get` on the package
page is the reliable check, at `/api/mojo/<pkg>/<module>.md` and then
`/api/mojo/<pkg>/<module>/<symbol>.md`.

Adding a `FloatLike` method is expensive — every present and future conformer
must implement it. The trait grew only when call sites multiplied *and* the
workaround was numerically wrong, not merely verbose.

### The fixed-iteration invariant and the two tiers

**Tier 1** (`FloatLike`-generic): fixed iteration count, no per-lane
branching. A `Self` may hold a SIMD vector whose lanes disagree about which
branch they want, and `FloatLike` has no `select`, so a fixed amount of uniform
work is done and per-lane selection is an arithmetic `0`/`1` blend built from
`copysign` (`max_of`/`min_of`/`ge_indicator`/`blend` in
`numax/core/numeric.mojo`). Both sides of every blend are always evaluated, so
both must be safe across the whole domain — clamp before `ln`. This is what
makes every tier-1 kernel GPU-launchable unmodified.

**Tier 2** (`Plain`-only, host): may loop to a tolerance or branch on data. No
GPU guarantee.

Three rules on the boundary: the tier is **declared** in the module docstring
and the function's own docstring, so a reader at a call site never audits a
body; **tier 1 never calls tier 2**; and where both make sense, both ship,
cross-referenced (a fixed-iteration `newton` and a converge-to-tolerance one
are siblings, not replacements). Adaptive-tolerance tier-1 variants are out of
scope, not missing. Every approximation documents its error bound, checked by
`pixi run accuracy`.

### Tensor layer

`numax/core/functional.mojo` drives a kernel across MAX's `TileTensor` — the same
type for CPU- and GPU-resident data — with one `gpu: Bool` compile-time
parameter rather than two functions. Primitives: `map` (unary/binary),
`reduce`, `reduce_block_gpu`, `reduce_rows`, `broadcast_op_rows`,
`reduce_axis`, `broadcast_op_axis`, and `map_threaded` (CPU cores via
`max.algorithm.elementwise`). `step`/`combine` are non-capturing functions
passed as compile-time parameters — required by
`DeviceContext.enqueue_function`, and kept the same shape on CPU so `map` has
one signature.

`map` and `reduce` each have two overloads under the same name, selected by
`where` clauses that are exact negations: a **static** one (comptime
`row_major[n]()`, flattens via `coalesce()`, GPU-capable) and a **runtime** one
(`row_major(Coord(n))`, flattens by constructing a rank-1 layout over the same
pointer, no GPU). There is deliberately **no second tensor type** — the
comptime/runtime distinction lives in the layout, where MAX put it.

`numax/core/tensor.mojo`'s `Tensor` owns a MAX `DeviceBuffer`, so the
`DeviceContext` passed to a factory (last argument, optional) decides host or
device memory; `.tile()` yields the `TileTensor`. Bulk element access goes
through `to_host`/`copy_from_host` — on CUDA `unsafe_ptr()` returns a device
pointer and a host read segfaults. `to_array`/`to_tensor` is the seam to the
`Array[T, n]` half of the library.

### Package layout and dependency direction

Subpackages mirror NumPy/SciPy names: `core`, `linalg`, `optimize`,
`integrate`, `interpolate`, `special`, `stats`, `fft`, `signal`, `io`,
`spatial`, `ndimage`, `cluster`.
`core` depends on nothing else in numax; every other subpackage depends on
`core`. The few cross-subpackage edges are deliberate: `stats` → `special`
(incomplete gamma/beta), `stats` → `linalg` (Cholesky and `matmul`, for
`Generator.multivariate_normal`), `integrate` → `special` (Legendre roots),
`optimize` (Newton) and `linalg` (the run-time-order LU `solve_bvp` factors
its collocation system with), `interpolate` → `linalg` (tridiagonal solve, the RBF system) and
`spatial` (`KDTree`, for the scattered-data interpolators), `cluster` → `spatial`
(`pdist`/`squareform` for `linkage`) and `stats` (`Generator`, for the random
k-means starts),
`optimize` → `linalg` (Cholesky, for the least-squares normal equations),
`linalg` → `fft` (`solve_circulant`, which is three transforms and a
division rather than an elimination), `signal` → `fft` (`fftconvolve`).

Each subpackage re-exports its public surface and `numax/__init__.mojo`
re-exports all of them, so `from numax import ...` is flat and
`from numax.linalg import ...` is one subsystem. A new public name goes in
three places: its module, its subpackage `__init__.mojo`, and (if it belongs to
the common surface) `numax/prelude.mojo`.

**One owning module per name, per tier.** Mojo 1.0 warns on
`importing 'x' from multiple modules is deprecated`, so a name with several
overloads is defined once and overloaded there. Within a tier, modules are
therefore per operation family and never per operation: `numax/linalg/` is
`blas`, `triangular`, `cholesky`, `lu`, `qr`, `basic`, `misc`, `panel` and a
private `common`, the shape `scipy.linalg` uses behind its flat namespace.

The two tiers share names, and one name is one function. `cholesky` over
`Tensor` lives in `linalg/cholesky.mojo`; the register-tier body lives in
the private `linalg/_array/cholesky.mojo`, and `linalg/cholesky.mojo`
carries a second `cholesky` overload over `Array[T, n * n]` that forwards
there. Overload resolution picks the tier from the argument, a caller of
one tier pays no compile time for the other, and `mojo doc` shows both
(probe T0, `findings.mdc`). So `numax`, `numax.prelude` and each
subpackage export one `solve` meaning both, and the register tier's own
names (`lu`, `qr`, `brentq`, `rk4`, ...) are exported from their
subpackage. A new register-tier routine goes in `_array/`; if it shares a
name with the `Tensor` tier, the forwarding overload goes beside the
`Tensor` definition, never in a second module, which would trip Mojo's
multiple-modules deprecation. Nothing imports an `_array` package from
outside numax.
Check `rg "def <name>" numax/` before adding a name that sounds generic.

**The root docstring and the README say the same thing.** `numax/__init__.mojo`
opens with the library's pitch — what numax is, the two axes, the subpackage
table — and the README says it again for a reader who never opens the source.
They are one claim in two places, so a change to either is incomplete until the
other matches: same framing, same emphasis, same list of subsystems. Reword the
README's positioning and the package docstring moves in the same commit. The
prose need not be identical (the README carries badges and install steps the
docstring has no use for), but a reader must not be able to find a capability,
a limit, or a headline claim in one and not the other. `recipe.yaml`'s `summary`
and `description` are the third copy, shipped as conda metadata — check them
whenever the pitch shifts.

**Name-collision policy.** `numax.prelude` deliberately omits every name that
shadows a Mojo builtin — `sum`, `prod`, `min`, `max`, `abs`, `all`, `any`,
`round`, `copysign` — because a module-level definition *replaces* the builtin
for the rest of the importing file rather than overloading it, so a star import
would silently break `min(1, 2)` in the caller's own code. Those stay one
qualified import away. The nine `scipy.stats` distribution namespaces are out
of the prelude too (`gamma`/`beta` would collide with the special functions).
`numax.ndimage` is out of the root and the prelude altogether: its
`convolve`/`correlate` are `numax.signal`'s names with a different meaning,
so it stays one qualified import away.
Keep this property when adding names.

## Mojo 1.0 constraints

- `fn` is a hard parse error. Everything is `def`.
- Kernel scalar parameters must be fixed-width (`Int32`, not `Int`) to satisfy
  `DevicePassable`.
- Generic SIMD-width parameters want `W: SIMDLength`, not `W: Int`.
- `DeviceBuffer`/`HostBuffer` parameters need an explicit `mut`.
- Conformers are built entirely from `SIMD` fields with no pointers or
  allocations, which is what lets all of them run inside a GPU kernel body.
  Keep it that way (`Compensated`'s `exp()` coefficients had to move from a
  runtime `float64` table to comptime `dtype`-native constants for this).
- `comptime` aliases are the idiom for pinning long generic spellings in tests
  and examples.

## Git flow

**Atomic commit.** A commit is atomic: the code change, its tests, and
the docstring/doc updates that describe it, and nothing else. Unrelated
cleanups found along the way are their own commit.

**Trailer.** Exactly one, and only the Claude agent as co-author — the user is
the author, not a co-author, and there is no "Generated with" line:

```
Co-Authored-By: Claude <noreply@anthropic.com>
```

**Message shape** (follow `git log`): subject is an imperative sentence in
plain prose — no Conventional Commits prefix, no scope, no trailing period.
The body states the problem first (what the old shape forced a caller to do),
then the change, then what deliberately stays; a shortcut with a known ceiling
names the ceiling and the upgrade path, as the commit body does, not only the
code comment.

**Per-feature gate, before the commit exists:**

1. Adequate tests for the new behavior — they assert the specific claim the
   commit message makes, not just that the code runs. Where a convenience
   wraps an existing primitive, a test asserts the two spellings agree.
2. No regression: full `pixi run tests` green (new suite wired into the
   aggregate), `pixi run examples-cpu`, `pixi run accuracy`, `mojo doc -I .`,
   `pixi run compile-fail-check` and `pixi run -e dev format-check` clean.
   A feature is not done until the whole gate passes, not just its own
   suite.
3. Anything touching a device path: `pixi run tests-gpu` and `pixi run
   examples` green on a real accelerator, and a `tests/gpu/` test for any
   routine that gains a `gpu=True` path.

## Releasing

A release is a tag plus a GitHub release body. There is no `CHANGELOG.md` and
none is planned: the release body is the record.

**Version lives in three files and they move together.** `pixi.toml`'s
`[workspace]` and `[package]` blocks and `recipe.yaml`'s `context.version` all
carry the same string. The tag is that string with a `v` prefix — `0.1.0`
ships as `v0.1.0`, never `v0.1`, so a consumer's `tag = "v0.1.0"` and the
package version it resolves to read the same.

**Order matters, because the tag triggers publishing and freezes a tree.** The
README and quickstart install blocks name the version range a consumer depends
on, so they have to match the version about to be released *before* that tag is
cut. The sequence:

1. Sync the three version strings (`pixi.toml` `[workspace]`/`[package]` and
   `recipe.yaml`); update the README and `docs/quickstart.md` install blocks
   when bumping minor/major; commit and push.
2. Wait for CI to pass on that commit. Green CI is the precondition for the
   tag, not something checked afterwards.
3. `git tag vX.Y.Z && git push origin vX.Y.Z`. Pushing a `v*` tag triggers
   `.github/workflows/publish.yml`, which verifies the tag matches
   `recipe.yaml`, runs `pixi run tests` on `ubuntu-22.04` and `macos-15`, and
   publishes to `https://prefix.dev/mojo-forge` via trusted publishing.
4. Prove the documented install resolves before announcing it: create a
   throwaway project depending on `numax` from `mojo-forge`, run `pixi install`,
   and run one program that imports numax against it.
5. Write the release notes, run them through `/humanizer` before publishing,
   then `gh release create`.

**If CI fails after the tag exists**, delete the tag locally and on the remote
(`git tag -d` and `git push --delete origin`), fix forward on `main`, and
re-cut the tag once CI is green again. Never publish a release pointing at a
tag whose CI did not pass.

## Performance and accuracy claims

CPU and GPU numbers are never mixed into one comparison; every row in
`docs/performance.md` and the README compares implementations on the same
processor. If you change a number, re-measure — don't extrapolate.
