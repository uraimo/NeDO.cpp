# Verifying performance changes

Cloth simulation is chaotic: a 1-ULP rounding difference in a single shader or a subtle change in pair ordering can cascade into millimetres of fold drift hundreds of substeps later. Likewise, a single benchmark run can be skewed by 30–60% by GPU thermal throttling, Low Power Mode, or background load.

Use this checklist whenever evaluating a GPU, shader, or CPU optimization in `NeDO.cpp`.

## 1. Build cleanly and run the full test suite

Configure a **Release** build with GPU tests enabled, confirm zero compiler warnings (`-Wall -Wextra`), and run every CTest target plus `--probe`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNEDO_GPU_TESTS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/nedo --probe
```

`gpu_scenes` checks determinism, checkpoints `05`/`08`, `direct`/`cached` collision backends, `global`/`layer`/`component` scaling, animated skin, surface attachments, analytic primitives, moving pins, sliding trimesh friction, `--fp32`, `--no-determinism`, and deterministic force-accumulator overflow detection.

## 2. Build an isolated baseline binary from `main`

To compare against `main` without switching branches or re-downloading Dawn, create a detached temporary worktree pointing at `main` and reuse `build/deps` via `-DSDK`:

```sh
git worktree add --detach /tmp/nedo-main main
cmake -S /tmp/nedo-main -B /tmp/nedo-main-build \
  -DCMAKE_BUILD_TYPE=Release -DSDK="$(pwd)/build/deps"
cmake --build /tmp/nedo-main-build --parallel
```

Use `BASE=/tmp/nedo-main-build/nedo` and `CAND=./build/nedo` for the checks below, and remove the worktree afterward with `git worktree remove /tmp/nedo-main`.

## 3. Run a cross-branch exactness matrix

For byte-identical optimizations, freeze baselines with `BASE` and replay with `CAND` using [`regression.cmake`](regression.cmake) and `-DEXACT=ON`. Check three things on every case:

1. **`web-dat.f32` SHA-256** (`regression.cmake -DEXACT=ON` fails on any single-bit change).
2. **`last.obj`** (`cmp -s baseline/bake/last.obj candidate/bake/last.obj`).
3. **`--analyze` quality report** (`report.json` `.quality` matches `.baseline.quality`).

Example for one case:

```sh
cmake -DNEDO="$BASE" -DINPUT=examples/sleeve.json -DOUTPUT=/tmp/check/sleeve-base -DCHECKPOINT=05 -P regression.cmake
cmake -DNEDO="$CAND" -DBASELINE=/tmp/check/sleeve-base -DOUTPUT=/tmp/check/sleeve-cand -DEXACT=ON -P regression.cmake
cmp -s /tmp/check/sleeve-base/bake/last.obj /tmp/check/sleeve-cand/bake/last.obj
```

Cover all major solver paths, not just one scene:

| Path exercised | Scene / options |
| --- | --- |
| Default FP16 deterministic + both checkpoints | `--example` (`05`, `08`) and a multi-layer walk packet (`05`, `08`) |
| FP32 inference (`nnEncode`/`nnUpdate`) | `--example`, `examples/sleeve.json`, `examples/contacts.json`, and full walk with `-DFP32=ON` |
| Animated skin (`membrane` & `laplacian`), attachments, `bodyStiffness > 0` | `examples/sleeve.json` (`05`, `08`, `FP32`), plus a copy with `regularization: "laplacian"` and `scaleScope: "global"` |
| Analytic shapes, `surfaceContacts`, non-compacted `datPinSweep`, `component` pooling | `examples/contacts.json` (`direct` and `cached`, `05`, `08`, `FP32`) |
| External forces, collision masks, forced hash refresh | `examples/gust.json` and a copy with `"reuseContacts": false` |
| Closed & open moving trimesh (`parity_sign`, `prevTri` cache, barycentric friction) | Moving closed solid trimesh (`direct` and `cached`) and sliding open triangle floor |
| Multi-layer moving pins (`pinOnly` compacted `datPinSweep`, `filterRings: 1`) | Two-layer pinned cloth scene and full multi-layer walk packet |
| Cached collision bounds & BVH refit | `contacts.json` and full walk packet with `"collisionBackend": "cached"` |

## 4. Verify optional GPU feature fallbacks

Some optimizations activate conditionally at runtime based on Dawn adapter capabilities (for example, `ChromiumExperimentalSubgroupMatrix` `8×8×8` FP16 requires subgroup size 32, and fused `vertex_gather_reduce` requires `Subgroups` and `maxStorageBuffersPerShaderStage >= 10`).

Whenever you add or modify an optional fast path or shared shader:

1. In a temporary copy of the candidate tree, force the capability flags off in `probe()` (`hasSubgroups = false; hasSubgroupMatrixF16 = false; maxStorageBuffers = 8;`).
2. Build with `-DNEDO_GPU_TESTS=ON` and verify `ctest --test-dir ... --output-on-failure` passes `7/7`.
3. Replay at least one full multi-layer walk against `main` with `regression.cmake -DEXACT=ON`.

This guarantees Linux Vulkan adapters and GPUs without those extensions keep compiling, passing tests, and matching baseline outputs.

## 5. Check `--no-determinism` stability and physics quality

Floating-point accumulation is intentionally non-deterministic, so `cmp` is not expected to match. Instead:

1. Run [`benchmark.cmake`](benchmark.cmake) on representative scenes (`examples/sleeve.json`, `examples/contacts.json`):

   ```sh
   cmake -DNEDO="$CAND" -DINPUT=examples/sleeve.json -DOUTPUT=/tmp/check/bench-sleeve -P benchmark.cmake
   cmake -DNEDO="$CAND" -DINPUT=examples/contacts.json -DOUTPUT=/tmp/check/bench-contacts -P benchmark.cmake
   ```

   Confirm `deterministic-1 vs deterministic-2` is `0.0 mm` and `floating` runs complete without errors.

2. On a full walk packet, run `--no-determinism` followed by `--analyze` and check `maxPenetrationMM`, `crossings` (`self`, `betweenLayers`, `obstacles`), `strainPct` p99, `jitterMM` p99, and `pinMaxMM`:

   ```sh
   "$CAND" path/to/packet /tmp/check/walk-nondet --checkpoint 05 --no-determinism
   "$CAND" --analyze path/to/packet /tmp/check/walk-nondet
   ```

## 6. Measure performance with symmetric interleaved (`ABBA`) runs

Never compare a run taken on a hot or battery-powered laptop against an earlier cool baseline. Before timing:

- Plug in AC power, disable Low Power Mode (`pmset -g` on macOS should report `lowpowermode 0`), and keep other GPU workloads idle.
- Run a **symmetric interleaved sequence** — `main`, `candidate`, `candidate`, `main` (`ABBA`) — on the exact same input and checkpoint.
- Record **full-command wall time** (launch to exit), simulation **`seconds`**, **`setup`**, **`firstFrame`**, and **`web-dat.f32` SHA-256** on every run.
- Check consistency: `main_1` and `main_2` should agree within ~1–2%, and `cand_1` and `cand_2` should agree within ~1–2%. Larger drift indicates thermal throttling or background GPU contention; let the machine cool and re-run.

## 7. Evaluating intentional non-byte-identical optimizations

If an experiment intentionally changes numerical rounding or solver parameters (so `web-dat.f32` differs from `main`):

1. Quantify displacement with `--compare baseline candidate --threshold-mm 10 --threshold-mm 50 --threshold-mm 100`.
2. Compare physical quality side by side using `--analyze` on both bakes — check `maxPenetrationMM`, `crossings` (`self`, `betweenLayers`, `obstacles`, `framesAffected`), per-layer `strainPct` p99, and `jitterMM` p99.
3. Inspect `last.obj` or exported `rollout.npz` / `pc2` visually before accepting any quality trade-off.
