# NeDO.cpp

**High-performance native cloth simulation from the terminal with C++20 and Dawn.** Built to make [NeDO](https://github.com/zhojyu/nedo) fast and practical without CUDA, Python, or a browser — running natively on macOS (Metal) and Linux (Vulkan), while keeping deterministic mode byte-identical across optimizations.

On the 282-frame P85 walk (Apple M1 Pro, Metal, FP16 deterministic), `NeDO.cpp 0.8.0` completes the full bake in **`41.59 s` wall** — **[5.23× faster](#performance-on-the-p85-walk)** than NeDO Web Sim 0.7.0 (`217.55 s`, saving `175.96 s`) and **`1.43×` faster** than `NeDO.cpp 0.7.1` (`59.27 s`) with **`0.0 mm` position drift** (identical `web-dat.f32` SHA-256).

![Three frames of the simulated swatch swinging down from two fixed corners](swatch.svg)

*The built-in example on Metal with checkpoint `05`. The grid shows every second row and column of the simulated mesh. Orange dots mark the two pins.*

[Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) uses a learned optimizer in a physics simulation. The mesh, material, gravity and contacts determine the forces. A small neural network helps update the vertex positions over successive solver iterations. Changing the checkpoint can change how a fold settles, even with identical inputs.

The primary goal of this native port is **maximum simulation throughput without sacrificing accuracy or portability**. Starting from GPU kernels adapted from [NeDO Web Sim 0.7.0](https://www.npmjs.com/package/nedo-web-sim/v/0.7.0), `NeDO.cpp` moves mesh preparation, collision geometry, GPU dispatch and file I/O into C++20 and optimizes the WGSL compute pipeline for Dawn (Metal / Vulkan) — including hardware subgroup-matrix FP16 GNN execution, fused subgroup gradient reduction, temporal-coherence BVH queries, contact early-outs, and pin-pair compaction, with automatic fallbacks on GPUs without optional Dawn extensions. Both checkpoints and all shaders are embedded into a single standalone executable.

## Running a job

Version **0.8.0** substantially accelerates GPU inference, gradient reduction, and collision queries while keeping existing scene files, commands, defaults, and deterministic outputs unchanged. Use the same input, executable, adapter, precision and checkpoint when testing repeatability.

| Goal | Command or input |
| --- | --- |
| Check the installation | `nedo --help`, `nedo --self-test` for CPU checks, `nedo --probe` for GPU availability |
| Make a sample | `nedo --write-example INPUT` creates an editable packet. `nedo --example OUTPUT` bakes the same swatch directly |
| Check a scene without a GPU | `nedo --validate INPUT` prints counts. `nedo --parameters INPUT` prints resolved settings as JSON |
| Bake motion | `nedo INPUT OUTPUT [--checkpoint 05\|08] [--fp32] [--no-determinism]` |
| Check motion and contacts | `nedo --analyze INPUT OUTPUT [--per-frame]` measures strain, jitter, crossings and penetration |
| Quantify changes | `nedo --compare OUTPUT_A OUTPUT_B [--per-frame]` reports 3D vertex distances in millimetres |
| Export | `nedo --export INPUT OUTPUT NEW_DIRECTORY` writes an upstream rollout. Append `--format obj` or `--format pc2` for mesh playback |
| Test a later build | [Save and replay a benchmark](#save-and-replay-a-benchmark) with frozen inputs and a full reference bake |

Use `./build/nedo` for an uninstalled build. **INPUT** is a single `nedo.scene/1` JSON file or the directory holding `walk.json` and `walk.bin`. It can also be `--example` for parameters, analysis and export. Supply triangulated meshes with stable vertex order. NeDO.cpp does not rig characters, generate sewing patterns, import arbitrary OBJ/FBX files or render video.

After the [build](#build), this complete job exercises a yielding body, an attached cloth patch, collision checks and export. Use new output directory names on each run.

```sh
./build/nedo --parameters examples/sleeve.json
./build/nedo examples/sleeve.json sleeve-run --checkpoint 05 > sleeve-summary.json
./build/nedo --analyze examples/sleeve.json sleeve-run --per-frame > sleeve-quality.json
./build/nedo --export examples/sleeve.json sleeve-run sleeve-cache --format pc2
```

**Automation.** Check the exit code before reading files. Success is 0. A failed analysis or comparison limit returns 3 and still writes JSON. Other nonzero codes indicate errors. GPU progress goes to stderr. Keep the input with the bake. For provenance read `version`, `adapter`, `checkpoint`, `sha` (weight digest), `precision`, `deterministic`, `seconds` and `parameters` from `web-dat.json`. The parameters report summarizes the resolved simulation settings. It omits geometry and individual constraint and motion tracks.

[Input and parameter reference](#input-and-parameter-reference) · [Performance](#performance-on-the-p85-walk) · [Verification](VERIFICATION.md) · [Check cloth quality](#check-cloth-quality) · [Compare animations](#compare-animations) · [Export](#export-animation) · [Troubleshooting](#scope-and-troubleshooting)

## Build

Use a C++20 compiler and CMake 3.24 or newer. Run the commands from the directory containing this README.

| Platform | Build tools | Simulation |
| --- | --- | --- |
| macOS | Xcode Command Line Tools and CMake | Metal, tested on Apple M1 Pro |
| Linux x86-64 | GCC or Clang, CMake and Make, targeting Ubuntu 24.04 | Vulkan loader and a compatible GPU driver |

Simulation needs a GPU accessible to Dawn. Run `--probe` to check the selected adapter and available inference precision. You can build, test, validate inputs and compare existing runs without GPU access.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/nedo --probe
```

The first configure downloads a [pinned Dawn release](https://github.com/google/dawn/releases/tag/v20261223.164059) and [nlohmann/json](https://github.com/nlohmann/json/tree/v3.12.0). CMake verifies their SHA-256 digests and caches them in `build/deps`. For an offline build, copy that directory from a build for the same platform and pass `-DSDK=/absolute/path/to/deps` at configure time.

To install locally, run `cmake --install build --prefix "$HOME/.local"`. The command will be at `~/.local/bin/nedo`.

## First simulation

NeDO.cpp runs **deterministically by default** with checkpoint `05`. Use [`--no-determinism`](#repeat-a-simulation) for floating-point accumulation.

```sh
./build/nedo --example drape
```

Open **`drape/last.obj`** in a mesh viewer. A 33 × 25 grid hangs from two pinned corners. Its free edge swings down and settles under gravity. The bake contains 61 frames including the initial pose, at 30 Hz. Expect 825 vertices, 360 substeps and zero pin displacement.

Every output path must be **a new directory** with an existing parent. Progress goes to standard error. The JSON summary goes to standard output and is saved alongside the mesh.

## Compare the two models

The [upstream checkpoints](https://github.com/zhojyu/nedo/tree/main/checkpoints) are bundled as FP16 and FP32 NEDW files from Web Sim. Select `05` for **2026-12-05**, the Web Sim default, or `08` for **2026-12-08**. The default here is `05`. The selection changes only the weights. This port does not track every change to the original Python solver.

```sh
./build/nedo --write-example swatch
./build/nedo --validate swatch
./build/nedo swatch run-05 --checkpoint 05
./build/nedo swatch run-08 --checkpoint 08
./build/nedo --compare run-05 run-08
```

The comparison measures the 3D distance between corresponding vertices in millimetres, excluding the shared starting pose. For the swatch, that gives 49,500 samples. `rmsMM` summarizes overall displacement, `p95MM` and `p99MM` show the upper tail, and `maxMM` is the largest separation.

`peak` locates the first maximum by zero-based frame and global vertex. When layer counts are available it also gives the layer name and local vertex index. Identical runs return `"peak": null`. A large separation compares two bakes at the same instant. Check the neighbouring frames and the mesh surface separately to assess motion and clipping.

For a useful baseline, run the **same** checkpoint twice into different directories and compare those outputs too. Distance alone cannot tell you which simulation is more physically accurate.

### Inference precision

By default, the encoder and graph update use FP16 when available. `--fp32` uses the full-precision weights and FP32 arithmetic throughout inference. This doubles the storage for the network’s intermediate vertex features and can change both runtime and folds. The physics kernels and saved positions use FP32 in both cases. Read `precision` (`f16` or `f32`) and `sha` in `web-dat.json` to confirm which weights ran. If the adapter only supports FP32, adding `--fp32` leaves inference unchanged.

Precision and accumulation are independent. For instance, `nedo --example full --checkpoint 08 --fp32 --no-determinism` selects the December 8 FP32 weights with floating-point accumulation.

## Repeat a simulation

To verify repeatability, bake the same scene twice and compare the position files.

```sh
./build/nedo examples/sleeve.json take-a
./build/nedo examples/sleeve.json take-b --checkpoint 05
./build/nedo --compare take-a take-b
cmp take-a/web-dat.f32 take-b/web-dat.f32
```

Use **`--no-determinism`** to allow unordered floating-point accumulation. Repeated bakes in this mode can produce different folds. For example, to compare both modes on an existing packed scene, run

```sh
./build/nedo my-scene my-bake
./build/nedo my-scene floating --no-determinism
./build/nedo --compare my-bake floating
```

Both modes accept JSON scenes, packed directories and `--example`. They preserve the selected checkpoint, time steps and collision settings. Check the `deterministic` field in `web-dat.json` to see which mode ran.

### What changes

When many GPU threads push on the same vertex, the order in which their contributions arrive can change floating-point rounding. After hundreds of steps, a small difference can change which way a fold swings. Deterministic mode makes two changes.

1. It rounds self-contact, contact between simulated meshes, spring, stitch and animated-body smoothing forces to multiples of 1/65,536 of a force unit. It sums positive and negative contributions separately as integers, then combines them with the rounded base force on each affected axis. If either integer accumulator overflows, the bake fails before writing results.
2. It gives the neural network's partial sums separate storage and adds them in a fixed order. With component scaling this uses one slot per vertex, so large meshes can require more GPU memory.

In deterministic mode, expect identical **position streams** when repeating a bake with the same executable, GPU, driver, input and options. A matching pair reports `maxMM` of zero and `peak` of `null`. The timing fields in the JSON report will still vary. Different machines, drivers, builds or collision settings can produce different motion. Preserve the original stream if you need exact playback across systems.

Rounding can move a fold relative to a previous bake. Repeatability alone says little about physical accuracy. Check the motion and contact quality before replacing an approved bake.

## Performance on the P85 walk

| Implementation | Total wall time (282 frames) | Simulation loop (`seconds`) | Speedup vs Web Sim | Speedup vs `0.7.1` |
| --- | ---: | ---: | ---: | ---: |
| **NeDO.cpp 0.8.0** · deterministic Release | **41.59 s** | **41.21 s** | **5.23×** | **1.43×** |
| NeDO.cpp 0.7.1 · deterministic Release | 59.27 s | 58.91 s | 3.67× | 1.00× |
| [NeDO Web Sim 0.7.0](https://www.npmjs.com/package/nedo-web-sim/v/0.7.0) · Node.js | 217.55 s | 216.66 s | 1.00× | — |

`NeDO.cpp 0.8.0` finishes the 282-frame walk **5.23× as fast** as Web Sim (saving **175.96 seconds**) and **1.43× as fast** as `0.7.1` (saving **17.68 seconds**, **6.82 frame intervals/s**), while reproducing the `0.7.0` / `0.7.1` reference positions **byte for byte** (`0.0 mm` max difference across all 3,173,333 vertex-frame samples, SHA-256 `8cdd41d23c9e1e0e418ace8967e875cb4f26f6eb46aee2d74755beee6b9c1fb1`).

All native timings above are the mean of a symmetric interleaved `ABBA` run (`0.7.1`: `59.26 s` / `59.27 s` wall; `0.8.0`: `41.70 s` / `41.47 s` wall) on the same private P85 packet and December 5 FP16 weights on an Apple M1 Pro with Metal (macOS 15.8.4, AC power, Low Power Mode off). The walk has 13,614 simulated vertices across four visible layers and two interlinings, with nine substeps of eight solver iterations per frame interval. Web Sim ran offline on the same machine with Node.js 26.15.1 and Dawn via `webgpu@0.6.2`.

### What drives the speedup

- **Subgroup-matrix FP16 GNN** ([nnFastF16.wgsl](shaders/nnFastF16.wgsl)): Uses Dawn's `chromium_experimental_subgroup_matrix` (`8×8×8` FP16 hardware matrix units, lowered to `simdgroup_half8x8` on Apple Silicon) with a 2-stage zero-intermediate-DRAM layout keeping normalized activations in workgroup memory (`≤ 16 KiB`) and FP32 residuals in registers. Automatically falls back to `nnEncodeF16`/`nnUpdateF16` when unsupported.
- **Fused deterministic gather + peak reduction** ([vertexGatherReduce.wgsl](shaders/vertexGatherReduce.wgsl)): Merges `gather_corner_grad_pair` and `nn_reduce_peak` using WebGPU `subgroups` and packed CSR indices (10 storage buffers, with automatic 2-pass fallback on 8-buffer GPUs).
- **Collision & broadphase optimizations**: Temporal-coherence `prevTri` seeding and AABB/parity early-outs in [bvhTrimesh.wgsl](shaders/bvhTrimesh.wgsl), plane-slab/skew-line and unused-animated-body early-outs in [energyContactVt.wgsl](shaders/energyContactVt.wgsl) / [energyContactEe.wgsl](shaders/energyContactEe.wgsl), 4-lane parallel spatial-hash queries, and pin-pair compaction for DAT pin sweeps.
- **Unclamped shader indexing**: Dawn's `disable_robustness` toggle avoids per-element bounds clamping in inner GNN/BVH/hash loops where shaders already enforce explicit bounds.

On other modes of the same 282-frame P85 walk (all verified byte-identical against `0.7.1`):

| Mode | `0.7.1` (`seconds`) | `0.8.0` (`seconds`) | Speedup | Exact vs `0.7.1` |
| --- | ---: | ---: | ---: | --- |
| Checkpoint `05`, FP16, `direct` | 59.02 s | **41.47 s** | **1.42×** | `0.0000 mm` |
| Checkpoint `08`, FP16, `direct` | 59.37 s | **41.28 s** | **1.44×** | `0.0000 mm` |
| Checkpoint `05`, FP16, `cached` | 59.43 s | **42.19 s** | **1.41×** | `0.0000 mm` |
| Checkpoint `05`, `--fp32`, `direct` | 83.45 s | **74.40 s** | **1.12×** | `0.0000 mm` |
| Fallback GPU path (no subgroup matrix / 8 storage buffers) | 59.02 s | **50.63 s** | **1.17×** | `0.0000 mm` |

<details>
<summary>Earlier simulation-only benchmarks</summary>

These earlier runs included GPU readback and excluded setup and file I/O. Frame zero is the supplied pose. Throughput is 281 intervals divided by the median time.

| Implementation | Run 1 | Run 2 | Run 3 | Median | Frame intervals/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| NeDO.cpp 0.7.1 · `8f53006` (earlier single run) | 61.65 s | — | — | **61.65 s** | 4.56 |
| NeDO.cpp · `40e126b` | 65.03 s | 62.83 s | 65.40 s | **65.03 s** | 4.32 |
| NeDO.cpp · `42e253b` | 69.61 s | 69.32 s | 70.65 s | **69.61 s** | 4.04 |
| NeDO.cpp 0.7.0 · Release, deterministic | 79.35 s | 77.36 s | 77.31 s | **77.36 s** | 3.63 |
| [NeDO Web Sim 0.7.0](https://www.npmjs.com/package/nedo-web-sim/v/0.7.0) · Node.js | 216.01 s | 215.96 s | 220.63 s | **216.01 s** | 1.30 |

We alternated `42e253b` and `40e126b` in three pairs. The 0.7.0 and Web Sim rows come from earlier runs on the same machine. All native runs used deterministic Release builds.

- **Motion.** The solvers handle moving-surface friction differently. Across the three Web Sim runs, vertex distances from the native bake measured 8.39–8.43 mm RMS, with peaks of 188.0–191.5 mm at the skirt on frame 54.

</details>

### Benchmark your own scene

Run the [benchmark script](benchmark.cmake) from the source directory. Use a fresh output directory and keep other GPU work idle.

```sh
cmake -DINPUT=examples/sleeve.json -DOUTPUT=trial -P benchmark.cmake
```

Replace `examples/sleeve.json` with a scene file or a packet directory. Optional settings include `-DCHECKPOINT=08` and `-DNEDO=/path/to/nedo`. The script runs floating-point accumulation first and last, with two deterministic bakes in between. It retains all four bakes and writes timings, stream hashes and pairwise distances to `trial/comparison.json`. It returns an error if the two deterministic streams differ. Compare the distances between modes with the variation between the two `floating` runs. Check `peak` to locate the largest difference for visual inspection.

### Save and replay a benchmark

Use [regression.cmake](regression.cmake) to keep a fixed input and reference positions across versions. Run from the repository root. The first command saves a reference from the current build. After changing or rebuilding the executable, run the second with a new output name.

```sh
cmake -DINPUT=examples/sleeve.json -DOUTPUT=benchmarks/local/sleeve-base -P regression.cmake
cmake -DBASELINE=benchmarks/local/sleeve-base -DOUTPUT=benchmarks/local/sleeve-next -P regression.cmake
```

Omit `INPUT` to freeze the generated swatch or pass a packet directory for a full walk. Capture uses deterministic mode, checkpoint `05` and automatic precision. Set `-DCHECKPOINT=08` or `-DFP32=ON` at capture time. Replay checks input and position hashes, uses the saved scene and requests the same checkpoint and precision. Choose a candidate executable with `-DNEDO=/path/to/nedo`. Read warnings about changes in GPU, weights or precision before attributing differences to code.

Each directory contains a private copy of the input, a complete `bake/` and `report.json`. Keep the whole directory. `benchmarks/local/` is ignored by Git. Back up important references separately.

- Compare `run.seconds` with `baseline.run.seconds` on the same idle GPU. These are single samples. Repeat with fresh output directories for timing claims.
- Inspect `identical`, `comparison.rmsMM`, `comparison.maxMM`, `comparison.peak`, per-layer distances and counts above 10, 50 and 100 mm. Compare `quality` with `baseline.quality` for crossings, penetration, strain and jitter. A different fold can be physically valid.
- Add `-DEXACT=ON` to make any change in the position stream fail after saving the report. Use this for unchanged physics on the same hardware. For intentional solver changes, review the metrics and save a new baseline only after accepting the result.

For the full multi-scene, fallback-path, and interleaved `ABBA` timing protocol used to validate performance optimizations, see [VERIFICATION.md](VERIFICATION.md).

## Bake your own animation

Start with a [single JSON scene](SCENES.md). In [sleeve.json](examples/sleeve.json), two cloth vertices follow a moving, deformable surface. In [contacts.json](examples/contacts.json), five separate cloth patches fall onto five different shapes.

```sh
./build/nedo --validate examples/sleeve.json
./build/nedo examples/sleeve.json sleeve --checkpoint 05
./build/nedo examples/contacts.json contacts
```

Existing [`walk.json` and `walk.bin` packets](FORMAT.md) still work. Pass the directory containing both files. Use `--write-example` to generate one.

```sh
./build/nedo --validate my-scene
./build/nedo my-scene my-bake --checkpoint 08 > summary.json
```

| Output | Contents |
| --- | --- |
| `last.obj` | Final positions and triangles, with one object per visible simulated mesh |
| `web-dat.f32` | All frames of little-endian float32 XYZ positions in metres, ordered by frame, layer and vertex |
| `web-dat.json` | Layer names and counts, adapter, checkpoint date and digest, timings and diagnostics |

`seconds` measures the simulation loop including per-frame GPU readback. `setup` measures device and compute initialization. Input parsing, topology preparation and output writes are outside both timers. `firstFrame` is included in `seconds`. A contact overflow or nonfinite simulation result fails the command.

## Input and parameter reference

Set physical values in the input JSON. There is no separate command-line override or YAML loader. Omit a setting to use its default. Unknown metadata can be ignored, so check the spelling and inspect `--parameters` before an expensive run. That command validates the input, resolves defaults and prints the same object saved under `parameters` by a bake. Keep the original scene for editing.

### A complete cloth scene

Save this as `cloth.json` and run `./build/nedo cloth.json cloth-run`. Positions use metres, Y points up by default and indices start at zero. Two pinned corners support a 10 cm square. The plane lies 8 cm below the initial cloth.

```json
{
  "format": "nedo.scene/1",
  "frames": 31,
  "meshes": [{
    "name": "cloth", "type": "cloth",
    "positions": [[0,0.08,0],[0.1,0.08,0],[0,0.08,0.1],[0.1,0.08,0.1]],
    "triangles": [[0,2,1],[1,2,3]],
    "pins": [0,1],
    "material": {"friction": 0.5, "clothFriction": 0.38, "edgeKe": 0.001}
  }],
  "colliders": [{"type":"plane","normal":[0,1,0],"friction":0.3}]
}
```

Each `meshes` entry needs a unique `name`, a `type`, XYZ `positions` for frame zero and local index triples in `triangles`. Use a consistent winding with no isolated vertices or degenerate faces. Optional `targets` supplies one complete position array per **subsequent** frame, exactly `frames - 1` entries. Omit it for stationary targets. Free vertices still respond to physics.

### Timing and material

| Top-level field | Default and accepted values | Upstream relationship |
| --- | --- | --- |
| `frames` | Required integer 2–10000, including frame zero | Duration is `(frames - 1) / fps` seconds |
| `fps`, `substeps` | 30 Hz (1–1000), 10 substeps per interval (integer 1–100) | `physics.dt = 1 / (fps × substeps)`. The defaults give 1/300 s |
| `iterations` | 30 learned updates per substep (integer 1–100) | `solver.iterations` |
| `gravity` | `[0,-9.81,0]` m/s², one XYZ vector or one per frame including frame zero | Extends scalar `physics.gravity` to a vector track |
| `bodyRadius`, `clothRadius` | 0.002 m each, positive and smaller than `queryRadius` | `physics.body_contact_radius`, `physics.cloth_contact_radius` |

For each cloth mesh, put the following keys in `material`. The index column also gives the zero-based order of material values in a binary packet. Use finite numbers, positive density and nonnegative coefficients.

| Index | Field | Scene default | Effect | Upstream field |
| ---: | --- | ---: | --- | --- |
| 0 | `density` | 0.2 | Surface mass in kg/m² | `material.density` |
| 1 | `triKe` | 10 | In-plane shear and stretch stiffness in N/m | `material.tri_ke` |
| 2 | `triKa` | 20 | Resistance to area change in N/m | `material.tri_ka` |
| 3 | `edgeKe` | 0.001 | Bending stiffness. Increase to resist tight folds | `material.edge_ke` |
| 4 | `friction` | 0.6 | Grip against bodies and obstacles | `material.friction` |
| 5 | `strainDamping` | 0 | Resists rapid in-plane deformation, in seconds | Port extension |
| 6 | `clothFriction` | follows `friction` | Grip within cloth and between cloth layers | `material.cloth_friction` |
| 7 | `dampingRate` | 0 | Velocity damping in inverse seconds | `physics.damping_rate`, per mesh here |

**For a garment that catches on a walking leg**, inspect the cloth and obstacle `friction` values. NeDO.cpp uses the smaller coefficient. If the garment is 0.5 and the body is 1, the effective value is 0.5. Setting the body to 0.24 caps friction for every garment touching it. To change only the skirt, edit its material instead. Specify `clothFriction` explicitly to keep cloth-to-cloth grip fixed. Friction includes movement of the triangle under the cloth, as in [upstream body contact](https://github.com/zhojyu/nedo/blob/c9134bfb432291fb196ecbac6e19c8f402718c62/nedo/energy/kernels.py#L93-L113). A lower coefficient lets the fabric slip more. It does not change how surface motion is measured.

### Contact and solver settings

Place these keys beside `frames` in either input format. The upstream columns refer to the original [configuration classes](https://github.com/zhojyu/nedo/blob/c9134bfb432291fb196ecbac6e19c8f402718c62/nedo/config.py), [base configuration](https://github.com/zhojyu/nedo/blob/c9134bfb432291fb196ecbac6e19c8f402718c62/config.yaml) and [two-layer example](https://github.com/zhojyu/nedo/blob/c9134bfb432291fb196ecbac6e19c8f402718c62/examples/configs/two-layers.yaml). Names here use camel case. The Python configuration uses snake case.

NeDO.cpp selects the **layered defaults** for any stitches or more than one visible cloth mesh. Animated bodies do not count as garments. Each explicit setting overrides only its own default.

| Field | Default | What to set and why | Upstream key |
| --- | --- | --- | --- |
| `bodyContactStiffness` | 1000, layered 2000 | Nonnegative. Strength of the normal response to bodies and obstacles | `physics.body_contact_stiffness` |
| `clothContactStiffness` | 1000 | Nonnegative. Strength of contact within and between cloth layers | `physics.cloth_contact_stiffness` |
| `frictionEps` | 0.01 | Positive smoothing speed in m/s. Friction transitions to full sliding over `frictionEps × dt` metres | `physics.friction_eps` |
| `queryRadius` | 0.020 m, layered 0.008 m if both radii are below 0.008 m | Must exceed both contact radii. Wider searches find more candidate pairs and increase work | `solver.query_radius` |
| `filterRings` | 2, layered 1 | 1 excludes incident faces and edges including seams. 2 also excludes direct neighbours | `solver.filter_rings` |
| `edgeEps` | 0.00001 | Nonnegative squared length threshold in m² for treating very short edges as points | `solver.edge_eps` |
| `datGamma` | 0.85 | Strictly between 0 and 1. Smaller values shorten allowed motion during collision projection. The displacement budget is `0.5 × datGamma × queryRadius` | `solver.dat_gamma` |
| `reuseContacts` | true | Set false to refresh candidate pairs at every substep. The default refreshes when needed. Moving triangle surfaces are sampled every substep either way | `solver.reuse_contacts` |
| `vtBufferSize`, `eeBufferSize` | 262144, 655360 | Maximum vertex–triangle and edge–edge pairs, respectively. Integers 1–4194240 each. Increase the named capacity on overflow. These limits allocate storage for pairs | `solver.vt_buffer_size`, `solver.ee_buffer_size` with native capacity limits |
| `initialization` | `adaptive` | Prediction mode. Also accepts `inertial` or `gravity` | `solver.initialization` |
| `scaleScope` | `global` | One neural scaling group for the scene. `component` groups triangle-connected vertices. `layer` gives each mesh its own group | `solver.scale_scope`, with `layer` added here |
| `collisionBackend` | `direct` | Compute bounds on demand. `cached` stores shared bounds and refits triangle hierarchies. Benchmark both for large meshes | Native choices. Upstream CUDA backend names are unsupported |

The solver always uses collision projection (DAT), with up to eight prediction passes. Zero contact stiffness removes that penalty force. Projection and collision filtering are separate. Use masks to exclude an object. CUDA graphs, CUDA memory reserves, training parameters and network architecture are outside the native solver. The checkpoint fixes the network. Dawn selects Metal or Vulkan. No device tuning is required.

### Meshes, constraints and loads

| Goal | JSON fields |
| --- | --- |
| Simulate fabric | Mesh `type: "cloth"`. Optional `rest` defaults to `positions`, `velocities` defaults to zero XYZ m/s per vertex, `preserveRestCurvature` defaults to false. Set it true to preserve rest bending angles |
| Lock points or sew a seam | `pins` lists indices following their exact targets. `stitches` rows are `[vertex,edgeStart,edgeEnd,fraction,stiffness]` on the same mesh. Fraction 0 to 1 selects a point along the edge |
| Pull toward a moving target | `stays` rows are `[vertex,stiffness,damping,maxForce]`. A zero cap means unlimited force |
| Prescribe an obstacle | Mesh `type: "trimesh"` follows the supplied poses exactly. `friction` defaults to 1, `queryDistance` to 0.05 m, at least `bodyRadius`. The solver measures skin displacement at the closest triangle point each substep |
| Let the body yield | Mesh `type: "animated"` follows pose changes and responds to contact, with no free fall. `targetStiffness` defaults to 100. Optional `vertexStiffnessScale` supplies one nonnegative multiplier per vertex. `regularization` accepts `membrane` (default), `laplacian` or `none`. `membraneStiffness` defaults to 800, `friction` to 0.5. Pins still apply |
| Attach fabric to a simulated surface | Top-level `attachments` entries specify `mesh`, `vertex`, `surface`, `face`, three nonnegative `barycentric` weights summing to one and `stiffness`. Optional `offset` is XYZ in the face basis (edge, bitangent, normal). `damping` and `maxForce` default to zero. Use positive stiffness or damping. See [sleeve](examples/sleeve.json) |
| Apply a load | Top-level `externalForces` entries specify `mesh`, optional distinct `vertices` (default all), and `force` in world-space newtons **per vertex**. Use one XYZ vector or one per frame. Loads add together. See [gust](examples/gust.json) |
| Filter contact | On a mesh or collider, `collisionGroup` and `collisionMask` are integer bitsets 0–65535, both default 65535. Each object’s mask must accept the other's group. `selfContact` independently defaults to true for cloth and false for animated bodies |

Top-level `colliders` accepts analytic shapes with optional `friction` (default 0.3). Choose `type` and supply the following geometry. Dimensions are positive. Centres, endpoints, rotations and offsets accept one value or a track with **all frames including frame zero**.

| Type | Geometry |
| --- | --- |
| `plane` | Fixed `normal` with signed `offset` along the normalized normal, default 0 |
| `sphere` | `center`, `radius` |
| `capsule` | Distinct endpoints `a`, `b` and `radius` |
| `box` | `center`, XYZ `halfExtents`, optional XYZW quaternion `rotation` |
| `cylinder` | `center`, `radius`, `halfHeight`, optional XYZW quaternion `rotation`. Local axis Y |

See [contacts](examples/contacts.json) for all five. For fast motion or small obstacles, increase substeps or refine the mesh and check for penetration. The native port adds per-mesh controls, tracked loads, filtering and analytic shapes. Support here does not imply the original Python CLI accepts the same scene fields.

### Existing binary packets

Pass the directory as INPUT. Edit `walk.json` in a copy. Material or contact changes require no edits to `walk.bin`. These differences matter when adapting a scene.

- Supply `frames`, `substeps`, `iterations`, `down` (gravity vector per frame), ordered `layers` names and a `material` object keyed by layer name. Optional `fps` defaults to 30. Use `radii: [bodyRadius,clothRadius]` in metres. The contact and solver table applies unchanged.
- Each layer has a top-level object with packed `pos`, `tri`, optional `rest`, and inline `pins` (empty array for free cloth). Packed fields are `[byteOffset,scalarCount]`, aligned to four bytes. Store little-endian float32 XYZ positions for every frame in order, one rest pose, and uint32 local triangle indices. Set `curved` to the names of layers preserving rest curvature.
- Set `material.<layer>` to an array in the order above. Entries 0–4 are required. Index 5 defaults to zero, 6 to index 4. Global `damping` (default 0) supplies velocity damping. With `full.structured` or `full.knit` true, supply all eight values and index 7 controls damping per layer.
- Put prescribed triangle tracks under `body` and the names listed in `full.aux`, with packed `pos` and `tri`. Each accepts `friction` (1) and `queryDistance` (0.05 m for the body, 0.045 m for auxiliaries). Set `selfContact` on each cloth layer. Masks, stays, loads, attachments and analytic colliders work as above. Optional `seat` supplies a cylinder centre per frame with radius 0.152, half-height 0.030 and friction 0.29.
- Packet `stitches` rows omit stiffness. Set one `stiffness` per layer. For a hidden reinforcement use `interlining: [density,triKe,triKa,edgeKe,strainDamping,stiffness]`, packed `inlayHost` vertex indices and `inlayTri` triangles. Optional `bytes` is the expected output stream length.

**Size limits.** At most 32 simulated meshes including linings, 16 prescribed triangle meshes and 128 analytic colliders. Each cloth layer allows 16384 vertices. Total simulated vertices after rounding each layer up to multiples of 64 must fit 131072, with at most 250000 faces and 400000 edges. Limit the position stream to 96000000 bytes (`12 × frames × visible vertices`). Scene JSON can be 128 MiB. Packet JSON can be 8 MiB with a 1 GiB binary. [Scene examples](SCENES.md) and [packet layout](FORMAT.md) include further details.

## Inspect a bake

All three commands below work on existing results without GPU access. Keep the original input alongside your bake. It supplies the rest geometry, topology and obstacle motion. For a built-in swatch, pass `--example` in place of the input.

### Check cloth quality

```sh
./build/nedo --analyze --example drape
./build/nedo --analyze examples/sleeve.json sleeve --per-frame > quality.json
./build/nedo --analyze my-scene my-bake --max-crossings 0 --max-penetration-mm 0.5
```

The last command shows example acceptance limits for a scene with closed obstacles. Choose tolerances for your own material and motion. Both `--analyze` and `--compare` print JSON. They exit with **3** if any requested limit is exceeded and still print the report. Equality passes. Invalid inputs return a separate error.

| Measurement | How to read it |
| --- | --- |
| `crossings` | Counts intersecting triangle pairs at each saved pose, including frame zero. Separates nonadjacent self-contact, different layers and triangle obstacles. `first` locates the first pair. One fold can intersect several faces. |
| `vertexContact` | Minimum gap to prescribed triangle and analytic obstacles in mm. Negative gaps indicate vertices inside a solid. Open meshes provide unsigned distances only. |
| `surfacePeak` | Samples faces crossing closed triangle obstacles and faces near nonplanar analytic shapes on a grid with 30 subdivisions per edge. A crossing can occur even when all corners are clear. `maxPenetrationMM` combines these samples with vertex depths. |
| `strainPct` | Absolute percentage change in each unique edge length from rest, including compression. Excludes frame zero. The peak identifies the edge and frame. |
| `accelerationMS2`, `jitterMM` | Acceleration uses the centered second difference. The jitter estimate uses the magnitude of the fourth difference divided by 16, so alternating ±1 mm motion reads as 1 mm. Fast intentional motion also contributes. These need at least three and five frames respectively. |

Use `--per-frame` to locate unusual frames. The optional limits `--max-crossings`, `--max-penetration-mm`, `--max-strain-pct` and `--max-jitter-mm` apply to the entire take. A penetration limit requires at least one obstacle and all triangle obstacles must be closed. The analyzer treats an obstacle as closed if every edge has two incident faces. Use non-self-intersecting solids for reliable inside tests.

These checks cover visible meshes at saved poses. They can miss coplanar overlaps, contact between frames, small penetrations between samples and intersections with hidden interlinings. The analyzer checks the geometry even for pairs excluded by collision masks. Analytic penetration contributes to depth measurements. The crossing counts cover triangle pairs only. Animated surfaces are visible layers and participate in triangle crossing tests.

### Compare animations

```sh
./build/nedo --compare run-05 run-08 --threshold-mm 10 --threshold-mm 50 --per-frame > delta.json
./build/nedo --compare take-a take-b --max-mm 0 --rms-mm 0
```

Both bakes need matching frames, sample rate, layers, vertex order, starting positions, substeps and iterations. When both supply `inputs`, `counts`, `material` or `full` metadata, those must also agree. For different materials or time steps, analyze each bake with its own input and compare the measurements.

The summary includes statistics per layer. Each `--threshold-mm` counts vertex samples and distinct frames strictly above that distance. Use `--max-mm` or `--rms-mm` for pass/fail limits. Frame and vertex indices start at zero. The report skips the shared initial frame. Older multi-layer bakes need layer counts in at least one report for per-layer statistics.

## Export animation

```sh
./build/nedo --export --example drape rollout
```

The default writes **`rollout.npz`** and a minimal **`plan.yaml`** for the [original NeDO renderers](https://github.com/zhojyu/nedo#blender-export). The archive follows [NeDO's recorder](https://github.com/zhojyu/nedo/blob/main/infer.py). It contains positions and faces, prescribed body positions and faces, a component ID per visible vertex, saved substep numbers, sample times, the frame interval and JSON metadata. Each visible layer is one component, including any simulated animated surface. Triangle obstacles form the body. The archive omits analytic shapes and hidden linings. Uncompressed ZIP32 archives must fit below 4 GiB.

With Blender and a separate checkout of the original NeDO project you can turn the export into an animated scene.

```sh
blender -b -P /path/to/nedo/render_blender.py -- rollout
```

Open `rollout/rollout.blend` and keep `rollout_cache/` beside it. The native exporter itself needs neither Blender nor Python.

For a mesh cache or a sequence of individual meshes, choose an export format.

```sh
./build/nedo --export --example drape cache --format pc2
./build/nedo --export --example drape sequence --format obj
```

Both write an `animation.json` manifest mapping layer names to files with zero-based frame numbers. PC2 writes a frame-zero OBJ and a Point Cache 2 file per visible layer. Import each OBJ with its vertex order intact and preserve the original XYZ axes. In Blender, use a Mesh Cache modifier set to PC2, frame timing, start 0 and scale 1. Set scene FPS from the manifest. Rotate the object after import to change the up axis. OBJ sequences write one file per layer per frame. Both formats contain geometry in metres.

## Scope and troubleshooting

- Simulate triangle cloth with pins, stitches, springs, interlinings, surface attachments and deformable animated bodies. Use prescribed triangle meshes or analytic shapes for obstacles. Training, dynamic rigid bodies and tetrahedral solids are outside this port.
- [Solver settings](SCENES.md#solver-settings) control scaling, prediction and collision checks. The optional bounds cache runs on Dawn. The NVIDIA FastCollisionCUDA library is outside this build.
- If `--probe` fails, check that the process can access a Metal or Vulkan device. A headless or sandboxed environment can hide the GPU. There is no CPU fallback for simulation.
- Run `--self-test` to check mesh topology, collision acceleration data and weight packing. [GitHub Actions](.github/workflows/build.yml) builds, tests and checks installation on macOS and Ubuntu without requiring a GPU. The workflow expects this directory at the repository root.
- To include simulation tests on a GPU machine, configure with `-DNEDO_GPU_TESTS=ON`, rebuild and run the same `ctest` command.

## Credits and license

Based on [NeDO by Jingyu Zhou and collaborators](https://github.com/zhojyu/nedo) and the [NeDO Web Sim](https://github.com/scottstts/NeDO-Web-Sim) implementation. NeDO.cpp is distributed under the [Apache License 2.0](LICENSE), matching [upstream NeDO](https://github.com/zhojyu/nedo/blob/main/LICENSE). See [NOTICE](NOTICE) for attribution, checkpoint provenance and dependency licenses.
