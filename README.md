# NeDO.cpp

**Bake cloth motion from the terminal with C++20 and Dawn.** Simulate a garment, inspect contact and strain, and export an animation for the original NeDO renderers or Blender.

[Original NeDO](https://github.com/zhojyu/nedo) · [NeDO Web Sim](https://github.com/scottstts/NeDO-Web-Sim) · [Dawn](https://dawn.googlesource.com/dawn/) · [JSON scenes](SCENES.md) · [Binary packets](FORMAT.md) · [Apache 2.0](LICENSE)

![Three frames of the simulated swatch swinging down from two fixed corners](swatch.svg)

*The built-in example on Metal with checkpoint `05`. The grid shows every second row and column of the simulated mesh. Orange dots mark the two pins.*

[Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) uses a learned optimizer in a physics simulation. The mesh, material, gravity and contacts determine the forces. A small neural network helps update the vertex positions over successive solver iterations. Changing the checkpoint can change how a fold settles, even with identical inputs.

This independent port uses GPU kernels adapted from [NeDO Web Sim 0.7.0](https://www.npmjs.com/package/nedo-web-sim/v/0.7.0). C++ handles mesh preparation, collision geometry, GPU dispatch and file I/O. Dawn runs the WGSL compute shaders via Metal or Vulkan. Both models and the shaders are embedded in one native executable. Running it requires no browser, JavaScript, WebAssembly, Python, CUDA or separate model download.

## Changes in 0.6.0

- Cloth triangles now respond to small [analytic obstacles](SCENES.md#analytic-colliders) between vertices. This runs automatically for spheres, capsules, boxes and cylinders. Recheck bakes that use these shapes, including packed scenes with a tracked seat.
- Set [collision groups and masks](SCENES.md#collision-filtering) per mesh or obstacle. Omit both fields to keep all existing contacts.
- Apply [external forces](SCENES.md#external-forces) to a whole mesh or selected vertices. The [gust example](examples/gust.json) lifts two corners of a pinned flag for a few frames.
- Both checkpoints now include FP32 weights. Dawn automatically uses FP32 when the adapter lacks `shader-f16`. Use `--fp32` to try it on any supported GPU.

```sh
./build/nedo examples/gust.json gust
./build/nedo examples/gust.json gust-full --fp32
./build/nedo --compare gust gust-full
./build/nedo --analyze examples/gust.json gust
```

### Solver defaults since 0.5.0

NeDO.cpp follows [NeDO’s base settings](https://github.com/zhojyu/nedo/blob/main/config.yaml) and [prediction and update rules](https://github.com/zhojyu/nedo/blob/main/nedo/solver/solver.py) more closely. It uses global neural scaling by default, up to eight projection passes and a limit on the scale carried into the next iteration. For stitched or layered garments, NeDO.cpp selects contact settings from the [two-layer example](https://github.com/zhojyu/nedo/blob/main/examples/configs/two-layers.yaml). See [solver settings](SCENES.md#solver-settings) for the selection rule. For prescribed triangle obstacles, the solver builds contact planes once per substep and includes motion of the closest triangle in friction. Closed obstacles use ray parity for the inside test with a local normal fallback.

**Recheck approved animations when upgrading.** Existing JSON scenes and packed inputs still load. Explicit material, timing, radii and scale settings take precedence. Defaults and contact calculations have changed, so motion can change. Keep the original position stream for exact playback. The native implementation uses Dawn and deterministic reductions by default. It does not guarantee numerical parity with the Python/CUDA solver.

In scripts, omit the old `--deterministic` switch and replace `--no-deterministic` with `--no-determinism`. This is the only switch for accumulation mode.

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

By default, the encoder and graph update use FP16 when available. `--fp32` uses the full-precision weights and FP32 arithmetic throughout inference. This doubles the storage for the network’s intermediate vertex features and can change both runtime and folds. The physics kernels and saved positions use FP32 in both cases. Read `precision` (`f16` or `f32`) and `sha` in `web-dat.json` to confirm which weights ran. If both runs selected FP32, the two gust commands above use the same settings.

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

### Benchmark your own scene

Run the [benchmark script](benchmark.cmake) from the source directory. Use a fresh output directory and keep other GPU work idle.

```sh
cmake -DINPUT=examples/sleeve.json -DOUTPUT=trial -P benchmark.cmake
```

Replace `examples/sleeve.json` with a scene file or a packet directory. Optional settings include `-DCHECKPOINT=08` and `-DNEDO=/path/to/nedo`. The script runs floating-point accumulation first and last, with two deterministic bakes in between. It retains all four bakes and writes timings, stream hashes and pairwise distances to `trial/comparison.json`. It returns an error if the two deterministic streams differ. Compare the distances between modes with the variation between the two `floating` runs. Check `peak` to locate the largest difference for visual inspection.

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
