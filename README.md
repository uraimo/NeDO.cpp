# NeDO.cpp

**Bake cloth motion from the terminal with C++20 and Dawn.** Run a two-second swatch simulation, export the final mesh as an OBJ, or compare two pretrained NeDO checkpoints on the same animation.

[Original NeDO](https://github.com/zhojyu/nedo) · [NeDO Web Sim](https://github.com/scottstts/NeDO-Web-Sim) · [Dawn](https://dawn.googlesource.com/dawn/) · [JSON scenes](SCENES.md) · [Binary packets](FORMAT.md) · [Apache 2.0](LICENSE)

![Three frames of the simulated swatch swinging down from two fixed corners](swatch.svg)

*The built-in example on Metal with checkpoint `05`. The grid shows every second row and column of the simulated mesh. Orange dots mark the two pins.*

[Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) uses a learned optimizer in a physics simulation. The mesh, material, gravity and contacts determine the forces. A small neural network helps update the vertex positions over successive solver iterations. Changing the checkpoint can change how a fold settles, even with identical inputs.

This independent port follows the cloth solver in [NeDO Web Sim 0.7.0](https://www.npmjs.com/package/nedo-web-sim/v/0.7.0). C++ handles mesh preparation, collision geometry, GPU dispatch and file I/O. Dawn runs the WGSL compute shaders via Metal or Vulkan. Both models and the shaders are embedded in one native executable. Running it requires no browser, JavaScript, WebAssembly, Python, CUDA or separate model download.

## Build

Use a C++20 compiler and CMake 3.24 or newer. Run the commands from the directory containing this README.

| Platform | Build tools | Simulation |
| --- | --- | --- |
| macOS | Xcode Command Line Tools and CMake | Metal, tested on Apple M1 Pro |
| Linux x86-64 | GCC or Clang, CMake and Make, targeting Ubuntu 24.04 | Vulkan loader and a compatible GPU driver |

The GPU must expose WebGPU `shader-f16`. You can build, test, validate inputs and compare existing runs without GPU access.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/nedo --probe
```

The first configure downloads a [pinned Dawn release](https://github.com/google/dawn/releases/tag/v20261223.164059) and [nlohmann/json](https://github.com/nlohmann/json/tree/v3.12.0). CMake verifies their SHA-256 digests and caches them in `build/deps`. For an offline build, copy that directory from a build for the same platform and pass `-DSDK=/absolute/path/to/deps` at configure time.

To install locally, run `cmake --install build --prefix "$HOME/.local"`. The command will be at `~/.local/bin/nedo`.

## First simulation

NeDO.cpp runs **deterministically by default** with checkpoint `05`. Add [`--no-deterministic`](#repeat-a-simulation) to use the previous floating-point accumulation mode.

```sh
./build/nedo --example drape
```

Open **`drape/last.obj`** in a mesh viewer. A 33 × 25 grid hangs from two pinned corners. Its free edge swings down and settles under gravity. The bake contains 61 frames including the initial pose, at 30 Hz. Expect 825 vertices, 360 substeps and zero pin displacement.

Every output path must be **a new directory** with an existing parent. Progress goes to standard error. The JSON summary goes to standard output and is saved alongside the mesh.

## Compare the two models

The [upstream checkpoints](https://github.com/zhojyu/nedo/tree/main/checkpoints) are bundled as FP16 NEDW files from Web Sim. Select `05` for **2026-12-05**, the Web Sim default, or `08` for **2026-12-08**. The default here is `05`. The selection changes only the weights. This port does not track every change to the original Python solver.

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

## Repeat a simulation

**Starting with 0.4.0, deterministic mode is the default.** Existing commands that pass `--deterministic` still work. To verify repeatability, bake the same scene twice and compare the position files.

```sh
./build/nedo examples/sleeve.json take-a
./build/nedo examples/sleeve.json take-b --checkpoint 05 --deterministic
./build/nedo --compare take-a take-b
cmp take-a/web-dat.f32 take-b/web-dat.f32
```

Use **`--no-deterministic`** to run with the floating-point accumulation used by default in 0.3.0. Repeated bakes in this mode can produce different folds. For example, to compare both modes on an existing packed scene, run

```sh
./build/nedo my-scene my-bake
./build/nedo my-scene previous-mode --no-deterministic
./build/nedo --compare my-bake previous-mode
```

Both modes accept JSON scenes, packed directories and `--example`. They preserve the selected checkpoint, time steps and collision settings. Use at most one mode flag. Check the `deterministic` field in `web-dat.json` to see which mode ran.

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

Replace `examples/sleeve.json` with a scene file or a packet directory. Optional settings include `-DCHECKPOINT=08` and `-DNEDO=/path/to/nedo`. The script runs the previous mode first and last, with two deterministic bakes in between. It retains all four bakes and writes timings, stream hashes and pairwise distances to `trial/comparison.json`. It returns an error if the two deterministic streams differ. Compare the distances between modes with the variation between the two `floating` runs. Check `peak` to locate the largest difference for visual inspection.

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

## Scope and troubleshooting

- Simulate triangle cloth with pins, stitches, springs, interlinings, surface attachments and deformable animated bodies. Use prescribed triangle meshes or analytic shapes for obstacles. Training, dynamic rigid bodies and tetrahedral solids are outside this port.
- [Solver settings](SCENES.md#solver-settings) control scaling, prediction and collision checks. The optional bounds cache runs on Dawn. The NVIDIA FastCollisionCUDA library is outside this build.
- If `--probe` fails, check that the process can access a Metal or Vulkan device with `shader-f16`. A headless or sandboxed environment can hide the GPU. There is no CPU fallback for simulation.
- Run `--self-test` to check mesh topology, collision acceleration data and weight packing. [GitHub Actions](.github/workflows/build.yml) builds, tests and checks installation on macOS and Ubuntu without requiring a GPU. The workflow expects this directory at the repository root.
- To include simulation tests on a GPU machine, configure with `-DNEDO_GPU_TESTS=ON`, rebuild and run the same `ctest` command.

## Credits and license

Based on [NeDO by Jingyu Zhou and collaborators](https://github.com/zhojyu/nedo) and the [NeDO Web Sim](https://github.com/scottstts/NeDO-Web-Sim) implementation. NeDO.cpp is distributed under the [Apache License 2.0](LICENSE), matching [upstream NeDO](https://github.com/zhojyu/nedo/blob/main/LICENSE). See [NOTICE](NOTICE) for attribution, checkpoint provenance and dependency licenses.
