# Cloth input and output

Generate a complete working pair of files with `nedo --write-example swatch`. You can edit gravity, pins, solver settings or material values in `swatch/walk.json` without regenerating the binary. Run `nedo --validate swatch` before baking.

## Input directory

`walk.json` describes the scene. Each packed array is a pair `[byteOffset, elementCount]` into `walk.bin`. The offset is four-byte aligned. The count is the number of scalar values, so an XYZ point uses three elements. Use little-endian float32 for positions and uint32 for indices. All mesh indices start at zero and are local to the mesh.

For example, the generated swatch uses these entries in its layer object.

```json
{
  "pos": [0, 150975],
  "tri": [603900, 4608],
  "rest": [622332, 2475],
  "pins": [0, 32]
}
```

The position track has 61 × 825 × 3 floats. Its last byte is at offset 603899, immediately before the triangle indices.

### Scene fields

| Key | Meaning |
| --- | --- |
| `frames` | 2–10,000 frames, including the initial pose |
| `fps` | Optional rate in Hz from 1 to 1000, default 30 |
| `substeps`, `iterations` | 1–100 substeps per frame and 1–100 solver iterations per substep |
| `down` | One gravity vector per frame in m/s², e.g. `[0, -9.81, 0]` |
| `layers` | Ordered array of unique layer names. Each name also identifies a top-level layer object |
| `material` | Object mapping each layer name to its material array |
| `damping` | Optional global damping for ordinary layers, default 0 |
| `curved` | Optional layer names whose bending rest angles come from the rest mesh |
| `body` | Optional animated triangle collider with `pos` and `tri` fields |
| `seat` | Optional array of one XYZ centre per frame, including frame zero. Drives a Y-axis cylinder with radius 0.152 m, half-height 0.030 m and friction 0.29 |
| `colliders`, `attachments` | Optional [analytic obstacles and surface springs](SCENES.md#analytic-colliders). Attachments refer to visible layers by name |
| `externalForces` | Optional [per-vertex loads](SCENES.md#external-forces). Reference a visible layer by name and supply one vector or one per frame |
| `scaleScope`, `initialization`, `collisionBackend` | Optional [solver settings](SCENES.md#solver-settings). Packets default to `global`, `adaptive` and `direct` |
| `full.aux` | Optional list of additional collider names. Each names a top-level object with `pos` and `tri` |
| `radii` | Optional body and cloth contact radii in metres. Default `[0.002, 0.002]` |
| `bytes` | Optional expected size of the output position stream in bytes |

The [contact and solver settings](README.md#contact-and-solver-settings) also work directly in `walk.json`. Use `nedo --parameters DIRECTORY` to check the resolved defaults. The output matches `parameters` in the bake report.

On `body` and every named auxiliary triangle obstacle, set `friction` (nonnegative, default 1) and `queryDistance` in metres (at least the body radius, default 0.05 for the body or 0.045 for auxiliaries). Contact friction uses the smaller coefficient of the two surfaces.

The [collision filter fields](SCENES.md#collision-filtering) `collisionGroup` and `collisionMask` are optional inline integers on layer objects, `body`, named auxiliary meshes and individual entries in `colliders`. Hidden interlinings remain excluded from contacts with other objects. The shorthand `seat` uses the default filter. Use an explicit cylinder for a custom filter. All additions live in `walk.json`. The layout of `walk.bin` is unchanged.

### Layer fields

- `pos` points to a frame-major track of XYZ positions in metres, with a constant vertex count. Frame zero initializes the mesh. Later positions drive pins and spring targets. Free vertices follow the simulation.
- `tri` points to triples of vertex indices. Use a manifold triangle mesh without degenerate faces or isolated vertices.
- `rest` optionally points to one XYZ position per vertex. It defaults to frame zero.
- `selfContact` enables collisions within the layer and defaults to true.
- `pins` is an inline array of vertex indices. Use `[]` for free cloth.
- `stitches` optionally lists `[vertex, edgeStart, edgeEnd, fraction]` rows. The fraction lies in [0, 1]. Set the layer's `stiffness` for these stitches.
- `stays` optionally lists `[vertex, stiffness, damping, limit]` rows.
- `interlining` optionally supplies six values for density, the two stretch coefficients, bending, strain damping and attachment stiffness. Provide `inlayHost` and `inlayTri` packed index arrays mapping lining vertices to host vertices and forming the lining mesh.

### Materials

The swatch uses `[0.2, 54, 102, 0.00096, 0.48, 0.0041, 0.38, 1.96]`. In order, the entries are surface density, stretch coefficients μ and λ, bending stiffness, cross-body friction, strain damping, self-friction and velocity damping. Use positive density and finite nonnegative coefficients.

Ordinary layers require the first five values. Strain damping defaults to zero and self-friction to the layer friction. Velocity damping comes from the scene's `damping` field. Setting `full.structured` or `full.knit` to true makes all eight entries mandatory and enables per-layer velocity damping.

## Limits and result layout

Allow up to 16 triangle colliders, 128 analytic colliders including the seat, 32 simulated cloth layers including linings, 16,384 vertices per layer and 131,072 vertices total after rounding each layer up to a multiple of 64. The cloth budget is 250,000 faces and 400,000 edges. The JSON file is limited to 8 MiB, the binary to 1 GiB and the output position stream to 96,000,000 bytes.

Read `web-dat.json` for `frames`, `layers`, `counts` and total visible `vertices`. The matching `web-dat.f32` stream has no header, padding, collider geometry or interlining vertices. For zero-based frame `f`, layer `l` and local vertex `v`, the XYZ byte offset is

```text
12 * (f * vertices + sum(counts[0:l]) + v)
```

Use the input layer triangles for every frame. The final OBJ uses the standard one-based OBJ index convention.

## Provenance and attachment checks

The CLI records the host, version, adapter, checkpoint date, weight SHA-256, precision, timing, completed steps and pin error. Contact overflow or a nonfinite position stops the run. The report echoes the input `program` identifier when present. It describes the packet producer and can refer to an older tool on a replay.

The visible layer order determines `stitches` and `resolved` materials. `yokeSupports` lists the layers with target springs and their counts. `inlays` reports each hidden insert's host, vertex and triangle counts, attachment stiffness and final host gap in millimetres. Measure from each insert point to its paired host vertex on the final GPU readback. `lastP95MM` uses the sorted zero-based index floor(0.95 × count) and `lastMaxMM` is the largest separation. Hidden vertices remain outside both exported meshes. For a tracked seat the report echoes `seat` and includes it in the `analyticColliders` count.
