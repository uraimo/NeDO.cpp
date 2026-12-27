# Single-file scenes

A `nedo.scene/1` file contains geometry, motion and solver settings in JSON. It is specific to NeDO.cpp. You can create one with a text editor, without a binary packing step or the upstream Python tools. Existing [packed inputs](FORMAT.md) can still be passed as directories.

Save this as `flag.json` and run `nedo --validate flag.json`, then `nedo flag.json flag-bake`. The two vertices on the left stay fixed while the right edge falls.

```json
{
  "format": "nedo.scene/1",
  "frames": 31,
  "meshes": [{
    "name": "flag",
    "type": "cloth",
    "positions": [[0,0,0], [0.1,0,0], [0,0,0.1], [0.1,0,0.1]],
    "triangles": [[0,2,1], [1,2,3]],
    "pins": [0,2]
  }]
}
```

Coordinates are XYZ in metres, with Y up by default. Mesh indices are local and start at zero. A frame count includes the initial pose. A 31-frame scene at 30 Hz covers one second.

## Timing and motion

| Field | Default | Meaning |
| --- | --- | --- |
| `frames` | Required | Integer from 2 to 10,000 |
| `fps` | 30 | Frames per second from 1 to 1,000 |
| `substeps` | 10 | Integration steps per frame interval, 1–100 |
| `iterations` | 30 | Learned updates per substep, 1–100 |
| `gravity` | `[0,-9.81,0]` | Acceleration in m/s², one vector or one per frame |
| `bodyRadius`, `clothRadius` | 0.002, 0.002 | Positive contact radii below the resolved `queryRadius` |

Each entry in `meshes` needs a unique `name`, a `type`, a list of XYZ `positions` and a list of index triples in `triangles`. Use a consistent winding and avoid degenerate triangles, nonmanifold edges and isolated vertices.

The optional `targets` array contains a complete position list for **each subsequent frame**. For 31 frames it has 30 entries because `positions` supplies frame zero. Omit it for a stationary target. Free cloth can move even with a stationary target.

### Cloth

Set `type` to `cloth`. Set `pins` to vertex indices that should follow their targets exactly. Optional `velocities` supplies initial XYZ velocities in m/s. The `rest` shape defaults to `positions`. Set `preserveRestCurvature` to true to use its bending angles. Self-contact is enabled unless `selfContact` is false.

The optional `material` object accepts any subset of these defaults.

```json
{
  "density": 0.2, "triKe": 10, "triKa": 20, "edgeKe": 0.001,
  "friction": 0.6, "strainDamping": 0, "clothFriction": 0.6, "dampingRate": 0
}
```

Omitted `clothFriction` follows `friction`. Use a positive surface density and nonnegative coefficients. `triKe` and `triKa` control in-plane deformation. `edgeKe` controls bending. `friction` applies to body contacts and `clothFriction` to cloth contacts.

- `stays` contains rows of `[vertex, stiffness, damping, maxForce]` for springs pulling toward the vertex's own target.
- `stitches` contains rows of `[vertex, edgeStart, edgeEnd, fraction, stiffness]`. A fraction of 0.5 selects the edge midpoint.

### Moving surfaces

Use `type: "trimesh"` for an obstacle with prescribed motion. Its vertices follow the supplied poses exactly. The defaults are `friction` 1.0 and `queryDistance` 0.05 m. Keep the query distance at least as large as `bodyRadius`.

Use `type: "animated"` for a surface that follows a pose but can yield under contact. The solver advances the surface by the change in pose and pulls it toward the new targets. It omits free-fall gravity and inertia on these vertices. Use `pins` to lock selected points. The defaults are `friction` 0.5 and `selfContact` false.

| Animated mesh field | Meaning |
| --- | --- |
| `targetStiffness` | Strength of the return to the target pose, default 100 |
| `vertexStiffnessScale` | Optional nonnegative multiplier per vertex |
| `regularization` | `membrane` updates the rest shape with the pose, `laplacian` smooths local deformation, `none` disables regularization |
| `membraneStiffness` | Membrane strength, default 800 |

### Surface attachments

Each entry in the top-level `attachments` array pulls a vertex toward a point on another simulated mesh. The spring acts on the attached vertex. Mesh contacts still affect both sides. See [sleeve.json](examples/sleeve.json) for a moving example.

```json
{
  "mesh": "fabric", "vertex": 1, "surface": "skin", "face": 0,
  "barycentric": [0, 0.833333, 0.166667], "offset": [0, 0, 0.006],
  "stiffness": 250, "damping": 0.1, "maxForce": 3
}
```

`face` indexes the surface's triangle list. The three nonnegative weights sum to one in triangle order. The optional offset follows the triangle's first edge, bitangent and normal. Here the vertex sits 6 mm above the surface. Reversing the winding reverses the normal. Damping resists relative motion. Specify `stiffness` and give either stiffness or damping a positive value. Damping and the force cap default to zero, meaning no damping and no cap.

## Analytic colliders

The top-level `colliders` array accepts these five shapes. See [contacts.json](examples/contacts.json) for a complete scene. Friction defaults to 0.3. All dimensions must be positive.

| `type` | Geometry |
| --- | --- |
| `plane` | Fixed `normal` and optional signed `offset` along the normalized normal, default 0 |
| `sphere` | `center`, `radius` |
| `capsule` | Distinct endpoints `a` and `b`, `radius` |
| `box` | `center`, XYZ `halfExtents`, optional `rotation` |
| `cylinder` | `center`, `radius`, `halfHeight`, optional `rotation`. Local axis is Y |

Use a single value or a track of exactly `frames` values **including frame zero** for centres, endpoints, plane offsets and rotations. Rotations use XYZW quaternions with identity `[0,0,0,1]`. For spheres, capsules, boxes and cylinders, the solver checks cloth faces as well as vertices. It distributes contact forces across the corners and adjusts the proposed motion to reduce tunnelling. During projection, each face writes its own corner corrections. Vertices gather these corrections in a fixed order. Planes need only vertex tests because their signed distance varies linearly over a face.

Small fast-moving obstacles can still pass through coarse cloth. Increase `substeps` or refine the mesh in the contact region. Face-level checks add work for scenes with nonplanar analytic colliders. Prescribed triangle obstacles use the separate vertex-to-mesh contact path.

## Collision filtering

Set `collisionGroup` and `collisionMask` on any mesh or analytic collider. Each is an unsigned 16-bit bitset from 0 to 65535, defaulting to 65535 (all bits set). A group describes membership. A mask selects the groups the object accepts. **Both sides must accept the other** for two distinct objects to collide.

| Object | Group | Mask | Result |
| --- | ---: | ---: | --- |
| Cloth | 1 | 6 | Accepts groups 2 and 4 |
| Sphere | 2 | 1 | Collides with the cloth |
| Box | 4 | 2 | Ignores the cloth because its own mask excludes group 1 |

A zero mask disables contact with other objects. `selfContact` controls collisions within the mesh separately. Filters leave pins, stitches and attachments intact. For physical inspection, `--analyze` reports overlaps even when a pair was intentionally excluded.

## External forces

The optional top-level `externalForces` array works with single-file scenes and packed inputs. For the flag above, add this property to the scene object.

```json
{
  "externalForces": [
    {"mesh":"flag", "vertices":[1,3], "force":[0,0.002,0]}
  ]
}
```

Each selected vertex gets a world-space XYZ force in newtons. Omit `vertices` to load every vertex of a visible simulated mesh. A supplied list must contain distinct local indices. Pins still follow their targets. Multiple entries add together. The example applies 0.002 N **per vertex**, so its total is 0.004 N. Refining a mesh can change the total applied force.

For a gust, use one XYZ vector per frame including frame zero, as in [gust.json](examples/gust.json). The solver interpolates the force at each substep endpoint. These are prescribed loads. They do not model airflow or compute pressure from surface orientation. A scene can have up to 4,096 entries with 1,048,576 targeted vertices across all entries.

## Solver settings

Run `nedo --parameters INPUT` for the effective JSON settings without starting a GPU. The [full parameter table](README.md#contact-and-solver-settings) lists the top-level overrides, ranges and upstream names. They work for both formats. Each override changes only the specified field.

By default NeDO.cpp chooses contact settings from the input geometry. The base settings follow [NeDO](https://github.com/zhojyu/nedo/blob/main/config.yaml). With any stitches or more than one visible cloth layer, the solver uses settings from the [two-layer example](https://github.com/zhojyu/nedo/blob/main/examples/configs/two-layers.yaml). This selection rule is specific to NeDO.cpp. Animated surfaces do not count as garments.

| Scene | Cloth query radius | Contact exclusion rings | Body contact stiffness |
| --- | ---: | ---: | ---: |
| Single unstitched cloth | 20 mm | 2 | 1000 |
| Layered or stitched cloth | 8 mm | 1 | 2000 |

If either contact radius reaches 8 mm, the default query radius stays at 20 mm. Set `queryRadius` explicitly above both contact radii to change it. One ring excludes directly incident faces and edges, including connections across stitches. Two rings also exclude immediate neighbors. Cloth contact stiffness defaults to 1000 in both cases. Read `queryRadius` in metres, `filterRings` and `bodyContactStiffness` in the bake report. Explicit frame timing and iteration counts remain in effect. At 30 Hz the default 10 substeps give a 1/300 s integration step.

These top-level options also work in [binary packets](FORMAT.md).

| Field | Choices |
| --- | --- |
| `scaleScope` | `component` groups vertices connected by triangle edges, `layer` gives each mesh one group, `global` shares a single group. Each group has separate neural pooling and gradient scaling. Both input formats default to `global` |
| `initialization` | `adaptive` (default), `inertial` or `gravity`. All modes can continue toward the same proposed positions across contact refreshes, with up to eight projection passes |
| `collisionBackend` | `direct` (default) checks bounds on demand. `cached` computes shared vertex, edge and triangle bounds on the GPU and refits the triangle obstacle hierarchy on the CPU. Measure it on your own scene |

These options draw on upstream [component scaling](https://github.com/zhojyu/nedo/commit/a76da7a7e9dec0afbb22a42b042a70490b161b89), [inertial prediction](https://github.com/zhojyu/nedo/commit/7088be69f979c117b8151bbb79cadd6e6e77e30b) and [collision culling](https://github.com/zhojyu/nedo/pull/22). NeDO.cpp implements collision checks in Dawn and WGSL. It does not load FastCollisionCUDA.

## Output and limits

The [result layout](FORMAT.md#limits-and-result-layout) includes cloth and animated surfaces in input order. Triangle obstacles and analytic colliders stay out of the exported meshes. Read `solverGroups`, `animatedBodies`, `surfaceAttachments` and `analyticColliders` in `web-dat.json` to check what ran. `surfaceContacts` indicates whether the analytic face passes ran. `externalForces` counts force entries.

The JSON size limit is 128 MiB. Allow up to 32 simulated meshes, 16 triangle obstacles, 128 analytic colliders, 131,072 attachments and 4,096 connected groups. Each cloth mesh can have up to 16,384 vertices. Across simulated meshes, allow 131,072 vertices after rounding each mesh up to a multiple of 64, 250,000 faces and 400,000 edges. The position stream is limited to 96,000,000 bytes.
