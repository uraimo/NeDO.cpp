// Fused 2-in-1 deterministic CSR corner-gradient gather + nn_reduce_peak for Dawn.
// Uses combined face+hinge CSR buffers (v2fhRowPtr, v2fhColIdx) so total storage buffers = 10
// (fitting within Dawn Metal's maxStorageBuffersPerShaderStage = 10), and WebGPU `subgroups`
// for 2-barrier peak/count reduction across any subgroup size >= 4.

enable subgroups;

struct GatherReduceParams {
  numVerts: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: GatherReduceParams;
@group(0) @binding(1) var<storage, read> rowPtrAB: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> colIdxAB: array<u32>;
@group(0) @binding(3) var<storage, read> cornerGradA: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> cornerGradB: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> gradBuf: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> fixedForces: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read_write> rawGrad: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> groupStats: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> diagnostics: array<atomic<u32>>;

fn combined_gradient(i: u32, base: vec3<f32>) -> vec3<f32> {
  let pos = fixedForces[2u * i];
  if (pos.w == 0u) { return base; }
  let neg = fixedForces[2u * i + 1u].xyz;
  fixedForces[2u * i] = vec4<u32>(0u);
  fixedForces[2u * i + 1u] = vec4<u32>(0u);
  if ((pos.w & 8u) != 0u) { atomicMax(&diagnostics[2], 2u); }
  let diff = vec3<f32>(max(pos.xyz, neg) - min(pos.xyz, neg));
  let sum = round(base * 65536.0) + select(-diff, diff, pos.xyz >= neg);
  let touched = (vec3<u32>(pos.w) & vec3<u32>(1u, 2u, 4u)) != vec3<u32>(0u);
  return select(base, sum / 65536.0, touched);
}

var<workgroup> smG0: u32;
var<workgroup> smPk: array<f32, 32>;
var<workgroup> smFree: array<u32, 32>;
var<workgroup> smVert: array<u32, 32>;

@compute @workgroup_size(128)
fn vertex_gather_reduce(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_id) sgId: u32,
  @builtin(subgroup_invocation_id) sgLane: u32,
  @builtin(subgroup_size) sgSize: u32,
) {
  let i = gid.x;
  let lane = lid.x;

  var g = 0xffffffffu;
  var pk = 0.0;
  var isFree = 0u;
  var isValid = 0u;

  if (i < params.numVerts) {
    let flags = bitcast<u32>(candPin[i].w);
    if ((flags & 0x8000u) != 0u) {
      rawGrad[i] = vec4<f32>(0.0);
    } else {
      isValid = 1u;
      let isPinned = (flags & 1u) != 0u;
      g = (flags >> 1u) & 0x3fffu;
      if (isPinned) {
        let pos = fixedForces[2u * i];
        if (pos.w != 0u) {
          fixedForces[2u * i] = vec4<u32>(0u);
          fixedForces[2u * i + 1u] = vec4<u32>(0u);
          if ((pos.w & 8u) != 0u) { atomicMax(&diagnostics[2], 2u); }
        }
        rawGrad[i] = vec4<f32>(0.0);
      } else {
        var base = gradBuf[i].xyz;
        let r0 = rowPtrAB[i];
        let r1 = rowPtrAB[i + 1u];
        let sA = r0.x;
        let eA = r1.x;
        let sB = r0.y;
        let eB = r1.y;
        if (sA != eA || sB != eB) {
          var sum = vec3<f32>(0.0);
          var kA = sA;
          for (; kA + 5u < eA; kA += 6u) {
            sum += cornerGradA[colIdxAB[kA]].xyz;
            sum += cornerGradA[colIdxAB[kA + 1u]].xyz;
            sum += cornerGradA[colIdxAB[kA + 2u]].xyz;
            sum += cornerGradA[colIdxAB[kA + 3u]].xyz;
            sum += cornerGradA[colIdxAB[kA + 4u]].xyz;
            sum += cornerGradA[colIdxAB[kA + 5u]].xyz;
          }
          for (; kA < eA; kA++) { sum += cornerGradA[colIdxAB[kA]].xyz; }
          var kB = sB;
          for (; kB + 11u < eB; kB += 12u) {
            sum += cornerGradB[colIdxAB[kB]].xyz;
            sum += cornerGradB[colIdxAB[kB + 1u]].xyz;
            sum += cornerGradB[colIdxAB[kB + 2u]].xyz;
            sum += cornerGradB[colIdxAB[kB + 3u]].xyz;
            sum += cornerGradB[colIdxAB[kB + 4u]].xyz;
            sum += cornerGradB[colIdxAB[kB + 5u]].xyz;
            sum += cornerGradB[colIdxAB[kB + 6u]].xyz;
            sum += cornerGradB[colIdxAB[kB + 7u]].xyz;
            sum += cornerGradB[colIdxAB[kB + 8u]].xyz;
            sum += cornerGradB[colIdxAB[kB + 9u]].xyz;
            sum += cornerGradB[colIdxAB[kB + 10u]].xyz;
            sum += cornerGradB[colIdxAB[kB + 11u]].xyz;
          }
          for (; kB < eB; kB++) { sum += cornerGradB[colIdxAB[kB]].xyz; }
          base = base + sum;
        }
        let gr = combined_gradient(i, base);
        let grFinite = (gr.x == gr.x) && (gr.y == gr.y) && (gr.z == gr.z)
                    && (abs(gr.x) < 1e30) && (abs(gr.y) < 1e30) && (abs(gr.z) < 1e30);
        if (grFinite) {
          rawGrad[i] = vec4<f32>(gr, 0.0);
          isFree = 1u;
          pk = max(abs(gr.x), max(abs(gr.y), abs(gr.z)));
        } else {
          rawGrad[i] = vec4<f32>(0.0);
        }
      }
    }
  }

  if (lane == 0u) { smG0 = g; }
  workgroupBarrier();
  let g0 = smG0;
  let inG0 = (g0 != 0xffffffffu) && (g == g0);

  let sgPk = subgroupMax(select(0.0, pk, inG0));
  let sgFree = subgroupAdd(select(0u, isFree, inG0));
  let sgVert = subgroupAdd(select(0u, isValid, inG0));
  if (sgLane == 0u) {
    smPk[sgId] = sgPk;
    smFree[sgId] = sgFree;
    smVert[sgId] = sgVert;
  }
  workgroupBarrier();

  if (lane == 0u && g0 != 0xffffffffu) {
    let numSg = (128u + sgSize - 1u) / sgSize;
    var maxPk = 0.0;
    var totFree = 0u;
    var totVert = 0u;
    for (var s = 0u; s < numSg; s = s + 1u) {
      maxPk = max(maxPk, smPk[s]);
      totFree += smFree[s];
      totVert += smVert[s];
    }
    if (maxPk > 0.0) { atomicMax(&groupStats[g0 * 4u], bitcast<u32>(maxPk)); }
    if (totFree > 0u) { atomicAdd(&groupStats[g0 * 4u + 2u], totFree); }
    if (totVert > 0u) { atomicAdd(&groupStats[g0 * 4u + 3u], totVert); }
  }
  if (!inG0 && g != 0xffffffffu) {
    atomicAdd(&groupStats[g * 4u + 3u], 1u);
    if (isFree != 0u) {
      atomicAdd(&groupStats[g * 4u + 2u], 1u);
      if (pk > 0.0) { atomicMax(&groupStats[g * 4u], bitcast<u32>(pk)); }
    }
  }
}
