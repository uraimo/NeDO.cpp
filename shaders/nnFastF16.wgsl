// High-occupancy FP16 GNN kernels using Dawn's chromium_experimental_subgroup_matrix (8x8x8 f16).
// 1. nn_encode_fast: 128 threads (4 subgroups of 32, 4x3 tiles/SG), direct weights bias load.
// 2. nn_update_main: 128 threads (4 subgroups of 32, 2x6 tiles/SG), keeps n2 in sN2 (written once, read 4x)
//    and FP32 residual r in registers across all 4 MLP slices (zero intermediate DRAM buffers),
//    exact outnorm + pool -> writes nnZ (f16) and poolBuckets. Fits in <= 16384 B workgroup memory.
// 3. nn_update_dir: 64 threads (4 verts/thread exact scalar FP16 FMA dir0 + dir2 + tanh).
// Expects 6 broadcasted 8x96 bias tiles appended after the base 28418 vec4<f16> weights
// so subgroupMatrixLoad satisfies Dawn's >=16-byte stride requirement with stride=24 vec4<f16>.

enable f16;
enable subgroups;
enable chromium_experimental_subgroup_matrix;

struct NnStageParams {
  numVerts: u32,
  numGroups: u32,
  wgStride: u32,
  poolBuckets: u32,
  maxLogScale: f32,
  indexed: u32,
  deterministic: u32,
  reserved: u32,
}

const F32_TINY: f32 = 1.17549435e-38;
const LN_EPS: f32 = 1e-5;
const INV_SQRT2: f32 = 0.7071067811865475;

const WV_ENC0_W: u32 = 0u;
const WV_ENC0_B: u32 = 216u;
const WV_ENC2_W: u32 = 240u;
const WV_ENC2_B: u32 = 2544u;
const WV_NORM1_W: u32 = 2568u;
const WV_NORM1_B: u32 = 2592u;

const WV_PROJ_W: u32 = 2616u;
const WV_PROJ_B: u32 = 4920u;
const WV_NORM2_W: u32 = 4944u;
const WV_NORM2_B: u32 = 4968u;
const WV_MLP0_W: u32 = 4992u;
const WV_MLP0_B: u32 = 14208u;
const WV_MLP2_W: u32 = 14304u;
const WV_MLP2_B: u32 = 23520u;
const WV_OUTNORM_W: u32 = 23544u;
const WV_OUTNORM_B: u32 = 23568u;
const WV_DIR0_W: u32 = 23592u;
const WV_DIR0_B: u32 = 25896u;
const WV_DIR2_W: u32 = 25920u;
const WV_DIR2_B: u32 = 26016u;

// Appended 8x96 (192 vec4<f16> each) broadcasted bias tiles for subgroupMatrixLoad
const WV_BIAS_ENC2: u32 = 28418u;
const WV_BIAS_PROJ: u32 = 28610u;
const WV_BIAS_MLP0: u32 = 28802u;

fn soft_clip(x: f32) -> f32 {
  return 10.0 * tanh(clamp(x * 0.1, -20.0, 20.0));
}

fn silu4(x: vec4<f32>) -> vec4<f32> {
  return x / (vec4<f32>(1.0) + exp(-clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0))));
}

fn erf_approx4(x: vec4<f32>) -> vec4<f32> {
  let signVal = select(vec4<f32>(1.0), vec4<f32>(-1.0), x < vec4<f32>(0.0));
  let ax = abs(x);
  let t = vec4<f32>(1.0) / (vec4<f32>(1.0) + 0.3275911 * ax);
  let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return signVal * (vec4<f32>(1.0) - poly * exp(-ax * ax));
}

fn gelu_exact4(x: vec4<f32>) -> vec4<f32> {
  return 0.5 * x * (vec4<f32>(1.0) + erf_approx4(x * INV_SQRT2));
}

// ============================================================================
// 0. nn_encode_fast: 128 threads (4 SGs x 4x3 tiles/SG)
// ============================================================================
@group(0) @binding(0) var<uniform> encParams: NnStageParams;
@group(0) @binding(1) var<storage, read> encRawGrad: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> encHistGrad: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> encHistUpd: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> encCandPin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> encGroupState: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> encWeights: array<vec4<f16>, 29570>;
@group(0) @binding(7) var<storage, read_write> encH0AndV: array<vec4<f16>>;

var<workgroup> sEncFeat: array<f32, 288>;      // 1152 B
var<workgroup> sEncA: array<vec4<f16>, 832>;   // 32 x 26 vec4<f16> (6656 B)
var<workgroup> sEncRed: array<vec2<f32>, 128>; // 1024 B

fn enc_reduce_mean(tx: u32, ty: u32, v: vec2<f32>) -> vec2<f32> {
  let r = ty * 8u;
  sEncRed[r + tx] = v;
  workgroupBarrier();
  let sum = sEncRed[r] + sEncRed[r + 1u] + sEncRed[r + 2u] + sEncRed[r + 3u]
          + sEncRed[r + 4u] + sEncRed[r + 5u] + sEncRed[r + 6u] + sEncRed[r + 7u];
  workgroupBarrier();
  return sum * (1.0 / 96.0);
}

@compute @workgroup_size(128)
fn nn_encode_fast(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
  @builtin(subgroup_id) sg: u32,
) {
  let baseVid = wgId.x * 32u;
  if (baseVid >= encParams.numVerts) { return; }
  if ((bitcast<u32>(encCandPin[baseVid].w) & 0x8000u) != 0u) { return; }

  let tx = tid & 7u;
  let ty = tid >> 3u;
  let c0 = tx * 3u;
  let vBase = ty * 2u;
  let vid0 = baseVid + vBase;

  if (tid < 32u) {
    let vid = baseVid + tid;
    let fOff = tid * 9u;
    var activeVert = false;
    var flags = 0u;
    if (vid < encParams.numVerts) {
      flags = bitcast<u32>(encCandPin[vid].w);
      activeVert = (flags & 0x8000u) == 0u;
    }
    if (activeVert) {
      let isPinned = (flags & 1u) != 0u;
      let g = (flags >> 1u) & 0x3fffu;
      let gs = encGroupState[g];
      let invRms = 1.0 / gs.w;
      let rg = encRawGrad[vid].xyz;
      let hg = select(encHistGrad[vid].xyz, vec3<f32>(0.0), isPinned);
      let hu = select(encHistUpd[vid].xyz, vec3<f32>(0.0), isPinned);
      let s0 = max(exp(gs.x), F32_TINY);
      let s1 = max(exp(gs.y), F32_TINY);
      let s2 = max(exp(gs.z), F32_TINY);
      sEncFeat[fOff + 0u] = soft_clip(rg.x * invRms);
      sEncFeat[fOff + 1u] = soft_clip(rg.y * invRms);
      sEncFeat[fOff + 2u] = soft_clip(rg.z * invRms);
      sEncFeat[fOff + 3u] = soft_clip(hg.x * invRms);
      sEncFeat[fOff + 4u] = soft_clip(hg.y * invRms);
      sEncFeat[fOff + 5u] = soft_clip(hg.z * invRms);
      sEncFeat[fOff + 6u] = soft_clip(hu.x / s0);
      sEncFeat[fOff + 7u] = soft_clip(hu.y / s1);
      sEncFeat[fOff + 8u] = soft_clip(hu.z / s2);
    } else {
      for (var k = 0u; k < 9u; k = k + 1u) { sEncFeat[fOff + k] = 0.0; }
    }
  }
  workgroupBarrier();

  let b0A = vec4<f32>(encWeights[WV_ENC0_B + c0]);
  let b0B = vec4<f32>(encWeights[WV_ENC0_B + c0 + 1u]);
  let b0C = vec4<f32>(encWeights[WV_ENC0_B + c0 + 2u]);
  var tA0 = b0A; var tB0 = b0B; var tC0 = b0C;
  var tA1 = b0A; var tB1 = b0B; var tC1 = b0C;
  let f0 = (vBase + 0u) * 9u;
  let f1 = (vBase + 1u) * 9u;
  for (var k = 0u; k < 9u; k = k + 1u) {
    let wA = vec4<f32>(encWeights[WV_ENC0_W + k * 24u + c0]);
    let wB = vec4<f32>(encWeights[WV_ENC0_W + k * 24u + c0 + 1u]);
    let wC = vec4<f32>(encWeights[WV_ENC0_W + k * 24u + c0 + 2u]);
    let x0 = vec4<f32>(sEncFeat[f0 + k]);
    let x1 = vec4<f32>(sEncFeat[f1 + k]);
    tA0 = fma(x0, wA, tA0); tB0 = fma(x0, wB, tB0); tC0 = fma(x0, wC, tC0);
    tA1 = fma(x1, wA, tA1); tB1 = fma(x1, wB, tB1); tC1 = fma(x1, wC, tC1);
  }
  let pos = ty * 52u + c0;
  sEncA[pos] = vec4<f16>(silu4(tA0)); sEncA[pos + 1u] = vec4<f16>(silu4(tB0)); sEncA[pos + 2u] = vec4<f16>(silu4(tC0));
  sEncA[pos + 26u] = vec4<f16>(silu4(tA1)); sEncA[pos + 27u] = vec4<f16>(silu4(tB1)); sEncA[pos + 28u] = vec4<f16>(silu4(tC1));
  workgroupBarrier();

  let n0 = sg * 6u;
  let bOff = WV_BIAS_ENC2 + n0;
  var c00 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&encWeights, bOff + 0u, 24u); var c10 = c00; var c20 = c00; var c30 = c00;
  var c01 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&encWeights, bOff + 2u, 24u); var c11 = c01; var c21 = c01; var c31 = c01;
  var c02 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&encWeights, bOff + 4u, 24u); var c12 = c02; var c22 = c02; var c32 = c02;

  let wBase = WV_ENC2_W + n0;
  for (var k = 0u; k < 24u; k += 2u) {
    let a0 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>, row_major>(&sEncA, 0u + k, 26u);
    let a1 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>, row_major>(&sEncA, 208u + k, 26u);
    let a2 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>, row_major>(&sEncA, 416u + k, 26u);
    let a3 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>, row_major>(&sEncA, 624u + k, 26u);
    let off = wBase + k * 96u;
    let b0 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&encWeights, off + 0u, 24u);
    let b1 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&encWeights, off + 2u, 24u);
    let b2 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&encWeights, off + 4u, 24u);
    c00 = subgroupMatrixMultiplyAccumulate(a0, b0, c00); c01 = subgroupMatrixMultiplyAccumulate(a0, b1, c01); c02 = subgroupMatrixMultiplyAccumulate(a0, b2, c02);
    c10 = subgroupMatrixMultiplyAccumulate(a1, b0, c10); c11 = subgroupMatrixMultiplyAccumulate(a1, b1, c11); c12 = subgroupMatrixMultiplyAccumulate(a1, b2, c12);
    c20 = subgroupMatrixMultiplyAccumulate(a2, b0, c20); c21 = subgroupMatrixMultiplyAccumulate(a2, b1, c21); c22 = subgroupMatrixMultiplyAccumulate(a2, b2, c22);
    c30 = subgroupMatrixMultiplyAccumulate(a3, b0, c30); c31 = subgroupMatrixMultiplyAccumulate(a3, b1, c31); c32 = subgroupMatrixMultiplyAccumulate(a3, b2, c32);
  }
  workgroupBarrier();
  subgroupMatrixStore<row_major>(&sEncA, 0u + n0 + 0u, c00, 26u);   subgroupMatrixStore<row_major>(&sEncA, 0u + n0 + 2u, c01, 26u);   subgroupMatrixStore<row_major>(&sEncA, 0u + n0 + 4u, c02, 26u);
  subgroupMatrixStore<row_major>(&sEncA, 208u + n0 + 0u, c10, 26u); subgroupMatrixStore<row_major>(&sEncA, 208u + n0 + 2u, c11, 26u); subgroupMatrixStore<row_major>(&sEncA, 208u + n0 + 4u, c12, 26u);
  subgroupMatrixStore<row_major>(&sEncA, 416u + n0 + 0u, c20, 26u); subgroupMatrixStore<row_major>(&sEncA, 416u + n0 + 2u, c21, 26u); subgroupMatrixStore<row_major>(&sEncA, 416u + n0 + 4u, c22, 26u);
  subgroupMatrixStore<row_major>(&sEncA, 624u + n0 + 0u, c30, 26u); subgroupMatrixStore<row_major>(&sEncA, 624u + n0 + 2u, c31, 26u); subgroupMatrixStore<row_major>(&sEncA, 624u + n0 + 4u, c32, 26u);
  workgroupBarrier();

  let eA0 = sEncA[pos]; let eB0 = sEncA[pos + 1u]; let eC0 = sEncA[pos + 2u];
  let eA1 = sEncA[pos + 26u]; let eB1 = sEncA[pos + 27u]; let eC1 = sEncA[pos + 28u];
  let hA0 = vec4<f32>(eA0); let hB0 = vec4<f32>(eB0); let hC0 = vec4<f32>(eC0);
  let hA1 = vec4<f32>(eA1); let hB1 = vec4<f32>(eB1); let hC1 = vec4<f32>(eC1);
  let ones = vec4<f32>(1.0);
  let mean = enc_reduce_mean(tx, ty, vec2<f32>(dot(hA0 + hB0 + hC0, ones), dot(hA1 + hB1 + hC1, ones)));
  let dA0 = hA0 - mean.x; let dB0 = hB0 - mean.x; let dC0 = hC0 - mean.x;
  let dA1 = hA1 - mean.y; let dB1 = hB1 - mean.y; let dC1 = hC1 - mean.y;
  let variance = enc_reduce_mean(tx, ty, vec2<f32>(
    dot(dA0, dA0) + dot(dB0, dB0) + dot(dC0, dC0),
    dot(dA1, dA1) + dot(dB1, dB1) + dot(dC1, dC1),
  ));
  let inv = inverseSqrt(variance + vec2<f32>(LN_EPS));
  let nwA = vec4<f32>(encWeights[WV_NORM1_W + c0]); let nbA = vec4<f32>(encWeights[WV_NORM1_B + c0]);
  let nwB = vec4<f32>(encWeights[WV_NORM1_W + c0 + 1u]); let nbB = vec4<f32>(encWeights[WV_NORM1_B + c0 + 1u]);
  let nwC = vec4<f32>(encWeights[WV_NORM1_W + c0 + 2u]); let nbC = vec4<f32>(encWeights[WV_NORM1_B + c0 + 2u]);
  let vBufBase = encParams.numVerts * 24u;
  if (vid0 < encParams.numVerts) {
    let o = vid0 * 24u + c0;
    encH0AndV[o] = eA0; encH0AndV[o + 1u] = eB0; encH0AndV[o + 2u] = eC0;
    encH0AndV[vBufBase + o] = vec4<f16>(dA0 * inv.x * nwA + nbA);
    encH0AndV[vBufBase + o + 1u] = vec4<f16>(dB0 * inv.x * nwB + nbB);
    encH0AndV[vBufBase + o + 2u] = vec4<f16>(dC0 * inv.x * nwC + nbC);
  }
  if (vid0 + 1u < encParams.numVerts) {
    let o = (vid0 + 1u) * 24u + c0;
    encH0AndV[o] = eA1; encH0AndV[o + 1u] = eB1; encH0AndV[o + 2u] = eC1;
    encH0AndV[vBufBase + o] = vec4<f16>(dA1 * inv.y * nwA + nbA);
    encH0AndV[vBufBase + o + 1u] = vec4<f16>(dB1 * inv.y * nwB + nbB);
    encH0AndV[vBufBase + o + 2u] = vec4<f16>(dC1 * inv.y * nwC + nbC);
  }
}

// ============================================================================
// 1. nn_update_main: agg_nbr12 + proj + norm2 + 4x(mlp0+GELU+mlp2) + outnorm + pool -> nnZ
//    128 threads (2x2 SGs, 2x6 tiles/SG), tgMem = 6144 + 6656 + 3072 = 15872 B (<= 16384 B).
// ============================================================================
@group(0) @binding(0) var<uniform> uParams: NnStageParams;
@group(0) @binding(1) var<storage, read> uH0AndV: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> uGraphRowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> uGraphColIdx: array<u32>;
@group(0) @binding(4) var<storage, read> uCandPin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> uWeights: array<vec4<f16>, 29570>;
@group(0) @binding(6) var<storage, read_write> uNnZ: array<vec4<f16>>;
@group(0) @binding(7) var<storage, read_write> uPoolBuckets: array<atomic<u32>>;

var<workgroup> sN2: array<vec4<f16>, 768>;    // 32 x 24 vec4<f16> (6144 B)
var<workgroup> sH: array<vec4<f16>, 832>;     // 32 x 26 vec4<f16> (6656 B)
var<workgroup> sRed: array<vec4<f32>, 192>;   // 3072 B -> Total = 15872 B

fn upd_reduce_mean(tx: u32, ty: u32, v: vec2<f32>) -> vec2<f32> {
  let r = ty * 8u;
  sRed[r + tx] = vec4<f32>(v, 0.0, 0.0);
  workgroupBarrier();
  let sum = sRed[r].xy + sRed[r + 1u].xy + sRed[r + 2u].xy + sRed[r + 3u].xy
          + sRed[r + 4u].xy + sRed[r + 5u].xy + sRed[r + 6u].xy + sRed[r + 7u].xy;
  workgroupBarrier();
  return sum * (1.0 / 96.0);
}

fn upd_atomic_add_pool(idx: u32, delta: f32) {
  if (uParams.deterministic != 0u) {
    atomicStore(&uPoolBuckets[idx], bitcast<u32>(delta));
    return;
  }
  if (delta == 0.0) { return; }
  var oldBits = atomicLoad(&uPoolBuckets[idx]);
  loop {
    let nextBits = bitcast<u32>(bitcast<f32>(oldBits) + delta);
    let res = atomicCompareExchangeWeak(&uPoolBuckets[idx], oldBits, nextBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn agg_nbr12_sH(vid: u32, col0: u32, vBase: u32, dstOff: u32) {
  if (vid >= uParams.numVerts) {
    sH[dstOff] = vec4<f16>(0.0h);
    sH[dstOff + 1u] = vec4<f16>(0.0h);
    sH[dstOff + 2u] = vec4<f16>(0.0h);
    return;
  }
  let rStart = uGraphRowPtr[vid];
  let rEnd = uGraphRowPtr[vid + 1u];
  let invDeg = 1.0 / f32(max(rEnd - rStart, 1u));
  var s0 = vec4<f32>(0.0);
  var s1 = vec4<f32>(0.0);
  var s2 = vec4<f32>(0.0);
  for (var e = rStart; e < rEnd; e = e + 1u) {
    let off = vBase + uGraphColIdx[e] * 24u + col0;
    s0 = s0 + vec4<f32>(uH0AndV[off]);
    s1 = s1 + vec4<f32>(uH0AndV[off + 1u]);
    s2 = s2 + vec4<f32>(uH0AndV[off + 2u]);
  }
  sH[dstOff] = vec4<f16>(s0 * invDeg);
  sH[dstOff + 1u] = vec4<f16>(s1 * invDeg);
  sH[dstOff + 2u] = vec4<f16>(s2 * invDeg);
}

@compute @workgroup_size(128)
fn nn_update_main(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
  @builtin(subgroup_id) sg: u32,
) {
  let baseVid = wgId.x * 32u;
  if (baseVid >= uParams.numVerts) { return; }
  if ((bitcast<u32>(uCandPin[baseVid].w) & 0x8000u) != 0u) { return; }

  let tx = tid & 7u;
  let ty = tid >> 3u;
  let c0 = tx * 3u;
  let vBase = uParams.numVerts * 24u;
  let vid0 = baseVid + ty * 2u;
  let pos = ty * 52u + c0;

  agg_nbr12_sH(vid0 + 0u, c0, vBase, pos);
  agg_nbr12_sH(vid0 + 1u, c0, vBase, pos + 26u);
  workgroupBarrier();

  let sR0 = (sg >> 1u) * 416u;
  let n0 = (sg & 1u) * 12u;
  {
    let bOff = WV_BIAS_PROJ + n0;
    var c00 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&uWeights, bOff + 0u, 24u);  var c10 = c00;
    var c01 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&uWeights, bOff + 2u, 24u);  var c11 = c01;
    var c02 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&uWeights, bOff + 4u, 24u);  var c12 = c02;
    var c03 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&uWeights, bOff + 6u, 24u);  var c13 = c03;
    var c04 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&uWeights, bOff + 8u, 24u);  var c14 = c04;
    var c05 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&uWeights, bOff + 10u, 24u); var c15 = c05;
    let wBase = WV_PROJ_W + n0;
    for (var k = 0u; k < 24u; k += 2u) {
      let a0 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>, row_major>(&sH, sR0 + k, 26u);
      let a1 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>, row_major>(&sH, sR0 + 208u + k, 26u);
      let off = wBase + k * 96u;
      let b0 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 0u, 24u);
      let b1 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 2u, 24u);
      let b2 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 4u, 24u);
      let b3 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 6u, 24u);
      let b4 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 8u, 24u);
      let b5 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 10u, 24u);
      c00 = subgroupMatrixMultiplyAccumulate(a0, b0, c00); c01 = subgroupMatrixMultiplyAccumulate(a0, b1, c01);
      c02 = subgroupMatrixMultiplyAccumulate(a0, b2, c02); c03 = subgroupMatrixMultiplyAccumulate(a0, b3, c03);
      c04 = subgroupMatrixMultiplyAccumulate(a0, b4, c04); c05 = subgroupMatrixMultiplyAccumulate(a0, b5, c05);
      c10 = subgroupMatrixMultiplyAccumulate(a1, b0, c10); c11 = subgroupMatrixMultiplyAccumulate(a1, b1, c11);
      c12 = subgroupMatrixMultiplyAccumulate(a1, b2, c12); c13 = subgroupMatrixMultiplyAccumulate(a1, b3, c13);
      c14 = subgroupMatrixMultiplyAccumulate(a1, b4, c14); c15 = subgroupMatrixMultiplyAccumulate(a1, b5, c15);
    }
    workgroupBarrier();
    subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 0u, c00, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 2u, c01, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 4u, c02, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 6u, c03, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 8u, c04, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 10u, c05, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 0u, c10, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 2u, c11, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 4u, c12, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 6u, c13, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 8u, c14, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 10u, c15, 26u);
  }
  workgroupBarrier();

  var rA0 = vec4<f32>(sH[pos]); var rB0 = vec4<f32>(sH[pos + 1u]); var rC0 = vec4<f32>(sH[pos + 2u]);
  var rA1 = vec4<f32>(sH[pos + 26u]); var rB1 = vec4<f32>(sH[pos + 27u]); var rC1 = vec4<f32>(sH[pos + 28u]);
  let o0 = vid0 * 24u + c0;
  let o1 = (vid0 + 1u) * 24u + c0;
  if (vid0 < uParams.numVerts) {
    rA0 = rA0 + vec4<f32>(uH0AndV[o0]); rB0 = rB0 + vec4<f32>(uH0AndV[o0 + 1u]); rC0 = rC0 + vec4<f32>(uH0AndV[o0 + 2u]);
  }
  if (vid0 + 1u < uParams.numVerts) {
    rA1 = rA1 + vec4<f32>(uH0AndV[o1]); rB1 = rB1 + vec4<f32>(uH0AndV[o1 + 1u]); rC1 = rC1 + vec4<f32>(uH0AndV[o1 + 2u]);
  }

  let ones = vec4<f32>(1.0);
  {
    let meanR = upd_reduce_mean(tx, ty, vec2<f32>(dot(rA0 + rB0 + rC0, ones), dot(rA1 + rB1 + rC1, ones)));
    let da0 = rA0 - meanR.x; let db0 = rB0 - meanR.x; let dc0 = rC0 - meanR.x;
    let da1 = rA1 - meanR.y; let db1 = rB1 - meanR.y; let dc1 = rC1 - meanR.y;
    let varR = upd_reduce_mean(tx, ty, vec2<f32>(
      dot(da0, da0) + dot(db0, db0) + dot(dc0, dc0),
      dot(da1, da1) + dot(db1, db1) + dot(dc1, dc1),
    ));
    let iR = inverseSqrt(varR + vec2<f32>(LN_EPS));
    let nwA = vec4<f32>(uWeights[WV_NORM2_W + c0]); let nbA = vec4<f32>(uWeights[WV_NORM2_B + c0]);
    let nwB = vec4<f32>(uWeights[WV_NORM2_W + c0 + 1u]); let nbB = vec4<f32>(uWeights[WV_NORM2_B + c0 + 1u]);
    let nwC = vec4<f32>(uWeights[WV_NORM2_W + c0 + 2u]); let nbC = vec4<f32>(uWeights[WV_NORM2_B + c0 + 2u]);
    let n2Pos = ty * 48u + c0;
    sN2[n2Pos] = vec4<f16>(da0 * iR.x * nwA + nbA);
    sN2[n2Pos + 1u] = vec4<f16>(db0 * iR.x * nwB + nbB);
    sN2[n2Pos + 2u] = vec4<f16>(dc0 * iR.x * nwC + nbC);
    sN2[n2Pos + 24u] = vec4<f16>(da1 * iR.y * nwA + nbA);
    sN2[n2Pos + 25u] = vec4<f16>(db1 * iR.y * nwB + nbB);
    sN2[n2Pos + 26u] = vec4<f16>(dc1 * iR.y * nwC + nbC);
  }
  workgroupBarrier();

  let bmA = vec4<f32>(uWeights[WV_MLP2_B + c0]);
  let bmB = vec4<f32>(uWeights[WV_MLP2_B + c0 + 1u]);
  let bmC = vec4<f32>(uWeights[WV_MLP2_B + c0 + 2u]);
  rA0 = rA0 + bmA; rB0 = rB0 + bmB; rC0 = rC0 + bmC;
  rA1 = rA1 + bmA; rB1 = rB1 + bmB; rC1 = rC1 + bmC;

  let sN2R0 = (sg >> 1u) * 384u;
  for (var slice = 0u; slice < 4u; slice = slice + 1u) {
    let bOff = WV_BIAS_MLP0 + slice * 192u + n0;
    var c00 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&uWeights, bOff + 0u, 24u);  var c10 = c00;
    var c01 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&uWeights, bOff + 2u, 24u);  var c11 = c01;
    var c02 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&uWeights, bOff + 4u, 24u);  var c12 = c02;
    var c03 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&uWeights, bOff + 6u, 24u);  var c13 = c03;
    var c04 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&uWeights, bOff + 8u, 24u);  var c14 = c04;
    var c05 = subgroupMatrixLoad<subgroup_matrix_result<f16, 8, 8>, row_major>(&uWeights, bOff + 10u, 24u); var c15 = c05;
    let w0Base = WV_MLP0_W + slice * 2304u + n0;
    for (var k = 0u; k < 24u; k += 2u) {
      let a0 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>, row_major>(&sN2, sN2R0 + k, 24u);
      let a1 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>, row_major>(&sN2, sN2R0 + 192u + k, 24u);
      let off = w0Base + k * 96u;
      let b0 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 0u, 24u);
      let b1 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 2u, 24u);
      let b2 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 4u, 24u);
      let b3 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 6u, 24u);
      let b4 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 8u, 24u);
      let b5 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 10u, 24u);
      c00 = subgroupMatrixMultiplyAccumulate(a0, b0, c00); c01 = subgroupMatrixMultiplyAccumulate(a0, b1, c01);
      c02 = subgroupMatrixMultiplyAccumulate(a0, b2, c02); c03 = subgroupMatrixMultiplyAccumulate(a0, b3, c03);
      c04 = subgroupMatrixMultiplyAccumulate(a0, b4, c04); c05 = subgroupMatrixMultiplyAccumulate(a0, b5, c05);
      c10 = subgroupMatrixMultiplyAccumulate(a1, b0, c10); c11 = subgroupMatrixMultiplyAccumulate(a1, b1, c11);
      c12 = subgroupMatrixMultiplyAccumulate(a1, b2, c12); c13 = subgroupMatrixMultiplyAccumulate(a1, b3, c13);
      c14 = subgroupMatrixMultiplyAccumulate(a1, b4, c14); c15 = subgroupMatrixMultiplyAccumulate(a1, b5, c15);
    }
    if (slice > 0u) { workgroupBarrier(); }
    subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 0u, c00, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 2u, c01, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 4u, c02, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 6u, c03, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 8u, c04, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 10u, c05, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 0u, c10, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 2u, c11, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 4u, c12, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 6u, c13, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 8u, c14, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 10u, c15, 26u);
    workgroupBarrier();

    for (var j = 0u; j < 6u; j = j + 1u) {
      let idx = pos + select(j, j + 23u, j >= 3u);
      sH[idx] = vec4<f16>(gelu_exact4(vec4<f32>(sH[idx])));
    }
    workgroupBarrier();

    c00 = subgroup_matrix_result<f16, 8, 8>(); c01 = c00; c02 = c00; c03 = c00; c04 = c00; c05 = c00;
    c10 = c00; c11 = c00; c12 = c00; c13 = c00; c14 = c00; c15 = c00;
    let w2Base = WV_MLP2_W + slice * 2304u + n0;
    for (var k = 0u; k < 24u; k += 2u) {
      let a0 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>, row_major>(&sH, sR0 + k, 26u);
      let a1 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>, row_major>(&sH, sR0 + 208u + k, 26u);
      let off = w2Base + k * 96u;
      let b0 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 0u, 24u);
      let b1 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 2u, 24u);
      let b2 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 4u, 24u);
      let b3 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 6u, 24u);
      let b4 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 8u, 24u);
      let b5 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, row_major>(&uWeights, off + 10u, 24u);
      c00 = subgroupMatrixMultiplyAccumulate(a0, b0, c00); c01 = subgroupMatrixMultiplyAccumulate(a0, b1, c01);
      c02 = subgroupMatrixMultiplyAccumulate(a0, b2, c02); c03 = subgroupMatrixMultiplyAccumulate(a0, b3, c03);
      c04 = subgroupMatrixMultiplyAccumulate(a0, b4, c04); c05 = subgroupMatrixMultiplyAccumulate(a0, b5, c05);
      c10 = subgroupMatrixMultiplyAccumulate(a1, b0, c10); c11 = subgroupMatrixMultiplyAccumulate(a1, b1, c11);
      c12 = subgroupMatrixMultiplyAccumulate(a1, b2, c12); c13 = subgroupMatrixMultiplyAccumulate(a1, b3, c13);
      c14 = subgroupMatrixMultiplyAccumulate(a1, b4, c14); c15 = subgroupMatrixMultiplyAccumulate(a1, b5, c15);
    }
    workgroupBarrier();
    subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 0u, c00, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 2u, c01, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 4u, c02, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 6u, c03, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 8u, c04, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + n0 + 10u, c05, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 0u, c10, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 2u, c11, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 4u, c12, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 6u, c13, 26u);
    subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 8u, c14, 26u);  subgroupMatrixStore<row_major>(&sH, sR0 + 208u + n0 + 10u, c15, 26u);
    workgroupBarrier();
    rA0 = rA0 + vec4<f32>(sH[pos]); rB0 = rB0 + vec4<f32>(sH[pos + 1u]); rC0 = rC0 + vec4<f32>(sH[pos + 2u]);
    rA1 = rA1 + vec4<f32>(sH[pos + 26u]); rB1 = rB1 + vec4<f32>(sH[pos + 27u]); rC1 = rC1 + vec4<f32>(sH[pos + 28u]);
  }

  let meanX = upd_reduce_mean(tx, ty, vec2<f32>(dot(rA0 + rB0 + rC0, ones), dot(rA1 + rB1 + rC1, ones)));
  let xa0 = rA0 - meanX.x; let xb0 = rB0 - meanX.x; let xc0 = rC0 - meanX.x;
  let xa1 = rA1 - meanX.y; let xb1 = rB1 - meanX.y; let xc1 = rC1 - meanX.y;
  let varX = upd_reduce_mean(tx, ty, vec2<f32>(
    dot(xa0, xa0) + dot(xb0, xb0) + dot(xc0, xc0),
    dot(xa1, xa1) + dot(xb1, xb1) + dot(xc1, xc1),
  ));
  let iX = inverseSqrt(varX + vec2<f32>(LN_EPS));
  let owA = vec4<f32>(uWeights[WV_OUTNORM_W + c0]); let obA = vec4<f32>(uWeights[WV_OUTNORM_B + c0]);
  let owB = vec4<f32>(uWeights[WV_OUTNORM_W + c0 + 1u]); let obB = vec4<f32>(uWeights[WV_OUTNORM_B + c0 + 1u]);
  let owC = vec4<f32>(uWeights[WV_OUTNORM_W + c0 + 2u]); let obC = vec4<f32>(uWeights[WV_OUTNORM_B + c0 + 2u]);
  let zA0 = xa0 * iX.x * owA + obA; let zB0 = xb0 * iX.x * owB + obB; let zC0 = xc0 * iX.x * owC + obC;
  let zA1 = xa1 * iX.y * owA + obA; let zB1 = xb1 * iX.y * owB + obB; let zC1 = xc1 * iX.y * owC + obC;

  uNnZ[o0] = vec4<f16>(zA0); uNnZ[o0 + 1u] = vec4<f16>(zB0); uNnZ[o0 + 2u] = vec4<f16>(zC0);
  uNnZ[o1] = vec4<f16>(zA1); uNnZ[o1 + 1u] = vec4<f16>(zB1); uNnZ[o1 + 2u] = vec4<f16>(zC1);

  let bucket = (baseVid >> 5u) % uParams.poolBuckets;
  if (uParams.indexed != 0u) {
    let f0 = bitcast<u32>(uCandPin[vid0].w);
    if (vid0 < uParams.numVerts && (f0 & 0x8000u) == 0u) {
      let g0 = (f0 >> 1u) & 0x3fffu;
      let slot0 = select(g0 * uParams.poolBuckets + bucket, vid0, uParams.deterministic != 0u);
      let dst0 = slot0 * 96u + c0 * 4u;
      for (var lane = 0u; lane < 4u; lane = lane + 1u) {
        upd_atomic_add_pool(dst0 + lane, zA0[lane]);
        upd_atomic_add_pool(dst0 + 4u + lane, zB0[lane]);
        upd_atomic_add_pool(dst0 + 8u + lane, zC0[lane]);
      }
    }
    let f1 = bitcast<u32>(uCandPin[vid0 + 1u].w);
    if (vid0 + 1u < uParams.numVerts && (f1 & 0x8000u) == 0u) {
      let g1 = (f1 >> 1u) & 0x3fffu;
      let slot1 = select(g1 * uParams.poolBuckets + bucket, vid0 + 1u, uParams.deterministic != 0u);
      let dst1 = slot1 * 96u + c0 * 4u;
      for (var lane = 0u; lane < 4u; lane = lane + 1u) {
        upd_atomic_add_pool(dst1 + lane, zA1[lane]);
        upd_atomic_add_pool(dst1 + 4u + lane, zB1[lane]);
        upd_atomic_add_pool(dst1 + 8u + lane, zC1[lane]);
      }
    }
    return;
  }

  var sumA = vec4<f32>(0.0); var sumB = vec4<f32>(0.0); var sumC = vec4<f32>(0.0);
  if (vid0 < uParams.numVerts && (bitcast<u32>(uCandPin[vid0].w) & 0x8000u) == 0u) {
    sumA = sumA + zA0; sumB = sumB + zB0; sumC = sumC + zC0;
  }
  if (vid0 + 1u < uParams.numVerts && (bitcast<u32>(uCandPin[vid0 + 1u].w) & 0x8000u) == 0u) {
    sumA = sumA + zA1; sumB = sumB + zB1; sumC = sumC + zC1;
  }
  if (ty >= 8u) {
    let r = (ty - 8u) * 24u + c0;
    sRed[r] = sumA; sRed[r + 1u] = sumB; sRed[r + 2u] = sumC;
  }
  workgroupBarrier();
  if (ty < 8u) {
    let r = ty * 24u + c0;
    sumA = sumA + sRed[r]; sumB = sumB + sRed[r + 1u]; sumC = sumC + sRed[r + 2u];
  }
  workgroupBarrier();
  if (ty >= 4u && ty < 8u) {
    let r = (ty - 4u) * 24u + c0;
    sRed[r] = sumA; sRed[r + 1u] = sumB; sRed[r + 2u] = sumC;
  }
  workgroupBarrier();
  if (ty < 4u) {
    let r = ty * 24u + c0;
    sumA = sumA + sRed[r]; sumB = sumB + sRed[r + 1u]; sumC = sumC + sRed[r + 2u];
    if (ty >= 2u) {
      let w = (ty + 2u) * 24u + c0;
      sRed[w] = sumA; sRed[w + 1u] = sumB; sRed[w + 2u] = sumC;
    }
  }
  workgroupBarrier();
  if (ty < 2u) {
    let r = (ty + 4u) * 24u + c0;
    sumA = sumA + sRed[r]; sumB = sumB + sRed[r + 1u]; sumC = sumC + sRed[r + 2u];
    if (ty == 1u) {
      sRed[c0] = sumA; sRed[c0 + 1u] = sumB; sRed[c0 + 2u] = sumC;
    }
  }
  workgroupBarrier();
  if (ty == 0u) {
    let tA = sumA + sRed[c0];
    let tB = sumB + sRed[c0 + 1u];
    let tC = sumC + sRed[c0 + 2u];
    let g0 = (bitcast<u32>(uCandPin[baseVid].w) >> 1u) & 0x3fffu;
    let slot = select(g0 * uParams.poolBuckets + bucket, baseVid / 32u, uParams.deterministic != 0u);
    let bIdx = slot * 96u + c0 * 4u;
    upd_atomic_add_pool(bIdx + 0u, tA.x); upd_atomic_add_pool(bIdx + 1u, tA.y);
    upd_atomic_add_pool(bIdx + 2u, tA.z); upd_atomic_add_pool(bIdx + 3u, tA.w);
    upd_atomic_add_pool(bIdx + 4u, tB.x); upd_atomic_add_pool(bIdx + 5u, tB.y);
    upd_atomic_add_pool(bIdx + 6u, tB.z); upd_atomic_add_pool(bIdx + 7u, tB.w);
    upd_atomic_add_pool(bIdx + 8u, tC.x); upd_atomic_add_pool(bIdx + 9u, tC.y);
    upd_atomic_add_pool(bIdx + 10u, tC.z); upd_atomic_add_pool(bIdx + 11u, tC.w);
  }
}

// ============================================================================
// 2. nn_update_dir: Pure dir0 (4v/thread exact scalar FP16 FMA) + dir2 + tanh
//    Reads row-major WV_DIR0_W directly from NeDO.cpp's packed weights.
// ============================================================================
@group(0) @binding(0) var<uniform> dParams: NnStageParams;
@group(0) @binding(1) var<storage, read> dNnZ: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> dCandPin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> dWeights: array<vec4<f16>, 29570>;
@group(0) @binding(4) var<storage, read_write> dDirection: array<vec4<f32>>;

var<workgroup> sDirRed: array<vec4<f32>, 256>; // 4096 B

fn dir2_dot12(c0: u32, a: vec4<f16>, b: vec4<f16>, c: vec4<f16>) -> vec3<f32> {
  let pA = silu4(vec4<f32>(a));
  let pB = silu4(vec4<f32>(b));
  let pC = silu4(vec4<f32>(c));
  let wBase = WV_DIR2_W + c0 * 4u;
  return pA.x * vec4<f32>(dWeights[wBase + 0u]).xyz
       + pA.y * vec4<f32>(dWeights[wBase + 1u]).xyz
       + pA.z * vec4<f32>(dWeights[wBase + 2u]).xyz
       + pA.w * vec4<f32>(dWeights[wBase + 3u]).xyz
       + pB.x * vec4<f32>(dWeights[wBase + 4u]).xyz
       + pB.y * vec4<f32>(dWeights[wBase + 5u]).xyz
       + pB.z * vec4<f32>(dWeights[wBase + 6u]).xyz
       + pB.w * vec4<f32>(dWeights[wBase + 7u]).xyz
       + pC.x * vec4<f32>(dWeights[wBase + 8u]).xyz
       + pC.y * vec4<f32>(dWeights[wBase + 9u]).xyz
       + pC.z * vec4<f32>(dWeights[wBase + 10u]).xyz
       + pC.w * vec4<f32>(dWeights[wBase + 11u]).xyz;
}

@compute @workgroup_size(64)
fn nn_update_dir(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let baseVid = wgId.x * 32u;
  if (baseVid >= dParams.numVerts) { return; }
  if ((bitcast<u32>(dCandPin[baseVid].w) & 0x8000u) != 0u) { return; }

  let tx = tid & 7u;
  let ty = tid >> 3u;
  let c0 = tx * 3u;
  let vid0 = baseVid + ty * 4u;

  var a0 = dWeights[WV_DIR0_B + c0]; var b0 = dWeights[WV_DIR0_B + c0 + 1u]; var c0v = dWeights[WV_DIR0_B + c0 + 2u];
  var a1 = a0; var b1 = b0; var c1v = c0v;
  var a2 = a0; var b2 = b0; var c2v = c0v;
  var a3 = a0; var b3 = b0; var c3v = c0v;
  let wDirBase = WV_DIR0_W + c0;
  let z0 = vid0 * 24u;
  for (var k = 0u; k < 24u; k = k + 1u) {
    let off = wDirBase + k * 96u;
    let x0 = dNnZ[z0 + k];
    let x1 = dNnZ[z0 + 24u + k];
    let x2 = dNnZ[z0 + 48u + k];
    let x3 = dNnZ[z0 + 72u + k];
    {
      let wa = dWeights[off]; let wb = dWeights[off + 1u]; let wc = dWeights[off + 2u];
      a0 = fma(vec4<f16>(x0.x), wa, a0); b0 = fma(vec4<f16>(x0.x), wb, b0); c0v = fma(vec4<f16>(x0.x), wc, c0v);
      a1 = fma(vec4<f16>(x1.x), wa, a1); b1 = fma(vec4<f16>(x1.x), wb, b1); c1v = fma(vec4<f16>(x1.x), wc, c1v);
      a2 = fma(vec4<f16>(x2.x), wa, a2); b2 = fma(vec4<f16>(x2.x), wb, b2); c2v = fma(vec4<f16>(x2.x), wc, c2v);
      a3 = fma(vec4<f16>(x3.x), wa, a3); b3 = fma(vec4<f16>(x3.x), wb, b3); c3v = fma(vec4<f16>(x3.x), wc, c3v);
    }
    {
      let wa = dWeights[off + 24u]; let wb = dWeights[off + 25u]; let wc = dWeights[off + 26u];
      a0 = fma(vec4<f16>(x0.y), wa, a0); b0 = fma(vec4<f16>(x0.y), wb, b0); c0v = fma(vec4<f16>(x0.y), wc, c0v);
      a1 = fma(vec4<f16>(x1.y), wa, a1); b1 = fma(vec4<f16>(x1.y), wb, b1); c1v = fma(vec4<f16>(x1.y), wc, c1v);
      a2 = fma(vec4<f16>(x2.y), wa, a2); b2 = fma(vec4<f16>(x2.y), wb, b2); c2v = fma(vec4<f16>(x2.y), wc, c2v);
      a3 = fma(vec4<f16>(x3.y), wa, a3); b3 = fma(vec4<f16>(x3.y), wb, b3); c3v = fma(vec4<f16>(x3.y), wc, c3v);
    }
    {
      let wa = dWeights[off + 48u]; let wb = dWeights[off + 49u]; let wc = dWeights[off + 50u];
      a0 = fma(vec4<f16>(x0.z), wa, a0); b0 = fma(vec4<f16>(x0.z), wb, b0); c0v = fma(vec4<f16>(x0.z), wc, c0v);
      a1 = fma(vec4<f16>(x1.z), wa, a1); b1 = fma(vec4<f16>(x1.z), wb, b1); c1v = fma(vec4<f16>(x1.z), wc, c1v);
      a2 = fma(vec4<f16>(x2.z), wa, a2); b2 = fma(vec4<f16>(x2.z), wb, b2); c2v = fma(vec4<f16>(x2.z), wc, c2v);
      a3 = fma(vec4<f16>(x3.z), wa, a3); b3 = fma(vec4<f16>(x3.z), wb, b3); c3v = fma(vec4<f16>(x3.z), wc, c3v);
    }
    {
      let wa = dWeights[off + 72u]; let wb = dWeights[off + 73u]; let wc = dWeights[off + 74u];
      a0 = fma(vec4<f16>(x0.w), wa, a0); b0 = fma(vec4<f16>(x0.w), wb, b0); c0v = fma(vec4<f16>(x0.w), wc, c0v);
      a1 = fma(vec4<f16>(x1.w), wa, a1); b1 = fma(vec4<f16>(x1.w), wb, b1); c1v = fma(vec4<f16>(x1.w), wc, c1v);
      a2 = fma(vec4<f16>(x2.w), wa, a2); b2 = fma(vec4<f16>(x2.w), wb, b2); c2v = fma(vec4<f16>(x2.w), wc, c2v);
      a3 = fma(vec4<f16>(x3.w), wa, a3); b3 = fma(vec4<f16>(x3.w), wb, b3); c3v = fma(vec4<f16>(x3.w), wc, c3v);
    }
  }

  let rBase = ty * 32u + tx;
  sDirRed[rBase + 0u]  = vec4<f32>(dir2_dot12(c0, a0, b0, c0v), 0.0);
  sDirRed[rBase + 8u]  = vec4<f32>(dir2_dot12(c0, a1, b1, c1v), 0.0);
  sDirRed[rBase + 16u] = vec4<f32>(dir2_dot12(c0, a2, b2, c2v), 0.0);
  sDirRed[rBase + 24u] = vec4<f32>(dir2_dot12(c0, a3, b3, c3v), 0.0);
  workgroupBarrier();

  if (tid < 32u) {
    let vid = baseVid + tid;
    if (vid < dParams.numVerts) {
      let bDir2 = vec4<f32>(dWeights[WV_DIR2_B]).xyz;
      let rOff = tid * 8u;
      let s3 = bDir2 + sDirRed[rOff].xyz + sDirRed[rOff + 1u].xyz + sDirRed[rOff + 2u].xyz + sDirRed[rOff + 3u].xyz
             + sDirRed[rOff + 4u].xyz + sDirRed[rOff + 5u].xyz + sDirRed[rOff + 6u].xyz + sDirRed[rOff + 7u].xyz;
      dDirection[vid] = vec4<f32>(tanh(clamp(s3, vec3<f32>(-20.0), vec3<f32>(20.0))), 0.0);
    }
  }
}
