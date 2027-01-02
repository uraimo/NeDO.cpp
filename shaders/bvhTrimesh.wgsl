// NeDO Web Sim 0.7.0 / Apache-2.0. See NOTICE.
// GPU Flat-BVH Triangle Mesh Collider closest-point signed-distance contact & friction pass.
// Transforms query vertices into collider local space so rigid/kinematic meshes require ZERO BVH refit.
// NeDO.cpp uses parity for closed colliders and pseudo-normals for open meshes.
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

struct TriMeshParams {
  pos: vec4<f32>,          // xyz = world position, w = friction
  prevPos: vec4<f32>,      // xyz = prev world position, w = maxQueryDist
  quat: vec4<f32>,         // current rotation quaternion
  prevQuat: vec4<f32>,     // previous rotation quaternion
  contactRadius: f32,
  contactStiffness: f32,
  frictionSmooth: f32,
  numVerts: u32,
  collisionFilter: u32,
  closed: u32,
  _pad1: u32,
  _pad2: u32,
}

struct BvhNode {
  minAndLeft: vec4<f32>,   // xyz = aabbMin, w = bitcast<f32>(leftChild or firstTri)
  maxAndRight: vec4<f32>,  // xyz = aabbMax, w = bitcast<f32>(rightChild or 0x80000000|count)
}

struct TriVert {
  pos: vec4<f32>,
  norm: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: TriMeshParams;
@group(0) @binding(1) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> motion: array<f32>;
@group(0) @binding(4) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(5) var<storage, read> meshVerts: array<TriVert>;
@group(0) @binding(6) var<storage, read> meshTris: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> planes: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> bodyCull: array<u32>;

fn quat_conj(q: vec4<f32>) -> vec4<f32> { return vec4<f32>(-q.xyz, q.w); }

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn aabb_dist_sq(p: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> f32 {
  let g = max(max(bmin - p, p - bmax), vec3<f32>(0.0));
  return dot(g, g);
}

struct TriClosest {
  point: vec3<f32>,
  bary: vec3<f32>,
}

fn triangle_closest_point(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> TriClosest {
  let ab = b - a;
  let ac = c - a;
  let n = cross(ab, ac);
  let areaSq = dot(n, n);
  if (areaSq > 0.0) {
    let v = dot(cross(p - a, ac), n) / areaSq;
    let w = dot(cross(ab, p - a), n) / areaSq;
    let u = 1.0 - v - w;
    if (u >= 0.0 && v >= 0.0 && w >= 0.0) {
      return TriClosest(a + v * ab + w * ac, vec3<f32>(u, v, w));
    }
  }
  var bestPt = a;
  var bestBary = vec3<f32>(1.0, 0.0, 0.0);
  var bestDistSq = dot(p - a, p - a);
  {
    let l2 = dot(ab, ab);
    if (l2 > 0.0) {
      let t = clamp(dot(p - a, ab) / l2, 0.0, 1.0);
      let pt = a + t * ab;
      let d2 = dot(p - pt, p - pt);
      if (d2 < bestDistSq) { bestDistSq = d2; bestPt = pt; bestBary = vec3<f32>(1.0 - t, t, 0.0); }
    }
  }
  {
    let bc = c - b;
    let l2 = dot(bc, bc);
    if (l2 > 0.0) {
      let t = clamp(dot(p - b, bc) / l2, 0.0, 1.0);
      let pt = b + t * bc;
      let d2 = dot(p - pt, p - pt);
      if (d2 < bestDistSq) { bestDistSq = d2; bestPt = pt; bestBary = vec3<f32>(0.0, 1.0 - t, t); }
    }
  }
  {
    let ca = a - c;
    let l2 = dot(ca, ca);
    if (l2 > 0.0) {
      let t = clamp(dot(p - c, ca) / l2, 0.0, 1.0);
      let pt = c + t * ca;
      let d2 = dot(p - pt, p - pt);
      if (d2 < bestDistSq) { bestDistSq = d2; bestPt = pt; bestBary = vec3<f32>(t, 0.0, 1.0 - t); }
    }
  }
  return TriClosest(bestPt, bestBary);
}

// Cast through the BVH for the sign of a closed mesh, including concavities.
// Near a triangle boundary use the local pseudo-normal to avoid counting a
// shared edge twice. Direction is strictly positive on all three axes.
fn parity_sign(p: vec3<f32>, fallback: f32) -> f32 {
  let root = bvhNodes[0];
  if (any(p < root.minAndLeft.xyz) || any(p > root.maxAndRight.xyz)) { return 1.0; }
  let dir = vec3<f32>(1.0, 0.031417, 0.097173);
  let invDir = vec3<f32>(1.0, 1.0 / 0.031417, 1.0 / 0.097173);
  var stack: array<u32, 36>;
  var sp = 0u;
  var curNode = root;
  var sign = 1.0;
  loop {
    if (!any(curNode.maxAndRight.xyz < p)) {
      let lo = (curNode.minAndLeft.xyz - p) * invDir;
      let hi = (curNode.maxAndRight.xyz - p) * invDir;
      if (max(0.0, max(lo.x, max(lo.y, lo.z))) <= min(hi.x, min(hi.y, hi.z)) + 1e-5) {
        let left = bitcast<u32>(curNode.minAndLeft.w);
        let right = bitcast<u32>(curNode.maxAndRight.w);
        if ((right & 0x80000000u) == 0u) {
          if (sp >= 36u) { return fallback; }
          stack[sp] = right;
          sp = sp + 1u;
          curNode = bvhNodes[left];
          continue;
        }
        for (var k = 0u; k < (right & 0x7fffffffu); k++) {
          let ids = meshTris[left+k];
          let a = meshVerts[ids.x].pos.xyz;
          let b = meshVerts[ids.y].pos.xyz;
          let c = meshVerts[ids.z].pos.xyz;
          if (max(a.x, max(b.x, c.x)) < p.x || max(a.y, max(b.y, c.y)) < p.y || max(a.z, max(b.z, c.z)) < p.z) {
            continue;
          }
          let e = b - a;
          let f = c - a;
          let h = cross(dir, f);
          let det = dot(e, h);
          if (det == 0.0) { continue; }
          let pa = p - a;
          let uh = dot(pa, h);
          let ad = abs(det);
          if (uh * det < -1e-4 * det * det || abs(uh) > ad * 1.0001) { continue; }
          let q = cross(pa, e);
          let u = uh / det;
          let v = dot(dir, q) / det;
          let edge = min(u, min(v, 1.0 - u - v));
          if (dot(f, q) / det > 0.0) {
            if (abs(edge) < 1e-6) { return fallback; }
            if (edge > 0.0) { sign = -sign; }
          }
        }
      }
    }
    if (sp == 0u) { break; }
    sp = sp - 1u;
    curNode = bvhNodes[stack[sp]];
  }
  return sign;
}

fn delta(v: u32) -> vec3<f32> {
  return vec3<f32>(motion[3u*v], motion[3u*v+1u], motion[3u*v+2u]);
}

fn triangle_dist_sq_early(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>, bestD2: f32) -> f32 {
  let tLo = min(a, min(b, c));
  let tHi = max(a, max(b, c));
  let g = max(max(tLo - p, p - tHi), vec3<f32>(0.0));
  if (dot(g, g) > bestD2 * 1.0001) { return bestD2; }
  let cl = triangle_closest_point(a, b, c, p);
  let diff = p - cl.point;
  return dot(diff, diff);
}

// Query at the start of the substep. All optimizer iterations use this plane.
@compute @workgroup_size(64)
fn trimesh_query(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts || params.contactStiffness <= 0.0) { return; }

  planes[3u*i] = vec4<f32>(0.0);
  let cVec = candPin[i];
  let flags = bitcast<u32>(cVec.w);
  if ((flags & 0x8000u) != 0u || posMass[i].w < 0.0) { return; }
  let bIdx = (flags >> 16u) & 0x0fffu;
  let bFilter = bodyCull[bIdx * 128u + 1u];
  let cFilter = params.collisionFilter;
  if ((((bFilter & 0xffffu) & (cFilter >> 16u)) == 0u) || (((cFilter & 0xffffu) & (bFilter >> 16u)) == 0u)) {
    return;
  }
  let xWorld = posMass[i].xyz;
  let qInv = quat_conj(params.quat);
  let pLocal = quat_rotate(qInv, xWorld - params.pos.xyz);

  let maxD = params.prevPos.w;
  var bestDistSq = maxD * maxD;

  // Quick root AABB cull
  let root = bvhNodes[0];
  if (aabb_dist_sq(pLocal, root.minAndLeft.xyz, root.maxAndRight.xyz) >= bestDistSq) {
    return;
  }

  // Temporal coherence seed from previous substep's closest triangle (stored in unused .w lanes).
  // Inflate slightly and keep bestTriIdx unset so BVH traversal still picks the exact same winner & tie-breaks.
  let pw1 = bitcast<u32>(planes[3u*i+1u].w);
  let pw2 = bitcast<u32>(planes[3u*i+2u].w);
  if ((pw1 & 0xe0000000u) == 0x40000000u && (pw2 & 0xe0000000u) == 0x40000000u) {
    let sva = pw1 & 0x7ffffu;
    let svb = pw2 & 0x7ffffu;
    let svc = ((pw1 >> 19u) & 0x3ffu) | (((pw2 >> 19u) & 0x1ffu) << 10u);
    let dSeed = triangle_dist_sq_early(
      meshVerts[sva].pos.xyz, meshVerts[svb].pos.xyz, meshVerts[svc].pos.xyz,
      pLocal, bestDistSq
    );
    if (dSeed < bestDistSq) {
      bestDistSq = min(bestDistSq, dSeed * 1.0001 + 1e-10);
    }
  }

  var stack: array<u32, 36>;
  var sp = 0u;
  var curNode = root;
  var bestTriIdx = 0xffffffffu;

  loop {
    let leftOrFirst = bitcast<u32>(curNode.minAndLeft.w);
    let rightOrCount = bitcast<u32>(curNode.maxAndRight.w);
    if ((rightOrCount & 0x80000000u) != 0u) {
      let count = rightOrCount & 0x7fffffffu;
      for (var t = 0u; t < count; t = t + 1u) {
        let triIdx = leftOrFirst + t;
        let tri = meshTris[triIdx];
        let a = meshVerts[tri.x].pos.xyz;
        let b = meshVerts[tri.y].pos.xyz;
        let c = meshVerts[tri.z].pos.xyz;
        let d2 = triangle_dist_sq_early(a, b, c, pLocal, bestDistSq);
        if (d2 < bestDistSq) {
          bestDistSq = d2;
          bestTriIdx = triIdx;
        }
      }
    } else {
      let cL = bvhNodes[leftOrFirst];
      let cR = bvhNodes[rightOrCount];
      let dL = aabb_dist_sq(pLocal, cL.minAndLeft.xyz, cL.maxAndRight.xyz);
      let dR = aabb_dist_sq(pLocal, cR.minAndLeft.xyz, cR.maxAndRight.xyz);
      let hitL = dL < bestDistSq;
      let hitR = dR < bestDistSq;
      if (hitL && hitR) {
        if (dL < dR) {
          if (sp < 36u) { stack[sp] = rightOrCount; sp = sp + 1u; }
          curNode = cL;
        } else {
          if (sp < 36u) { stack[sp] = leftOrFirst; sp = sp + 1u; }
          curNode = cR;
        }
        continue;
      } else if (hitL) {
        curNode = cL;
        continue;
      } else if (hitR) {
        curNode = cR;
        continue;
      }
    }
    var popped = false;
    while (sp > 0u) {
      sp = sp - 1u;
      let cand = bvhNodes[stack[sp]];
      if (aabb_dist_sq(pLocal, cand.minAndLeft.xyz, cand.maxAndRight.xyz) < bestDistSq) {
        curNode = cand;
        popped = true;
        break;
      }
    }
    if (!popped) { break; }
  }

  if (bestTriIdx == 0xffffffffu) { return; }

  // Re-evaluate exact closest point, barycentrics, motion, and normal only for the winning triangle.
  let nearest = meshTris[bestTriIdx].xyz;
  let va = meshVerts[nearest.x];
  let vb = meshVerts[nearest.y];
  let vc = meshVerts[nearest.z];
  let cl = triangle_closest_point(va.pos.xyz, vb.pos.xyz, vc.pos.xyz, pLocal);
  let bestLocalPt = cl.point;
  let bary = cl.bary;
  let bestMotion = bary.x * delta(nearest.x) + bary.y * delta(nearest.y) + bary.z * delta(nearest.z);
  let interpN = bary.x * va.norm.xyz + bary.y * vb.norm.xyz + bary.z * vc.norm.xyz;
  let fnCross = cross(vb.pos.xyz - va.pos.xyz, vc.pos.xyz - va.pos.xyz);
  let useN = select(fnCross, interpN, dot(interpN, interpN) > 1e-12);
  let useLen = length(useN);
  let bestPseudoN = select(vec3<f32>(0.0, 1.0, 0.0), useN / useLen, useLen > 1e-12);
  let relLocal = pLocal - bestLocalPt;
  let dist = sqrt(bestDistSq);
  var signVal = select(-1.0, 1.0, dot(relLocal, bestPseudoN) >= 0.0);
  if (params.closed != 0u && dist > 1e-7) { signVal = parity_sign(pLocal, signVal); }
  let localN = select(bestPseudoN, signVal * (relLocal / dist), dist > 1e-7);
  var outW1 = 0.0;
  var outW2 = 0.0;
  if (nearest.x < 0x80000u && nearest.y < 0x80000u && nearest.z < 0x80000u) {
    outW1 = bitcast<f32>(0x40000000u | nearest.x | ((nearest.z & 0x3ffu) << 19u));
    outW2 = bitcast<f32>(0x40000000u | nearest.y | (((nearest.z >> 10u) & 0x1ffu) << 19u));
  }
  planes[3u*i] = vec4<f32>(bestLocalPt, 1.0);
  planes[3u*i+1u] = vec4<f32>(localN, outW1);
  planes[3u*i+2u] = vec4<f32>(bestMotion, outW2);
}
