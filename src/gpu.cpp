#include "core.hpp"
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>
#include <webgpu/webgpu_cpp.h>
void checkGPU();
namespace {
using namespace wgpu;
Instance instance;
bool timedWait = false;
bool hasSubgroups = false;
bool hasSubgroupMatrixF16 = false;
U maxStorageBuffers = 8;
Device device;
Queue queue;
std::mutex errorMutex;
std::string error;
void recordError(StringView msg) {
  std::lock_guard lock(errorMutex);
  if (error.empty())
    error = std::string(std::string_view(msg));
}
void waitFor(bool &done) {
  while (!done) {
    instance.ProcessEvents();
    if (!done)
      std::this_thread::yield();
  }
  checkGPU();
}
} // namespace
void checkGPU() {
  std::lock_guard lock(errorMutex);
  if (!error.empty())
    throw std::runtime_error("Dawn: " + error);
}
string probe(bool &fp32) {
  hasSubgroups = false;
  hasSubgroupMatrixF16 = false;
  maxStorageBuffers = 8;
  const char *enabledToggles[] = {"allow_unsafe_apis", "disable_robustness"};
  DawnTogglesDescriptor toggles;
  toggles.enabledToggleCount = 2;
  toggles.enabledToggles = enabledToggles;
  InstanceFeatureName waitFeature = InstanceFeatureName::TimedWaitAny;
  timedWait = HasInstanceFeature(waitFeature);
  InstanceDescriptor optionsForInstance;
  optionsForInstance.nextInChain = &toggles;
  if (timedWait) {
    optionsForInstance.requiredFeatureCount = 1;
    optionsForInstance.requiredFeatures = &waitFeature;
  }
  instance = CreateInstance(&optionsForInstance);
  check(bool(instance), "No Dawn instance");
  RequestAdapterOptions options;
  options.nextInChain = &toggles;
#ifdef __APPLE__
  options.backendType = BackendType::Metal;
#else
  options.backendType = BackendType::Vulkan;
#endif
  Adapter adapter;
  bool done = false;
  instance.RequestAdapter(&options, CallbackMode::AllowProcessEvents,
                          [&](RequestAdapterStatus status, Adapter a, StringView msg) {
                            if (status == RequestAdapterStatus::Success)
                              adapter = std::move(a);
                            else
                              recordError(msg);
                            done = true;
                          });
  waitFor(done);
  check(bool(adapter), "No Dawn GPU adapter");
  fp32 = fp32 || !adapter.HasFeature(FeatureName::ShaderF16);
  hasSubgroups = adapter.HasFeature(FeatureName::Subgroups);
  Limits adapterLimits;
  adapter.GetLimits(&adapterLimits);
  maxStorageBuffers = adapterLimits.maxStorageBuffersPerShaderStage;
  AdapterPropertiesSubgroupMatrixConfigs smConfigs;
  AdapterInfo info;
  const bool hasSmExt = adapter.HasFeature(FeatureName::ChromiumExperimentalSubgroupMatrix);
  if (hasSmExt)
    info.nextInChain = &smConfigs;
  adapter.GetInfo(&info);
  bool hasF16Matrix8x8x8 = false;
  if (hasSmExt) {
    for (size_t i = 0; i < smConfigs.configCount; ++i) {
      const auto &c = smConfigs.configs[i];
      if (c.componentType == SubgroupMatrixComponentType::F16 &&
          c.resultComponentType == SubgroupMatrixComponentType::F16 && c.M == 8 && c.N == 8 &&
          c.K == 8) {
        hasF16Matrix8x8x8 = true;
        break;
      }
    }
  }
  hasSubgroupMatrixF16 = !fp32 && hasSubgroups && hasF16Matrix8x8x8 &&
                         info.subgroupMinSize == 32 && info.subgroupMaxSize == 32;
  vector<FeatureName> requiredFeatures;
  if (!fp32)
    requiredFeatures.push_back(FeatureName::ShaderF16);
  if (hasSubgroups)
    requiredFeatures.push_back(FeatureName::Subgroups);
  if (hasSubgroupMatrixF16)
    requiredFeatures.push_back(FeatureName::ChromiumExperimentalSubgroupMatrix);
  Limits reqLimits;
  DeviceDescriptor desc;
  desc.nextInChain = &toggles;
  desc.requiredFeatureCount = requiredFeatures.size();
  desc.requiredFeatures = requiredFeatures.empty() ? nullptr : requiredFeatures.data();
  if (maxStorageBuffers >= 10u) {
    reqLimits.maxStorageBuffersPerShaderStage = 10u;
    desc.requiredLimits = &reqLimits;
  }
  desc.SetDeviceLostCallback(CallbackMode::AllowSpontaneous,
                             [](const Device &, DeviceLostReason r, StringView msg) {
                               if (r != DeviceLostReason::Destroyed)
                                 recordError(msg);
                             });
  desc.SetUncapturedErrorCallback(
      [](const Device &, ErrorType, StringView msg) { recordError(msg); });
  done = false;
  adapter.RequestDevice(&desc, CallbackMode::AllowProcessEvents,
                        [&](RequestDeviceStatus status, Device d, StringView msg) {
                          if (status == RequestDeviceStatus::Success)
                            device = std::move(d);
                          else
                            recordError(msg);
                          done = true;
                        });
  waitFor(done);
  check(bool(device), "No Dawn device");
  queue = device.GetQueue();
  return string(std::string_view(info.device)) + " / " + string(std::string_view(info.description));
}
namespace {
using Clock = std::chrono::steady_clock;
constexpr U cells = 32768;
struct Kernel {
  string name, module, signature;
  vector<string> resources;
  U binding(U i) const { return name == "finalize_pair_indirect" && i == 4 ? 7 : i; }
};
const Kernel kernels[] = {
#include "kernels.inc"
};
struct Compute {
  Scene &s;
  std::map<string, Buffer> buffers;
  std::map<string, ComputePipeline> pipelines;
  std::map<string, BindGroup> groups;
  struct Frame {
    Buffer staging;
    Floats pins;
  } frames[2];
  ComputePassEncoder pass;
  U n, g, f, h, e, grid, steps = 0;
  float invDt;
  Floats pins, targets, forces;
  bool surface, fastNn, fusedGather;
  Words primitives;
  Words springs;
  explicit Compute(Scene &scene)
      : s(scene), n(s.verts), g(s.cloth.size()), f(s.faces), h(s.hinges), e(s.edges), grid(n / 64),
        invDt(s.steps * s.fps), pins(n * 4), targets(s.animated ? n * 4 : 0),
        surface(s.surfaceContacts()), fastNn(hasSubgroupMatrixF16 && !s.fp32),
        fusedGather(s.deterministic && hasSubgroups && maxStorageBuffers >= 10u),
        springs((s.springs.size() + s.attachments.size()) * 20) {
    initialize();
    for (auto k : kernels) {
      if (k.module == "nnFastF16" && !fastNn)
        continue;
      if (fastNn && (k.module == "nnEncodeF16" || k.module == "nnUpdateF16"))
        continue;
      if (k.name == "vertex_gather_reduce" && !fusedGather)
        continue;
      if (fusedGather && (k.name == "gather_corner_grad_pair" || k.name == "nn_reduce_peak"))
        continue;
      if (s.fp32 && (k.module == "nnEncodeF16" || k.module == "nnUpdateF16")) {
        k.module.resize(k.module.size() - 3);
        for (auto &resource : k.resources)
          if (resource == "nedo-weights-f16")
            resource = "nedo-weights-fp32";
      }
      if (!surface && k.module.starts_with("analyticSurface"))
        continue;
      if (k.name.starts_with("anim_body_") && !s.animated)
        continue;
      if (k.name == "eval_surface_attachments" && s.attachments.empty())
        continue;
      if (k.name == "dat_bounds" && !s.cachedBounds)
        continue;
      compile(k);
    }
    checkGPU();
  }
  void allocate(const string &key, size_t bytes, BufferUsage mode = BufferUsage::Storage) {
    BufferDescriptor d;
    d.label = key.c_str();
    d.size = std::max<size_t>(16, bytes);
    d.usage = mode | BufferUsage::CopyDst | BufferUsage::CopySrc;
    buffers[key] = device.CreateBuffer(&d);
  }
  template <class T> void upload(const string &key, const vector<T> &data) {
    if (data.empty())
      return;
    auto &buf = buffers.at(key);
    check(data.size() * sizeof(T) <= buf.GetSize(), "Upload too large");
    queue.WriteBuffer(buf, 0, data.data(), data.size() * sizeof(T));
  }
  void uniform(const string &name, Words data) {
    if (!buffers.contains(name))
      allocate(name, data.size() * 4, BufferUsage::Uniform);
    upload(name, data);
  }
  void initialize() {
    auto &b = s.buffers;
    auto &counters = b["counters"];
    counters.resize(96);
    counters[78] = counters[87] = bits(1);
    counters[80] = counters[81] = counters[82] = ~0u;
    auto &refresh = b["refreshFlag"];
    refresh.resize(16);
    refresh[4] = refresh[5] = refresh[6] = ~0u;
    refresh[10] = bits(1);
    b["finalizeGateArgs"] = b["ctrlIndirectArgs"] = {0, 1, 1, 0};
    b["indirectArgs"].resize(72);
    for (auto &[key, v] : b) {
      auto mode = BufferUsage::Storage;
      if (key.ends_with("Args"))
        mode |= BufferUsage::Indirect;
      if (fastNn && key == "nedo-weights-f16") {
        // Append 6 broadcasted 8x96 bias tiles so subgroupMatrixLoad satisfies Dawn's >=16B stride.
        Words w16 = v;
        w16.reserve(v.size() + 6u * 8u * 48u);
        for (U base : {2544u, 4920u, 14208u, 14232u, 14256u, 14280u}) {
          const auto first = v.begin() + base * 2u;
          for (U row = 0; row < 8u; ++row)
            w16.insert(w16.end(), first, first + 48u);
        }
        allocate(key, w16.size() * 4, mode);
        upload(key, w16);
        continue;
      }
      allocate(key, v.size() * 4, mode);
      upload(key, v);
    }
    for (auto k : {"velCurr", "velPrev", "inertial", "pinTargets", "extForce", "gradBuf", "rawGrad",
                   "histGrad", "histUpd", "direction", "proposed", "dispBuf"})
      allocate(k, n * 16);
    if (s.animated) {
      allocate("animNextTarget", n * 16);
      uniform("uAnimPredict", {n, 1, bits(1), 0});
      uniform("uAnimRest", {f, 0, 0, 0});
      uniform("uAnimLap", {e, 0, 0, 0});
    } else
      buffers["animNextTarget"] = buffers.at("posMass");
    if (!s.attachments.empty())
      uniform("uSurface", {U(s.attachments.size()), 0, 0, 0});
    Floats velocities;
    for (const auto &l : s.cloth)
      if (!l.velocities.empty()) {
        if (velocities.empty())
          velocities.resize(4 * n);
        for (U i = 0; i < l.pose.count; i++) {
          auto v = l.velocities.data() + 3 * i;
          std::copy_n(v, 3, velocities.data() + 4 * (l.offset + i));
        }
      }
    upload("velCurr", velocities);
    upload("velPrev", velocities);
    allocate("bodyAabbs", g * 32);
    allocate("bodyCull", g * 512);
    allocate("wakeSticky", 16);
    allocate("h0AndV", n * (s.fp32 ? 768 : 384));
    if (fastNn)
      allocate("nnZ", n * 192);
    allocate("groupStats", s.groups * 16);
    // Give each tile (or each vertex for disconnected panels) one private slot.
    // Avoid allocating a dense groups-by-vertices table.
    const bool indexedPool = s.groups > g || (s.deterministic && s.scaleScope == "component");
    U slots = s.deterministic ? (indexedPool ? n : n / 32) : s.groups * 32;
    allocate("poolBuckets", slots * 96 * 4);
    allocate("fixedForces", s.deterministic ? n * 32 : 32);
    buffers["forceAccum"] = buffers.at(s.deterministic ? "fixedForces" : "gradBuf");
    allocate("faceCornerGrad", f * 48);
    allocate("hingeCornerGrad", std::max(1u, h) * 64);
    if (fusedGather) {
      const auto &fPtr = b.at("v2fRowPtr");
      const auto &hPtr = b.at("v2hRowPtr");
      const auto &fCol = b.at("v2fColIdx");
      const auto &hCol = b.at("v2hColIdx");
      const U hBase = U(fCol.size());
      Words rowPtr(fPtr.size() * 2);
      for (size_t i = 0; i < fPtr.size(); ++i) {
        rowPtr[2 * i] = fPtr[i];
        rowPtr[2 * i + 1] = hPtr[i] + hBase;
      }
      Words colIdx;
      colIdx.reserve(fCol.size() + hCol.size());
      colIdx.insert(colIdx.end(), fCol.begin(), fCol.end());
      colIdx.insert(colIdx.end(), hCol.begin(), hCol.end());
      allocate("v2fhRowPtr", rowPtr.size() * 4);
      upload("v2fhRowPtr", rowPtr);
      allocate("v2fhColIdx", colIdx.size() * 4);
      upload("v2fhColIdx", colIdx);
    }
    for (auto k : {"hinges", "hingeMat", "stitchesBuf", "tets"})
      if (!buffers.contains(k))
        allocate(k, 32);
    allocate("faceCenters", f * 32);
    allocate("edgeCenters", e * 32);
    allocate("faceOrder", f * 256);
    allocate("edgeOrder", e * 256);
    allocate("faceHashMeta", 272);
    allocate("edgeHashMeta", 272);
    allocate("hashCounts", cells * 8);
    allocate("hashOffsets", (cells + 3 + g) * 8);
    allocate("hashBlockSums", 1024);
    const U vt = s.vtBufferSize, ee = s.eeBufferSize;
    allocate("vtPairsRaw", vt * 8);
    allocate("eePairsRaw", ee * 8);
    allocate("vtPairs", vt * 8);
    allocate("eePairs", ee * 8);
    allocate("pinVtPairs", vt * 8);
    allocate("pinEePairs", ee * 8);
    allocate("fractionsU32", n * 4);
    allocate("analyticColliders", std::max<size_t>(16, s.primitives.size()) * 112);
    allocate("datBounds", s.cachedBounds ? (n + f + e) * 32 : 32);
    uniform("uBounds", {n, f, e, 0});
    allocate("springsBuf", std::max<size_t>(5120, springs.size() * 4));
    allocate("pinDatCorr", n * 24);
    allocate("packedPos", n * 12);
    allocate("packedNormU32", n * 12);
    allocate("diagU32", 16);
    BufferDescriptor stage;
    stage.size = n * 16 + 32 * s.steps;
    stage.usage = BufferUsage::CopyDst | BufferUsage::MapRead;
    for (auto &frame : frames)
      frame.staging = device.CreateBuffer(&stage);
    double radius = s.queryRadius(), limit = .5 * s.datGamma * radius;
    auto dt = bits(1. / invDt), friction = bits(s.frictionEps / invDt), body = bits(s.bodyRadius),
         cloth = bits(s.clothRadius), query = bits(radius), gamma = bits(s.datGamma);
    for (size_t i = 0; i < s.colliders.size(); i++) {
      auto &m = s.colliders[i].mesh;
      auto key = "trimesh-" + std::to_string(i + 1) + "-";
      allocate(key + "planes", n * 48);
      allocate(key + "motion", s.colliders[i].pose.count * 12);
      allocate(key + "bvh", m.triangles.size() / 3 * 64);
      allocate(key + "verts", s.colliders[i].pose.count * 32);
      allocate(key + "tris", m.triangles.size() / 3 * 16);
      uniform(key + "uniform", {0,
                                0,
                                0,
                                bits(s.colliders[i].friction),
                                0,
                                0,
                                0,
                                bits(s.colliders[i].queryDistance),
                                0,
                                0,
                                0,
                                bits(1),
                                0,
                                0,
                                0,
                                bits(1),
                                body,
                                bits(s.bodyStiffness()),
                                friction,
                                n,
                                s.colliders[i].filter,
                                U(closedSurface(m.triangles)),
                                0,
                                0});
    }
    uniform("uPredict", Words(12));
    uniform("uVertexBase", Words(12));
    uniform("uClothStretch", {f, bits(invDt), 0, 0});
    uniform("uClothBend", {h, 0, 0, 0});
    uniform("uGather", {n, 0, 0, 0});
    U indexed = s.scaleScope == "component";
    uniform("uNnReduce",
            {n, s.groups, indexed, U(s.deterministic), bits(std::log(limit)), 0, 0, 0});
    uniform("uNnStage", {n, s.groups, n / 32, 32, bits(std::log(limit)), U(indexedPool),
                         U(s.deterministic), 0});
    uniform("uScan", {cells, cells + 3, cells / 256, 0});
    uniform("uUtilHashCells", {cells * 2, 0, 0, 0});
    uniform("uUtilVerts", {n, 0, 0, 0});
    uniform("uExportForce", {n, f, 0, 1});
    uniform("uConstraints", {U(springs.size() / 20), U(s.stitches.size()), bits(invDt), 0});
    uniform("uContactEval",
            {cloth, bits(s.clothStiffness), friction, bits(s.edgeEps), vt, ee, body,
             s.animated ? bits(s.bodyStiffness()) : 0u});
    uniform("uHashFace", {f, 0, query, cells, 31, 5, 10, 29});
    uniform("uHashEdge", {e, 1, query, cells, 31, 5, 10, 29});
    uniform("uQueryVt", {n, f, query, vt, cells, 31, 5, 10, 29, 0, 0, 0});
    uniform("uQueryEe", {e, query, bits(s.edgeEps), ee, cells, 31, 5, 10, 29, cells + 3, 0, 0});
    uniform("uDatInitPredict", {n, U(s.primitives.size()), gamma, body, 1, 0, 0, 0});
    uniform("uDatInitIter", {n, U(s.primitives.size()), gamma, body, 0, 0, 0, 0});
    uniform("uDatPair", {gamma, vt, ee, s.cachedBounds ? n : 0});
    uniform("uDatEdgePair", {gamma, vt, ee, s.cachedBounds ? n + f : 0});
    uniform("uBucketCompact", {vt, ee, 0, 0});
    // Animated skin uses the body contact radius for cross-surface pairs.
    U cutoff = s.animated ? bits(std::max(s.clothRadius, s.bodyRadius)) : cloth;
    uniform("uDriftCutoff", {n, query, cutoff, vt, ee, 0, 0, 0});
    U i = 0;
    for (auto name : {"uDatCommitInit", "uDatCommitIter", "uDatCommitRetry"})
      uniform(name, {n, bits(limit), bits(limit * (1 - 1e-6)), i++});
    const U pinOnly = U(s.primitives.empty() && !surface);
    uniform("uDatPinSweepRetry", {gamma, vt, ee, n, bits(.75 * limit), bits(limit), pinOnly, 0});
    uniform("uDatPinSweepFinal", {gamma, vt, ee, n, 0, bits(limit), pinOnly, 0});
    uniform("uIndirectForce", {n, f, e, vt, ee, 1, cells, 0, 0, query, cutoff, 0});
    uniform("uIndirectCond", {n, f, e, vt, ee, 0, cells, 0, 0, query, cutoff, 0});
    uniform("uBroadphase",
            {g, n, U(s.primitives.size()), (cells + 3) * 2, dt, bits(.05 + radius), 0, 0});
  }
  void compile(const Kernel &k) {
    ShaderSourceWGSL code;
    string source = shaders.at(k.module);
    if (k.module == "nnEncodeF16" || k.module == "nnUpdateF16")
      source += shaders.at("nnGemmF16");
    if (k.resources.back() == "forceAccum")
      source += shaders.at(s.deterministic ? "fixedForceAdd" : "floatForceAdd");
    code.code = source.c_str();
    ShaderModuleDescriptor sd;
    sd.nextInChain = &code;
    sd.label = k.module.c_str();
    ComputePipelineDescriptor d;
    d.label = k.name.c_str();
    d.compute.module = device.CreateShaderModule(&sd);
    d.compute.entryPoint = k.name.c_str();
    if (!k.signature.empty()) {
      vector<BindGroupLayoutEntry> entries;
      for (char c : k.signature) {
        BindGroupLayoutEntry x;
        x.binding = k.binding(entries.size());
        x.visibility = ShaderStage::Compute;
        x.buffer.type = c == 'U'   ? BufferBindingType::Uniform
                        : c == 'R' ? BufferBindingType::ReadOnlyStorage
                                   : BufferBindingType::Storage;
        entries.push_back(x);
      }
      BindGroupLayoutDescriptor desc;
      desc.entryCount = entries.size();
      desc.entries = entries.data();
      auto layout = device.CreateBindGroupLayout(&desc);
      PipelineLayoutDescriptor pl;
      pl.bindGroupLayouts = &layout;
      pl.bindGroupLayoutCount = 1;
      d.layout = device.CreatePipelineLayout(&pl);
    }
    auto &pipeline = pipelines[k.name];
    pipeline = device.CreateComputePipeline(&d);
    checkGPU();
    auto bind = [&](string variant, vector<string> keys) {
      vector<BindGroupEntry> entries;
      for (auto &key : keys) {
        if (!buffers.contains(key))
          throw std::runtime_error("Missing buffer " + key);
        BindGroupEntry item;
        item.buffer = buffers.at(key);
        item.binding = k.binding(entries.size());
        item.size = item.buffer.GetSize();
        entries.push_back(item);
      }
      BindGroupDescriptor bg;
      bg.layout = pipeline.GetBindGroupLayout(0);
      bg.entryCount = entries.size();
      bg.entries = entries.data();
      groups[k.name + variant] = device.CreateBindGroup(&bg);
    };
    if (k.name.starts_with("trimesh_")) {
      for (size_t i = 0; i < s.colliders.size(); ++i) {
        auto keys = k.resources;
        for (auto &key : keys)
          if (key.starts_with("trimesh-"))
            key.replace(8, 1, std::to_string(i + 1));
        bind(std::to_string(i), keys);
      }
      return;
    }
    auto baseKeys = k.resources;
    if ((k.name == "dat_pin_sweep_vt" || k.name == "dat_pin_sweep_ee") && s.primitives.empty() &&
        !surface) {
      for (auto &key : baseKeys) {
        if (key == "vtPairs")
          key = "pinVtPairs";
        else if (key == "eePairs")
          key = "pinEePairs";
      }
    }
    bind("", baseKeys);
    auto variant = [&](string suffix, string key) {
      auto v = baseKeys;
      v[0] = key;
      bind(suffix, v);
    };
    if (k.name == "prepare_refresh_indirect")
      variant("cond", "uIndirectCond");
    if (k.name == "dat_apply_commit") {
      variant("init", "uDatCommitInit");
      variant("iter", "uDatCommitIter");
    }
    if (k.name == "dat_init" || k.name.starts_with("dat_analytic_surface"))
      variant("iter", "uDatInitIter");
    if (k.name.starts_with("dat_pin_sweep"))
      variant("final", "uDatPinSweepFinal");
    if (k.resources[0] == "uHashFace")
      bind("edge", {"uHashEdge", "candPin", "surfEdges", "edgeCenters", "hashCounts",
                    "edgeHashMeta", "edgeOrder", "hashOffsets"});
  }
  void bind(const string &key, const string &mode) {
    pass.SetPipeline(pipelines.at(key));
    pass.SetBindGroup(0, groups.at(key + mode));
  }
  void run(const string &key, U count, const string &mode = "") {
    if (count) {
      bind(key, mode);
      pass.DispatchWorkgroups(count);
    }
  }
  void indirect(const string &key, U offset, const string &mode = "",
                const string &args = "indirectArgs") {
    bind(key, mode);
    pass.DispatchWorkgroupsIndirect(buffers.at(args), offset);
  }
  void refresh(bool force = false) {
    run("prepare_refresh_indirect", 1, force ? "" : "cond");
    indirect("cond_zero_u32", 84);
    for (auto k : {"hash_centers_extent", "hash_keys_histogram"}) {
      indirect(k, 24);
      indirect(k, 36, "edge");
    }
    indirect("scan_blocks", 60);
    indirect("scan_block_sums", 72);
    indirect("scan_add_offsets", 60);
    indirect("hash_scatter", 24);
    indirect("hash_scatter", 36, "edge");
    indirect("query_vt", 48);
    indirect("query_ee", 36);
    indirect("cond_copy_vec4", 48);
    indirect("finalize_pair_indirect", 0, "", "finalizeGateArgs");
    indirect("bucket_scatter_vt", 96);
    indirect("bucket_scatter_ee", 108);
  }
  void project(bool neural, bool retry, bool sweep, bool last) {
    if (neural)
      run("nn_propose_dat_init", grid);
    else if (retry)
      indirect("dat_init", 48, "iter");
    else
      run("dat_init", grid);
    if (surface) {
      // Reuse stretch scratch after its gradient has been gathered. Retry
      // uses the same refresh gate as dat_init, for faces and vertices.
      if (retry) {
        indirect("dat_analytic_surface", 24, "iter");
        indirect("dat_analytic_surface_apply", 48, "iter");
      } else {
        const string mode = neural ? "iter" : "";
        run("dat_analytic_surface", ceilDiv(f, 64), mode);
        run("dat_analytic_surface_apply", grid, mode);
      }
    }
    if (sweep) {
      string mode = last ? "final" : "";
      const bool pinOnly = s.primitives.empty() && !surface;
      const U vtOff = pinOnly ? (retry ? 264u : 240u) : (retry ? 96u : 0u);
      const U eeOff = pinOnly ? (retry ? 276u : 252u) : (retry ? 108u : 12u);
      indirect("dat_pin_sweep_vt", vtOff, mode);
      indirect("dat_pin_sweep_ee", eeOff, mode);
      if (retry)
        indirect("dat_pin_sweep_apply", 48, mode);
      else
        run("dat_pin_sweep_apply", grid, mode);
    }
    if (!retry) {
      indirect("reduce_drift_disp_dat", 204);
      indirect("finalize_dat_cutoff", 0, "", "ctrlIndirectArgs");
    }
    if (s.cachedBounds)
      indirect("dat_bounds", retry ? 228 : 216);
    indirect("dat_vt_truncate", retry ? 180 : 156);
    indirect("dat_ee_truncate", retry ? 192 : 168);
    string mode = neural ? "iter" : sweep && !last ? "" : "init";
    if (retry)
      indirect("dat_apply_commit", 48, mode);
    else
      run("dat_apply_commit", grid, mode);
    refresh();
  }
  void iterate() {
    run("vertex_base_grad", grid);
    for (size_t i = 0; i < s.colliders.size(); ++i)
      run("trimesh_bvh_contact", grid, std::to_string(i));
    run("cloth_stretch_elements", ceilDiv(f, 64));
    run("cloth_bend_elements", ceilDiv(h, 64));
    if (fusedGather) {
      if (s.animated)
        run("anim_body_laplacian", ceilDiv(e, 64));
      run("eval_surface_attachments", ceilDiv(s.attachments.size(), 64));
      run("eval_constraints", ceilDiv(std::max(springs.size() / 20, s.stitches.size()), 64));
      indirect("cloth_vt_gradient", 132);
      indirect("cloth_ee_gradient", 144);
      if (surface)
        run("analytic_surface_grad", ceilDiv(f, 64));
      run("vertex_gather_reduce", ceilDiv(n, 128));
    } else {
      run("gather_corner_grad_pair", grid);
      if (s.animated)
        run("anim_body_laplacian", ceilDiv(e, 64));
      run("eval_surface_attachments", ceilDiv(s.attachments.size(), 64));
      run("eval_constraints", ceilDiv(std::max(springs.size() / 20, s.stitches.size()), 64));
      indirect("cloth_vt_gradient", 132);
      indirect("cloth_ee_gradient", 144);
      if (surface)
        run("analytic_surface_grad", ceilDiv(f, 64));
      run("nn_reduce_peak", ceilDiv(n, 128));
    }
    run("nn_reduce_per_group", s.groups);
    if (fastNn) {
      run("nn_encode_fast", n / 32);
      run("nn_update_main", n / 32);
      run("nn_update_dir", n / 32);
      run("nn_scale_head", s.groups);
    } else {
      run("nn_encode", n / 32);
      run("nn_update", n / 32);
      run("nn_scale_head", s.groups);
    }
    project(true, false, false, true);
  }
  void advance(U frame, U sub) {
    double fraction = double(sub + 1) / s.steps;
    if (!s.forces.empty()) {
      s.sampleForces(frame, sub, forces);
      upload("extForce", forces);
    }
    if (!sub) {
      auto [x, y, z] = s.gravity[frame];
      uniform("uPredict",
              {bits(1. / invDt), bits(invDt), bits(x), bits(y), bits(z), bits(std::hypot(x, y, z)),
               s.initialization == "inertial"  ? 0u
               : s.initialization == "gravity" ? 2u
                                               : 1u,
               n, 1, 0, 0, 0});
      uniform("uVertexBase",
              {bits(invDt * invDt), bits(x), bits(y), bits(z), bits(s.bodyRadius),
               bits(s.bodyStiffness()), bits(s.frictionEps / invDt), n, U(s.primitives.size()), f, 0, 0});
    }
    for (size_t i = 0; i < s.colliders.size(); i++) {
      auto &c = s.colliders[i];
      auto &mesh = c.mesh;
      c.pose.sample(frame, fraction, mesh.positions);
      auto prefix = "trimesh-" + std::to_string(i + 1) + "-";
      // Match NeDO's barycentric surface displacement from current to next.
      // Upload zero motion too, when a moving obstacle comes to rest.
      if (c.pose.data.size() > mesh.positions.size()) {
        auto prev = steps ? mesh.previous.data() : c.pose.data.data();
        Floats delta(mesh.positions.size());
        for (size_t j = 0; j < delta.size(); ++j)
          delta[j] = mesh.positions[j] - prev[j];
        upload(prefix + "motion", delta);
      }
      if (mesh.update(s.cachedBounds)) {
        upload(prefix + "bvh", mesh.nodes);
        if (!s.cachedBounds || !steps)
          upload(prefix + "tris", mesh.ordered);
        upload(prefix + "verts", mesh.vertices);
      }
    }
    primitives.clear();
    double motion = 0;
    for (const auto &c : s.primitives)
      motion = std::max(motion, c.pack(frame, sub, s.steps, primitives));
    upload("analyticColliders", primitives);
    for (auto &layer : s.cloth)
      if (!layer.lining) {
        layer.pose.sample(frame, fraction, layer.current);
        if (layer.animated) {
          for (U i = 0; i < layer.pose.count; i++) {
            auto ptr = targets.data() + 4 * (layer.offset + i);
            auto src = layer.current.data() + 3 * i;
            auto prev = steps ? ptr : layer.pose.data.data() + 3 * i;
            motion = std::max(motion, std::hypot(double(src[0]) - prev[0], double(src[1]) - prev[1],
                                                 double(src[2]) - prev[2]));
            std::copy_n(src, 3, ptr);
          }
        }
        for (U id : layer.pins) {
          auto src = layer.current.data() + 3 * id;
          auto target = pins.data() + 4 * (id + layer.offset);
          if (steps)
            motion =
                std::max(motion, std::hypot(double(src[0]) - target[0], double(src[1]) - target[1],
                                            double(src[2]) - target[2]));
          std::copy_n(src, 3, target);
        }
      }
    upload("pinTargets", pins);
    if (s.animated)
      upload("animNextTarget", targets);
    for (size_t i = 0; i < s.springs.size(); i++) {
      const auto &a = s.springs[i];
      auto &layer = s.cloth.at(a.layer);
      auto p = &springs[i * 20];
      for (U k = 0; k < 3; k++)
        p[k] = bits(layer.current[3 * a.index + k]);
      p[3] = bits(a.stiffness);
      p[4] = layer.offset + a.index;
      p[5] = p[6] = p[7] = layer.offset;
      p[8] = bits(1);
      p[12] = bits(a.limit);
      p[13] = bits(a.damping);
      p[14] = bits(1);
    }
    for (U i = 0; i < s.attachments.size(); i++) {
      const auto &a = s.attachments[i];
      auto p = &springs[20 * (s.springs.size() + i)];
      p[3] = bits(a.stiffness);
      p[4] = s.cloth[a.layer].offset + a.vertex;
      p[8] = bits(1);
      p[12] = bits(a.maxForce);
      p[13] = bits(a.damping);
      p[14] = bits(1);
    }
    upload("springsBuf", springs);
    auto encoder = device.CreateCommandEncoder();
    encoder.ClearBuffer(buffers.at("diagU32"), 0, 12);
    encoder.ClearBuffer(buffers.at("refreshFlag"), 8, 4);
    pass = encoder.BeginComputePass();
    run("reduce_body_aabbs", g);
    run("cull_body_broadphase", ceilDiv(g, 64));
    for (size_t i = 0; i < s.colliders.size(); ++i)
      run("trimesh_query", grid, std::to_string(i));
    run("predict_step", grid);
    if (s.animated) {
      run("anim_body_predict", grid);
      run("anim_body_rest_shape", ceilDiv(f, 64));
    }
    if (!steps || g > 1 || !s.reuseContacts)
      refresh(!steps || !s.reuseContacts);
    // NeDO retries prediction up to eight times. The GPU disables unused
    // indirect dispatches once the proposal fits the current snapshot.
    constexpr U repeats = 8;
    for (U i = 0; i < repeats; i++)
      project(false, i != 0, motion > 0 || surface, i + 1 == repeats);
    for (U i = 0; i < s.iterations; i++)
      iterate();
    run("finalize_step", grid);
    run("export_pack_pos_and_zero_norm", grid);
    pass.End();
    auto &slot = frames[frame % 2];
    auto &staging = slot.staging;
    auto base = n * 16 + sub * 32;
    encoder.CopyBufferToBuffer(buffers.at("counters"), 0, staging, base, 16);
    encoder.CopyBufferToBuffer(buffers.at("diagU32"), 4, staging, base + 16, 8);
    encoder.CopyBufferToBuffer(buffers.at("refreshFlag"), 8, staging, base + 24, 4);
    if (sub + 1 == s.steps) {
      // The next frame will update the live pin targets before readback.
      slot.pins = pins;
      encoder.CopyBufferToBuffer(buffers.at("posMass"), 0, staging, 0, n * 16);
    }
    auto commands = encoder.Finish();
    queue.Submit(1, &commands);
    steps++;
    checkGPU();
  }
  void read(float *target, Result &result, U frame) {
    auto &staging = frames[frame % 2].staging;
    const auto &framePins = frames[frame % 2].pins;
    bool last = frame + 1 == s.frames;
    bool done = false;
    auto mapped = staging.MapAsync(
        MapMode::Read, 0, staging.GetSize(), CallbackMode::AllowProcessEvents,
        [&](MapAsyncStatus status, StringView m) {
          if (status != MapAsyncStatus::Success)
            recordError(m);
          done = true;
        });
    // Block on this buffer alone. A later frame may already be queued.
    // Older backends can still deliver the callback via ProcessEvents.
    if (timedWait)
      check(instance.WaitAny(mapped, UINT64_MAX) == WaitStatus::Success, "GPU readback wait failed");
    waitFor(done);
    auto data = static_cast<const U *>(staging.GetConstMappedRange());
    check(data, "Readback failed");
    for (U j = 0; j < s.steps; j++) {
      auto p = data + 4 * n + j * 8;
      check(p[5] != 2, "Deterministic force accumulator overflow or nonfinite force");
      check(!p[2], "Vertex-triangle contact overflow. Increase vtBufferSize");
      check(!p[3], "Edge-edge contact overflow. Increase eeBufferSize");
      check(!p[5] && !p[6], "Contact overflow or invalid GPU position");
    }
    for (const auto &l : s.cloth) {
      for (U i = 0; i < l.pose.count; i++) {
        auto p = data + 4 * (l.offset + i);
        for (U k = 0; k < 3; k++) {
          check(std::isfinite(fp(p[k])), "Nonfinite position");
          if (!l.lining)
            target[i * 3 + k] = fp(p[k]);
        }
      }
      for (U i : l.pins) {
        auto p = target + 3 * i;
        auto q = &framePins[4 * (l.offset + i)];
        result.pinMM =
            std::max(result.pinMM, 1000. * std::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]));
      }
      // Hidden liners share the final readback with their visible hosts. Measure
      // the actual gaps before discarding them from the playback stream.
      if (last && l.lining) {
        const auto &host = s.cloth.at(l.hostLayer);
        vector<double> gaps;
        gaps.reserve(l.pose.count);
        for (U i = 0; i < l.pose.count; ++i) {
          auto p = data + 4 * (l.offset + i);
          auto q = data + 4 * (host.offset + l.host[i]);
          gaps.push_back(1000. * std::hypot(double(fp(p[0])) - fp(q[0]),
                                            double(fp(p[1])) - fp(q[1]),
                                            double(fp(p[2])) - fp(q[2])));
        }
        check(!gaps.empty(), "Empty interlining");
        std::sort(gaps.begin(), gaps.end());
        result.linings.push_back({gaps[95 * gaps.size() / 100], gaps.back()});
      }
      if (!l.lining)
        target += l.pose.count * 3;
    }
    staging.Unmap();
  }
};
} // namespace
Result simulate(Scene &s, bool newer) {
  auto start = Clock::now();
  Result r;
  r.adapter = probe(s.fp32);
  s.weights(s.fp32 ? (newer ? model08fp32 : model05fp32) : (newer ? model08fp16 : model05fp16));
  std::cerr << r.adapter << (s.fp32 ? " / FP32\n" : " / FP16\n");
  Compute compute(s);
  r.xyz.resize(size_t(s.frames) * s.stride);
  auto p = r.xyz.data();
  for (const auto &l : s.cloth)
    if (!l.lining)
      p = std::copy_n(l.pose.data.begin(), 3 * l.pose.count, p);
  auto go = Clock::now();
  r.setup = std::chrono::duration<double>(go - start).count();
  auto read = [&](U frame) {
    compute.read(r.xyz.data() + size_t(frame) * s.stride, r, frame);
  };
  for (U i = 1; i < s.frames; i++) {
    for (U j = 0; j < s.steps; j++)
      compute.advance(i, j);
    // Measure the first frame synchronously. Then keep a frame queued
    // while mapping and checking the preceding frame, including its pins.
    if (i > 2)
      read(i - 1);
    if (i == 1 || i + 1 == s.frames)
      read(i);
    if (i == 1)
      r.first = std::chrono::duration<double>(Clock::now() - go).count();
    if (i == 1 || i % 20 == 0)
      std::cerr << "frame " << i + 1 << " / " << s.frames << '\n';
  }
  r.seconds = std::chrono::duration<double>(Clock::now() - go).count();
  checkGPU();
  return r;
}
