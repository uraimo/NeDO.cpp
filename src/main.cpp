#include "bake.hpp"
#include <fstream>
#include <iomanip>
#include <set>

namespace {
const char *help = R"(NeDO.cpp | native cloth simulation with Dawn
  nedo --write-example INPUT
  nedo --validate INPUT
  nedo --parameters INPUT
  nedo --compare OUTPUT_A OUTPUT_B [--per-frame] [--threshold-mm N ...] [--max-mm N] [--rms-mm N]
  nedo --analyze INPUT OUTPUT [--per-frame] [--max-crossings N] [--max-penetration-mm N]
                              [--max-strain-pct N] [--max-jitter-mm N]
  nedo --export INPUT OUTPUT NEW_DIRECTORY [--format pc2|obj]
  nedo --probe
  nedo --self-test
  nedo --example OUTPUT [--checkpoint 05|08] [--fp32] [--no-determinism]
  nedo INPUT OUTPUT [--checkpoint 05|08] [--fp32] [--no-determinism]
INPUT is a nedo.scene/1 JSON file or a directory with walk.json and walk.bin.
Use a new directory for each bake or export. Export defaults to NeDO rollout.npz.
Analysis and comparison write JSON and exit 3 if a requested limit is exceeded.
Use --example as INPUT in --parameters, --analyze and --export.
--parameters validates and prints resolved simulation settings as JSON without a GPU.
Edit the input JSON to change material, collision and solver parameters.
Deterministic mode (default) uses fixed-point force sums and ordered neural pooling.
--fp32 selects full precision inference (automatic without shader-f16).
--no-determinism uses floating-point accumulation.
05 selects 2026-12-05 (default), 08 selects 2026-12-08.
)";
Scene example() {
  Scene s;
  s.frames = 61;
  s.steps = 6;
  s.iterations = 5;
  s.gravity.assign(s.frames, {0, -9.81f, 0});
  Cloth layer;
  layer.name = "swatch";
  layer.material = {.2, 54, 102, .00096, .48, .0041, .38, 1.96};
  constexpr U w = 33, h = 25;
  layer.pose.count = w * h;
  for (U y = 0; y < h; y++)
    for (U x = 0; x < w; x++) {
      U i = y * w + x;
      layer.rest.insert(layer.rest.end(), {.02f * x, 1.f - .01f * y, .01732f * y});
      if (x && y)
        layer.triangles.insert(layer.triangles.end(), {i - w - 1, i - 1, i - w, i - w, i - 1, i});
    }
  layer.pins = {0, w - 1};
  for (U i = 0; i < s.frames; i++)
    layer.pose.data.insert(layer.pose.data.end(), layer.rest.begin(), layer.rest.end());
  s.cloth.push_back(std::move(layer));
  return s;
}
U indexOf(const Json &j, U bound) {
  double d = j.get<double>();
  check(d >= 0 && d < bound && d == std::floor(d), "Index outside supported range");
  return U(d);
}
template <class T> vector<T> field(const vector<char> &bytes, const Json &desc) {
  check(desc.is_array() && desc.size() == 2, "Expected [byte offset, count]");
  size_t start = indexOf(desc[0], bytes.size()), size = indexOf(desc[1], bytes.size() / 4 + 1);
  check(size && start % 4 == 0 && start + 4 * size <= bytes.size(), "Invalid packed array");
  vector<T> v(size);
  std::memcpy(v.data(), bytes.data() + start, 4 * size);
  if constexpr (std::is_same_v<T, float>)
    for (float n : v)
      check(std::isfinite(n), "Nonfinite input");
  return v;
}
Scene load(const fs::path &dir, Json &j) {
  if (fs::is_regular_file(dir))
    return loadScene(dir, j);
  check(fs::is_directory(dir), "Expected a scene JSON file or a packet directory");
  auto path = dir / "walk.bin";
  check(fs::file_size(dir / "walk.json") <= 8 * 1024 * 1024 &&
            fs::file_size(path) <= 1024 * 1024 * 1024,
        "Oversized job");
  j = Json::parse(std::ifstream(dir / "walk.json"));
  vector<char> binary(fs::file_size(path));
  check(bool(std::ifstream(path, std::ios::binary).read(binary.data(), binary.size())),
        "Cannot read walk.bin");
  Scene s;
  s.frames = indexOf(j.at("frames"), 10001);
  s.steps = indexOf(j.at("substeps"), 101);
  s.iterations = indexOf(j.at("iterations"), 101);
  check(s.frames >= 2 && s.steps && s.iterations, "Invalid steps or frames");

  s.gravity = j.at("down").get<decltype(s.gravity)>();
  check(s.gravity.size() == s.frames, "Expected gravity for every frame");
  for (const auto &g : s.gravity)
    for (float x : g)
      check(std::isfinite(x), "Invalid gravity");
  if (j.contains("radii")) {
    s.bodyRadius = j.at("radii").at(0);
    s.clothRadius = j.at("radii").at(1);
    check(std::isfinite(s.bodyRadius) && s.bodyRadius > 0 && s.clothRadius > 0 &&
              (s.clothRadius < .020 || j.contains("queryRadius")),
          "Unsupported contact radii");
  }
  auto pose = [&](const Json &o) {
    Track t;
    t.data = field<float>(binary, o.at("pos"));
    check(t.data.size() % (3 * s.frames) == 0, "Invalid trajectory length");
    t.count = t.data.size() / (3 * s.frames);
    return t;
  };
  auto full = j.value("full", Json::object());
  vector<string> names = full.value("aux", vector<string>{});
  if (j.contains("body"))
    names.insert(names.begin(), "body");
  check(names.size() <= 16, "Too many colliders");
  for (auto &name : names) {
    auto &c = s.colliders.emplace_back();
    auto &obj = j.at(name);
    c.pose = pose(obj);
    if (name != "body") {
      c.queryDistance = .045f;
    }
    readCollider(c, name, obj, s.bodyRadius);
    c.mesh.triangles = field<U>(binary, obj.at("tri"));
    check(c.mesh.triangles.size() % 3 == 0 && c.mesh.triangles.size() <= 3000000,
          "Invalid collider triangles");
    for (U i : c.mesh.triangles)
      check(i < c.pose.count, "Invalid collider index");
  }
  bool tailored = full.value("structured", false) || full.value("knit", false);
  auto curved = j.value("curved", vector<string>{});
  auto layers = j.at("layers").get<vector<string>>();
  check(!layers.empty() && layers.size() <= 32 &&
            std::set<string>(layers.begin(), layers.end()).size() == layers.size(),
        "Invalid layers");
  U offset = 0;
  for (auto &name : layers) {
    auto &obj = j.at(name);
    auto &l = s.cloth.emplace_back();
    l.name = name;
    l.filter = collisionFilter(obj);
    l.selfContact = obj.value("selfContact", true);
    l.pose = pose(obj);
    l.offset = offset;
    offset += ceilDiv(l.pose.count, 64) * 64;
    l.triangles = field<U>(binary, obj.at("tri"));
    if (obj.contains("rest"))
      l.rest = field<float>(binary, obj.at("rest"));
    else
      l.rest.assign(l.pose.data.begin(), l.pose.data.begin() + 3 * l.pose.count);
    check(l.rest.size() == 3 * l.pose.count, "Wrong rest size");
    l.curved = std::find(curved.begin(), curved.end(), name) != curved.end();
    auto m = j.at("material").at(name).get<vector<double>>();
    check(m.size() >= 5 && m.size() <= 8 && (!tailored || m.size() == 8), "Invalid material");
    l.material[6] = m[4];
    std::copy(m.begin(), m.end(), l.material.begin());
    if (!tailored)
      l.material[7] = j.value("damping", 0.);
    for (auto &p : obj.at("pins"))
      l.pins.push_back(indexOf(p, l.pose.count));
    for (auto &t : obj["stitches"])
      s.stitches.push_back({l.offset + indexOf(t.at(0), l.pose.count),
                            l.offset + indexOf(t.at(1), l.pose.count),
                            l.offset + indexOf(t.at(2), l.pose.count), t.at(3).get<float>(),
                            obj.at("stiffness").get<float>()});
    for (auto &t : obj["stays"])
      s.springs.push_back({U(s.cloth.size() - 1), indexOf(t.at(0), l.pose.count),
                           t.at(1).get<float>(), t.at(2).get<float>(), t.at(3).get<float>()});
  }
  for (size_t id = 0; id < layers.size(); id++) {
    const auto &base = s.cloth[id];
    const auto &obj = j.at(base.name);
    if (!obj.contains("interlining"))
      continue;
    Cloth l;
    l.name = base.name + " interlining";
    l.curved = true;
    l.lining = true;
    l.hostLayer = U(id);
    auto m = obj.at("interlining").get<std::array<double, 6>>();
    l.material = {
        m[0], m[1],
        m[2], m[3],
        0,    m[4],
        0,    full.value("structured", false) ? base.material[7] : j.value("damping", 0.)};
    l.host = field<U>(binary, obj.at("inlayHost"));
    l.pose.count = l.host.size();
    l.triangles = field<U>(binary, obj.at("inlayTri"));
    check(l.triangles.size() % 3 == 0 && l.pose.count && l.pose.count <= 16384,
          "Invalid interlining");
    Words adjacent(l.pose.count);
    for (size_t k = 0; k < l.triangles.size(); k++) {
      auto i = l.triangles[k];
      check(i < adjacent.size(), "Invalid inlay index");
      adjacent[i] = l.triangles[k / 3 * 3 + (k + 1) % 3];
    }
    for (U i = 0; i < l.pose.count; i++) {
      U v = l.host[i];
      check(v < base.pose.count && l.host[adjacent[i]] < base.pose.count, "Bad inlay host");
      for (U k = 0; k < 3; k++) {
        l.rest.push_back(base.rest[3 * v + k]);
        l.pose.data.push_back(base.pose.data[3 * v + k]);
      }
      s.stitches.push_back(
          {offset + i, base.offset + v, base.offset + l.host[adjacent[i]], 0, float(m[5])});
    }
    offset += ceilDiv(l.pose.count, 64) * 64;
    s.cloth.push_back(std::move(l));
  }
  readOptions(s, j);
  return s;
}
void prepare(Scene &s, const Json &j) {
  s.topology();
  auto bytes = uint64_t(s.frames) * s.stride * 4;
  check(bytes <= 96000000 && (!j.contains("bytes") || j.at("bytes") == bytes),
        "Invalid output size");
}
Json material(const Cloth &l) {
  const auto &m = l.material;
  return {{"density", m[0]},       {"triKe", m[1]},      {"triKa", m[2]},
          {"edgeKe", m[3]},        {"friction", m[4]},   {"strainDamping", m[5]},
          {"clothFriction", m[6]}, {"dampingRate", m[7]}};
}
Json parameters(const Scene &s) {
  Json result = {{"frames", s.frames},
                 {"fps", s.fps},
                 {"substeps", s.steps},
                 {"dt", 1. / (s.steps * s.fps)},
                 {"iterations", s.iterations},
                 {"bodyRadius", s.bodyRadius},
                 {"clothRadius", s.clothRadius},
                 {"bodyContactStiffness", s.bodyStiffness()},
                 {"clothContactStiffness", s.clothStiffness},
                 {"frictionEps", s.frictionEps},
                 {"queryRadius", s.queryRadius()},
                 {"filterRings", s.filterRings()},
                 {"edgeEps", s.edgeEps},
                 {"datGamma", s.datGamma},
                 {"reuseContacts", s.reuseContacts},
                 {"vtBufferSize", s.vtBufferSize},
                 {"eeBufferSize", s.eeBufferSize},
                 {"scaleScope", s.scaleScope},
                 {"initialization", s.initialization},
                 {"collisionBackend", s.cachedBounds ? "cached" : "direct"},
                 {"meshes", Json::array()},
                 {"colliders", Json::array()}};
  if (!s.gravity.empty()) {
    bool constant = std::all_of(s.gravity.begin(), s.gravity.end(),
                                [&](auto v) { return v == s.gravity.front(); });
    result["gravity"] = constant ? Json(s.gravity.front()) : Json(s.gravity);
  }
  auto filter = [](U bits) {
    return Json{{"collisionGroup", bits & 65535u}, {"collisionMask", bits >> 16}};
  };
  for (const auto &l : s.cloth) {
    Json mesh = filter(l.lining ? 65535u : l.filter);
    mesh["name"] = l.name;
    mesh["type"] = l.animated ? "animated" : l.lining ? "interlining" : "cloth";
    mesh["selfContact"] = !l.lining && l.selfContact;
    mesh["pins"] = l.pins.size();
    if (l.animated) {
      mesh["friction"] = l.material[4];
      mesh["regularization"] = std::array{"none", "membrane", "laplacian"}.at(l.regularization);
      mesh["membraneStiffness"] = l.membrane;
      auto [lo, hi] = std::minmax_element(l.stiffness.begin(), l.stiffness.end());
      mesh["targetStiffnessRange"] = {*lo, *hi};
    } else {
      mesh["material"] = material(l);
      mesh["preserveRestCurvature"] = l.curved;
    }
    result["meshes"].push_back(std::move(mesh));
  }
  for (const auto &c : s.colliders) {
    Json mesh = filter(c.filter);
    mesh.update({{"type", "trimesh"}, {"name", c.name}, {"friction", c.friction},
                 {"queryDistance", c.queryDistance}});
    result["meshes"].push_back(std::move(mesh));
  }
  for (const auto &p : s.primitives) {
    Json obstacle = filter(p.filter);
    obstacle["type"] = std::array{"plane", "sphere", "capsule", "box", "cylinder"}.at(p.type);
    obstacle["friction"] = p.friction;
    result["colliders"].push_back(std::move(obstacle));
  }
  return result;
}
void save(const fs::path &dir, const Scene &s, const Result &r, Json &j, bool newer) {
  check(fs::create_directory(dir), "Output directory already exists");
  std::ofstream raw(dir / "web-dat.f32", std::ios::binary), obj(dir / "last.obj");
  raw.write(reinterpret_cast<const char *>(r.xyz.data()), r.xyz.size() * 4);
  raw.close();
  auto last = r.xyz.data() + (s.frames - 1) * s.stride;
  obj << std::setprecision(9);
  for (U i = 0; i < s.stride; i += 3)
    obj << "v " << last[i] << ' ' << last[i + 1] << ' ' << last[i + 2] << '\n';
  U base = 1;
  for (const auto &l : s.cloth)
    if (!l.lining) {
      obj << "o layer_" << base << "\n";
      for (size_t i = 0; i < l.triangles.size(); i += 3)
        obj << "f " << l.triangles[i] + base << ' ' << l.triangles[i + 1] + base << ' '
            << l.triangles[i + 2] + base << '\n';
      base += l.pose.count;
    }
  obj.close();
  check(bool(raw) && bool(obj), "Cannot write output");
  Json meta = {{"host", "NeDO.cpp"},
               {"version", NEDO_VERSION},
               {"label", "web-dat"},
               {"intervals", s.frames - 1},
               {"yokeSupports", Json::array()},
               {"inlays", Json::array()},
               {"spatialReinforcement", !r.linings.empty()},
               {"adapter", r.adapter},
               {"checkpoint", newer ? "2026-12-08" : "2026-12-05"},
               {"sha", string(s.fp32 ? (newer ? digest08fp32 : digest05fp32)
                                     : (newer ? digest08fp16 : digest05fp16))},
               {"precision", s.fp32 ? "f32" : "f16"},
               {"deterministic", s.deterministic},
               {"frames", s.frames},
               {"substeps", s.steps},
               {"iterations", s.iterations},
               {"vertices", s.stride / 3},
               {"seconds", r.seconds},
               {"firstFrame", r.first},
               {"setup", r.setup},
               {"pinMaxMM", r.pinMM},
               {"stats", {{"stepCount", (s.frames - 1) * s.steps}, {"contactOverflowCount", 0}}}};
  meta["parameters"] = parameters(s);
  meta["fps"] = s.fps;
  meta["filterRings"] = s.filterRings();
  meta["queryRadius"] = s.queryRadius();
  meta["bodyContactStiffness"] = s.bodyStiffness();
  meta["scaleScope"] = s.scaleScope;
  meta["solverGroups"] = s.groups;
  meta["initialization"] = s.initialization;
  meta["collisionBackend"] = s.cachedBounds ? "cached" : "direct";
  meta["surfaceContacts"] = s.surfaceContacts();
  meta["externalForces"] = s.forces.size();
  meta["analyticColliders"] = s.primitives.size();
  meta["surfaceAttachments"] = s.attachments.size();
  meta["animatedBodies"] = Json::array();
  for (auto &l : s.cloth)
    if (l.animated)
      meta["animatedBodies"].push_back(l.name);
  size_t inlay = 0;
  for (const auto &l : s.cloth) {
    if (l.lining) {
      const auto &name = s.cloth.at(l.hostLayer).name;
      const auto &gap = r.linings.at(inlay++);
      meta["inlays"].push_back({{"name", name},
                                {"vertices", l.host.size()},
                                {"triangles", l.triangles.size() / 3},
                                {"stiffness", j.at(name).at("interlining").at(5)},
                                {"lastP95MM", gap.p95MM},
                                {"lastMaxMM", gap.maxMM}});
      continue;
    }
    meta["layers"].push_back(l.name);
    meta["counts"].push_back(l.pose.count);
    U id = U(&l - s.cloth.data());
    auto stays = std::count_if(s.springs.begin(), s.springs.end(),
                               [&](const Spring &spring) { return spring.layer == id; });
    auto seams = std::count_if(s.stitches.begin(), s.stitches.end(), [&](const Stitch &st) {
      return st.vertex >= l.offset && st.vertex < l.offset + l.pose.count;
    });
    meta["stitches"].push_back(seams);
    if (stays)
      meta["yokeSupports"].push_back(Json::array({l.name, stays}));
    meta["resolved"].push_back(Json::array({l.name, material(l)}));
  }
  check(inlay == r.linings.size(), "Unexpected lining report");
  for (auto key : {"inputs", "material", "full", "subject", "action", "program", "curved", "radii",
                   "damping", "seat"})
    if (j.contains(key))
      meta[key] = j[key];
  std::ofstream info(dir / "web-dat.json");
  info << meta.dump(2) << '\n';
  info.close();
  check(bool(info), "Cannot write report");
  std::cout << meta.dump(2) << '\n';
}
void writeExample(const fs::path &dir) {
  auto s = example();
  const auto &layer = s.cloth.at(0);
  check(fs::create_directory(dir), "Use a new directory");
  std::ofstream out(dir / "walk.bin", std::ios::binary);
  auto pack = [&](const auto &data) {
    auto offset = out.tellp();
    out.write(reinterpret_cast<const char *>(data.data()), 4 * data.size());
    return Json::array({size_t(offset), data.size()});
  };
  Json meta = {{"layers", {"swatch"}},       {"frames", s.frames}, {"substeps", s.steps},
               {"iterations", s.iterations}, {"down", s.gravity},  {"damping", layer.material[7]}};
  meta["material"][layer.name] = layer.material;
  auto &part = meta[layer.name];
  part["pos"] = pack(layer.pose.data);
  part["tri"] = pack(layer.triangles);
  part["rest"] = pack(layer.rest);
  part["pins"] = layer.pins;
  out.close();
  std::ofstream info(dir / "walk.json");
  info << meta.dump(2) << '\n';
  info.close();
  check(bool(info) && bool(out), "Cannot save example");
}
void tests() {
  auto s = example();
  s.topology();
  s.weights(model05fp16);
  check(s.faces == 1536 && s.edges == 2360 && s.hinges == 2248 && s.verts == 832,
        "Swatch topology failed");
  check(!s.layered() && s.filterRings() == 2 && s.groups == 1, "Wrong single-layer settings");
  auto pair = example();
  pair.cloth.push_back(s.cloth.front());
  pair.topology();
  check(pair.filterRings() == 1 && pair.bodyStiffness() == 2000 && pair.queryRadius() == .008 &&
            pair.groups == 1,
        "Wrong layered settings");
  check(pair.buffers.at("vtFilterColIdx").size() < s.buffers.at("vtFilterColIdx").size(),
        "Expected tighter exclusion at seams");
  check(s.buffers.at("nedo-weights-fp32").front() == 1051607040 &&
            s.buffers.at("nedo-weights-f16").front() == 836449650,
        "Weight packing failed");
  auto t = example();
  t.topology();
  t.weights(model08fp16);
  check(t.buffers.at("nedo-weights-f16") != s.buffers.at("nedo-weights-f16"),
        "Identical checkpoints");
  Scene gust;
  gust.frames = 2;
  gust.steps = 2;
  gust.cloth.resize(1);
  gust.cloth[0].name = "sheet";
  gust.cloth[0].pose.count = 2;
  gust.cloth[0].offset = 64;
  gust.verts = 128;
  readOptions(gust, Json::parse(R"({"externalForces":[
    {"mesh":"sheet","force":[0,-1,0]},
    {"mesh":"sheet","vertices":[1],"force":[[0,0,0],[2,4,0]]}]})"));
  Floats forces;
  gust.sampleForces(1, 0, forces);
  check(forces[256] == 0 && forces[257] == -1 && forces[260] == 1 && forces[261] == 1 &&
            forces[265] == 0,
        "Incorrect force interpolation or vertex range");
  gust.sampleForces(1, 1, forces);
  check(forces[260] == 2 && forces[261] == 3, "Forces accumulated across steps");
  check(collisionFilter({{"collisionGroup", 3}, {"collisionMask", 32768}}) == 0x80000003u,
        "Incorrect collision filter");
  Scene full;
  full.fp32 = true;
  full.weights(model05fp32);
  check(full.buffers.at("nedo-weights-fp32").front() == 0x3eae45ffu &&
            !full.buffers.contains("nedo-weights-f16"),
        "FP32 weight packing failed");
  full.weights(model08fp32);
  check(full.buffers.at("nedo-weights-fp32").front() == 0x3e9fc8cau, "Wrong FP32 checkpoint");
  Mesh m;
  m.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
  m.triangles = {0, 1, 2};
  check(m.update() && !m.update() && m.vertices.at(6) == 1 && m.nodes.at(7) == 0x80000001u,
        "BVH failed");
  m.positions[0] = .25f;
  check(m.update(), "BVH invalidation failed");
  // Refit both internal nodes and leaves while preserving GPU triangle indices.
  m = Mesh{};
  for (U i = 0; i < 6; i++) {
    float x = i * 2.f;
    m.positions.insert(m.positions.end(), {x, 0, 0, x + 1, 0, 0, x, 1, 0});
    m.triangles.insert(m.triangles.end(), {3 * i, 3 * i + 1, 3 * i + 2});
  }
  m.update(true);
  auto order = m.ordered;
  m.positions[0] = 14;
  check(m.update(true) && m.ordered == order && fp(m.nodes[4]) == 14 && fp(m.nodes[0]) == 0,
        "BVH refit failed");
  Scene seat;
  seat.frames = 2;
  readOptions(seat, Json{{"seat", {{0, 0, 0}, {0, 1, 0}}}});
  Words packed;
  seat.primitives.at(0).pack(1, 1, 4, packed);
  check(packed.size() == 28 && fp(packed[0]) == 4 && fp(packed[2]) == .29f &&
            fp(packed[3]) == .152f && fp(packed[5]) == .5f && fp(packed[8]) == .03f &&
            fp(packed[13]) == .25f,
        "Wrong swept seat record");
  auto bad = example();
  bad.cloth.front().triangles[0] = 10000;
  try {
    bad.topology();
  } catch (const std::runtime_error &) {
    std::cout << "CPU checks passed\n";
    return;
  }
  throw std::runtime_error("Invalid index accepted");
}
} // namespace
int main(int argc, char **argv) {
  try {
    vector<string> args(argv + 1, argv + argc);
    if (args.size() == 1 && args[0] == "--help") {
      std::cout << help;
      return 0;
    }
    if (args.size() == 1 && args[0] == "--probe") {
      bool full = false;
      auto adapter = probe(full);
      std::cout << adapter << (full ? " / FP32 only\n" : " / shader-f16 and FP32\n");
      return 0;
    }
    if (args.size() == 1 && args[0] == "--self-test") {
      tests();
      return 0;
    }
    if (args.size() == 2 && args[0] == "--write-example") {
      writeExample(args[1]);
      return 0;
    }
    if (!args.empty() && args[0] == "--compare")
      return compareBakes(args);
    if (!args.empty() && (args[0] == "--analyze" || args[0] == "--export")) {
      check(args.size() >= 3, "Expected INPUT and bake directory");
      Json j;
      auto scene = args[1] == "--example" ? example() : load(args[1], j);
      prepare(scene, j);
      Bake bake(args[2]);
      bake.match(scene, j);
      if (args[0] == "--analyze")
        return analyze(scene, bake, args);
      exportAnimation(scene, bake, args);
      return 0;
    }
    if (args.size() == 2 && args[0] == "--parameters") {
      Json j;
      auto s = args[1] == "--example" ? example() : load(args[1], j);
      prepare(s, j);
      std::cout << parameters(s).dump(2) << '\n';
      return 0;
    }
    if (args.size() == 2 && args[0] == "--validate") {
      Json j;
      auto s = load(args[1], j);
      prepare(s, j);
      std::cout << s.frames << " frames, " << s.stride / 3 << " output vertices, " << s.faces
                << " faces\n";
      return 0;
    }
    bool newer = false, checkpointSet = false;
    bool deterministic = true, fp32 = false;
    for (size_t i = 2; i < args.size(); ++i) {
      if (args[i] == "--no-determinism") {
        check(deterministic, "Duplicate --no-determinism");
        deterministic = false;
      } else if (args[i] == "--fp32") {
        check(!fp32, "Duplicate --fp32");
        fp32 = true;
      } else if (args[i] == "--checkpoint") {
        check(!checkpointSet, "Duplicate --checkpoint");
        checkpointSet = true;
        ++i;
        check(i < args.size() && (args[i] == "05" || args[i] == "08"), "Expected 05 or 08");
        newer = args[i] == "08";
      } else {
        throw std::runtime_error("Unknown option: " + args[i]);
      }
    }
    if (args.size() < 2 || (args[0].starts_with("--") && args[0] != "--example") ||
        args[1].starts_with("--")) {
      std::cerr << help;
      return 2;
    }
    fs::path output = args[1];
    check(!fs::exists(output), "Use a new output directory");
    Json j;
    Scene s = args[0] == "--example" ? example() : load(args[0], j);
    prepare(s, j);
    s.deterministic = deterministic;
    s.fp32 = fp32;
    auto r = simulate(s, newer);
    save(output, s, r, j, newer);
  } catch (const std::exception &e) {
    std::cerr << "nedo: " << e.what() << '\n';
    return 1;
  }
}
