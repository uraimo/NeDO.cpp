#pragma once
#include "input.hpp"

struct Bake {
  Json meta;
  U frames, vertices;
  double fps;
  Floats xyz;
  vector<string> layers;
  Words counts;
  explicit Bake(const fs::path &directory);
  void match(const Scene &, const Json &) const;
  const float *pose(U frame, U vertex = 0) const {
    return xyz.data() + 3 * (size_t(frame) * vertices + vertex);
  }
};

struct ReportOptions {
  bool perFrame = false;
  vector<double> thresholds;
  std::map<string, double> limits;
  explicit ReportOptions(const vector<string> &args);
  int write(Json &report, const std::map<string, double> &values) const;
};

int compareBakes(const vector<string> &args);
int analyze(const Scene &, const Bake &, const vector<string> &args);
void exportAnimation(const Scene &, const Bake &, const vector<string> &args);
void exportRollout(const Scene &, const Bake &, const fs::path &);
