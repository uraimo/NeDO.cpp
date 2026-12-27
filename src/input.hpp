#pragma once
#include "core.hpp"
#include <json.hpp>

using Json = nlohmann::json;
Scene loadScene(const fs::path &path, Json &metadata);
void readCollider(Collider &c, const string &name, const Json &o, float radius);
U collisionFilter(const Json &object);
void readOptions(Scene &s, const Json &j);
