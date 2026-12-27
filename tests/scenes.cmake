string(RANDOM LENGTH 10 ALPHABET abcdef0123456789 id)
set(tmp "${CMAKE_CURRENT_BINARY_DIR}/scene-${id}")
file(MAKE_DIRECTORY "${tmp}")
function(check_command expected)
  execute_process(COMMAND "${NEDO}" ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT "${rc}" STREQUAL "${expected}")
    message(FATAL_ERROR "${ARGN} failed with ${rc}: ${err} ${out}")
  endif()
  set(last_error "${err}" PARENT_SCOPE)
  set(result "${out}" PARENT_SCOPE)
endfunction()
function(expect_field dir key expected)
  file(READ "${tmp}/${dir}/web-dat.json" report)
  string(JSON value GET "${report}" "${key}")
  if(NOT "${value}" STREQUAL "${expected}")
    message(FATAL_ERROR "Unexpected ${dir} ${key}: ${value}")
  endif()
endfunction()
function(check_repeatable input name day)
  check_command(0 "${input}" "${tmp}/${name}-a" --checkpoint ${day} ${ARGN})
  check_command(0 "${input}" "${tmp}/${name}-b" --checkpoint ${day} ${ARGN})
  foreach(copy IN ITEMS a b)
    expect_field(${name}-${copy} deterministic ON)
    expect_field(${name}-${copy} checkpoint "2026-12-${day}")
    file(SHA256 "${tmp}/${name}-${copy}/web-dat.f32" hash_${copy})
  endforeach()
  if(NOT hash_a STREQUAL hash_b)
    message(FATAL_ERROR "Different position streams for repeated ${name} runs")
  endif()
endfunction()
function(coordinate dir vertex axis minimum maximum)
  file(STRINGS "${tmp}/${dir}/last.obj" vertices REGEX "^v ")
  list(GET vertices ${vertex} v)
  string(REPLACE " " ";" xyz "${v}")
  list(GET xyz ${axis} x)
  if(x LESS minimum OR x GREATER maximum)
    message(FATAL_ERROR "Unexpected ${dir} position ${vertex}: ${v}")
  endif()
endfunction()
set(example "${CMAKE_CURRENT_LIST_DIR}/../examples")
file(READ "${example}/sleeve.json" sleeve)
file(READ "${example}/contacts.json" contacts)
file(READ "${example}/gust.json" gust)
check_command(0 --validate "${example}/gust.json")
check_command(0 --parameters --example)
string(JSON rings GET "${result}" filterRings)
string(JSON stiffness GET "${result}" bodyContactStiffness)
string(JSON self GET "${result}" meshes 0 selfContact)
if(NOT rings EQUAL 2 OR NOT stiffness EQUAL 1000 OR NOT self)
  message(FATAL_ERROR "Incorrect swatch defaults")
endif()
foreach(edit IN ITEMS "queryRadius;0.002" "filterRings;0" "filterRings;3" "filterRings;1.5"
    "edgeEps;-1" "frictionEps;0" "datGamma;0" "datGamma;1" "reuseContacts;1"
    "bodyContactStiffness;-1" "clothContactStiffness;-1" "vtBufferSize;0"
    "eeBufferSize;4194241" "eeBufferSize;1.5")
  string(JSON bad SET "${gust}" ${edit})
  file(WRITE "${tmp}/bad.json" "${bad}")
  check_command(1 --parameters "${tmp}/bad.json")
endforeach()
set(tuned "${gust}")
foreach(edit IN ITEMS "queryRadius;0.012" "filterRings;1" "edgeEps;0.000002" "frictionEps;0.02"
    "datGamma;0.8" "reuseContacts;false" "bodyContactStiffness;1500" "clothContactStiffness;500"
    "vtBufferSize;128" "eeBufferSize;256")
  string(JSON tuned SET "${tuned}" ${edit})
endforeach()
file(WRITE "${tmp}/tuned.json" "${tuned}")
check_command(0 --parameters "${tmp}/tuned.json")
set(settings "${result}")
foreach(key IN ITEMS queryRadius filterRings edgeEps frictionEps datGamma bodyContactStiffness
                     clothContactStiffness vtBufferSize eeBufferSize reuseContacts)
  string(JSON expected GET "${tuned}" ${key})
  string(JSON actual GET "${settings}" ${key})
  if(key STREQUAL "edgeEps")
    if(actual LESS 0.00000199 OR actual GREATER 0.00000201)
      message(FATAL_ERROR "Wrong edgeEps")
    endif()
  elseif(NOT actual STREQUAL expected AND NOT actual EQUAL expected)
    message(FATAL_ERROR "Unexpected ${key}: ${actual} vs ${expected}")
  endif()
endforeach()
check_command(1 "${example}/gust.json" "${tmp}/dup" --fp32 --fp32)
foreach(edit IN ITEMS "meshes;0;collisionMask;-1" "meshes;0;collisionGroup;65536"
    "colliders;0;collisionMask;1.5" "externalForces;0;vertices;[1,1]"
    "externalForces;0;vertices;[]" "externalForces;0;vertices;[4]"
    "externalForces;0;force;[[1,2,3]]" "externalForces;0;force;[1,2]"
    "externalForces;0;mesh;\"missing\"")
  string(JSON bad SET "${gust}" ${edit})
  file(WRITE "${tmp}/bad.json" "${bad}")
  check_command(1 --validate "${tmp}/bad.json")
endforeach()
check_command(0 --validate "${example}/sleeve.json")
check_command(0 --validate "${example}/contacts.json")
foreach(bad IN ITEMS "--deterministic" "--no-deterministic")
  check_command(1 "${example}/contacts.json" "${tmp}/dup" "${bad}")
endforeach()
check_command(1 "${example}/contacts.json" "${tmp}/dup" --no-determinism --no-determinism)
check_command(1 "${example}/contacts.json" "${tmp}/dup" --checkpoint 05 --checkpoint 08)
check_command(1 "${example}/contacts.json" "${tmp}/dup" --no-determinism --checkpoint)
foreach(edit IN ITEMS "format;\"bogus\"" "meshes;0;targets;[]" "attachments;0;face;2"
    "attachments;0;barycentric;[1,1,1]" "attachments;0;damping;-1" "scaleScope;\"invalid\""
    "meshes;0;vertexStiffnessScale;[1]" "collisionBackend;\"unknown\"" "colliders;0;normal;[0,0,0]")
  string(JSON bad SET "${sleeve}" ${edit})
  file(WRITE "${tmp}/bad.json" "${bad}")
  check_command(1 --validate "${tmp}/bad.json")
endforeach()
check_command(0 --write-example "${tmp}/legacy")
file(READ "${tmp}/legacy/walk.json" packet)
string(REPEAT "[0.32,0.62,0.30]," 60 seat)
string(JSON packet SET "${packet}" seat "[${seat}[0.32,0.62,0.30]]")
string(JSON packet SET "${packet}" swatch collisionGroup 1)
string(JSON packet SET "${packet}" externalForces [[
  [{"mesh":"swatch","vertices":[17],"force":[0,0.0001,0]}]
]])
file(WRITE "${tmp}/legacy/walk.json" "${packet}")
check_command(0 --validate "${tmp}/legacy")
# Packet fields share the scene parser. Reuse the swatch arrays for a CPU-only obstacle.
string(JSON part GET "${packet}" swatch)
string(JSON packet SET "${packet}" body "${part}")
foreach(edit IN ITEMS "body;friction;0.25" "body;queryDistance;0.03125"
    "swatch;selfContact;false" "fps;60" "bodyContactStiffness;2400")
  string(JSON packet SET "${packet}" ${edit})
endforeach()
file(MAKE_DIRECTORY "${tmp}/packet")
file(COPY_FILE "${tmp}/legacy/walk.bin" "${tmp}/packet/walk.bin")
file(WRITE "${tmp}/packet/walk.json" "${packet}")
check_command(0 --parameters "${tmp}/packet")
string(JSON friction GET "${result}" meshes 1 friction)
string(JSON distance GET "${result}" meshes 1 queryDistance)
string(JSON self GET "${result}" meshes 0 selfContact)
string(JSON fps GET "${result}" fps)
string(JSON stiffness GET "${result}" bodyContactStiffness)
if(NOT friction EQUAL 0.25 OR NOT distance EQUAL 0.03125 OR self OR NOT fps EQUAL 60
   OR NOT stiffness EQUAL 2400)
  message(FATAL_ERROR "Incorrect packet settings")
endif()
foreach(edit IN ITEMS "body;friction;-1" "body;queryDistance;0.0001" "fps;0")
  string(JSON bad SET "${packet}" ${edit})
  file(WRITE "${tmp}/packet/walk.json" "${bad}")
  check_command(1 --validate "${tmp}/packet")
endforeach()
if(GPU)
  check_command(0 "${tmp}/tuned.json" "${tmp}/tuned")
  string(JSON baked GET "${result}" parameters)
  string(JSON same EQUAL "${settings}" "${baked}")
  if(NOT same)
    message(FATAL_ERROR "Reported settings differ from preflight")
  endif()
  # Freeze and replay a real scene with the same executable.
  set(script "${CMAKE_CURRENT_LIST_DIR}/../regression.cmake")
  execute_process(COMMAND "${CMAKE_COMMAND}" "-DNEDO=${NEDO}" "-DINPUT=${example}/sleeve.json"
                  "-DOUTPUT=${tmp}/reference" -P "${script}" COMMAND_ERROR_IS_FATAL ANY)
  execute_process(COMMAND "${CMAKE_COMMAND}" "-DNEDO=${NEDO}" "-DBASELINE=${tmp}/reference"
                  "-DOUTPUT=${tmp}/replay" -DEXACT=ON -P "${script}" COMMAND_ERROR_IS_FATAL ANY)
  file(READ "${tmp}/replay/report.json" report)
  string(JSON identical GET "${report}" identical)
  string(JSON peak GET "${report}" comparison maxMM)
  if(NOT identical OR NOT peak EQUAL 0)
    message(FATAL_ERROR "Regression replay mismatch")
  endif()
  # With one substep per frame, the pin target changes on every submission.
  # Check the queued frame against its own target and drain the last frame.
  file(WRITE "${tmp}/pins.json" [=[{
    "format":"nedo.scene/1", "frames":5, "substeps":1, "iterations":1, "gravity":[0,0,0],
    "meshes":[{"name":"patch", "type":"cloth", "pins":[0], "triangles":[[0,1,2]],
      "positions":[[0,0,0],[0,0.1,0],[0,0,0.1]],
      "targets":[[[0.001,0,0],[0,0.1,0],[0,0,0.1]],
                 [[0.002,0,0],[0,0.1,0],[0,0,0.1]],
                 [[0.003,0,0],[0,0.1,0],[0,0,0.1]],
                 [[0.004,0,0],[0,0.1,0],[0,0,0.1]]]}]
  }]=])
  check_command(0 "${tmp}/pins.json" "${tmp}/pins")
  string(JSON pin_error GET "${result}" pinMaxMM)
  if(pin_error GREATER 0.0001)
    message(FATAL_ERROR "Moving pin readback error: ${pin_error} mm")
  endif()
  coordinate(pins 0 1 0.003999 0.004001)
  # Slide a triangle obstacle sideways without changing its plane. The cloth
  # must move with it through barycentric contact friction.
  file(WRITE "${tmp}/slide.json" [=[{
    "format":"nedo.scene/1", "frames":2, "gravity":[0,0,0],
    "meshes":[
      {"name":"patch","type":"cloth","positions":[[0,0.001,0],[0,0.001,0.04],[0.04,0.001,0]],
       "triangles":[[0,1,2]]},
      {"name":"floor","type":"trimesh","positions":[[-1,0,-1],[-1,0,2],[2,0,-1]],
       "targets":[[[-0.998,0,-1],[-0.998,0,2],[2.002,0,-1]]],"triangles":[[0,1,2]]}]
  }]=])
  check_command(0 "${tmp}/slide.json" "${tmp}/slide")
  expect_field(slide filterRings 2)
  expect_field(slide scaleScope global)
  expect_field(slide substeps 10)
  expect_field(slide iterations 30)
  coordinate(slide 0 1 0.00001 0.01)
  file(READ "${tmp}/slide.json" slide)
  string(JSON free SET "${slide}" bodyContactStiffness 0)
  file(WRITE "${tmp}/free.json" "${free}")
  check_command(0 "${tmp}/free.json" "${tmp}/free")
  coordinate(free 0 1 -0.00001 0.00001)
  check_command(0 --analyze "${tmp}/slide.json" "${tmp}/slide")
  check_command(1 --analyze "${tmp}/slide.json" "${tmp}/slide" --max-penetration-mm 0)
  # One 20 mm inertial step spans several 8.5 mm contact budgets. A
  # single truncated prediction would stop far short of the target.
  file(WRITE "${tmp}/inertial.json" [=[{
    "format":"nedo.scene/1", "frames":2, "fps":50, "substeps":1, "iterations":1,
    "initialization":"inertial", "gravity":[0,0,0],
    "meshes":[{"name":"test","type":"cloth","positions":[[0,0,0],[0,1,0],[0,0,1]],
               "velocities":[[1,0,0],[1,0,0],[1,0,0]],"triangles":[[0,1,2]],
               "material":{"dampingRate":0}}]
  }]=])
  check_command(0 "${tmp}/inertial.json" "${tmp}/inertial")
  coordinate(inertial 0 1 0.019 0.021)
  check_command(0 "${tmp}/legacy" "${tmp}/seat")
  expect_field(seat analyticColliders 1)
  expect_field(seat externalForces 1)
  expect_field(seat deterministic ON)
  check_command(0 "${tmp}/legacy" "${tmp}/previous" --no-determinism --checkpoint 05)
  expect_field(previous deterministic OFF)
  expect_field(previous analyticColliders 1)
  check_command(0 "${example}/sleeve.json" "${tmp}/drape")
  expect_field(drape surfaceAttachments 2)
  expect_field(drape solverGroups 2)
  expect_field(drape deterministic ON)
  check_command(0 "${example}/sleeve.json" "${tmp}/float" --checkpoint 08 --no-determinism)
  expect_field(float deterministic OFF)
  expect_field(float checkpoint "2026-12-08")
  # The top corners follow the live surface with a 6 mm normal offset.
  coordinate(drape 5 1 0.026 0.034)
  coordinate(drape 7 1 0.026 0.034)
  string(JSON lap SET "${sleeve}" meshes 0 regularization "\"laplacian\"")
  string(JSON lap SET "${lap}" scaleScope "\"global\"")
  file(WRITE "${tmp}/lap.json" "${lap}")
  check_command(0 "${tmp}/lap.json" "${tmp}/lap" --checkpoint 08)
  expect_field(lap solverGroups 1)
  foreach(mode IN ITEMS direct cached)
    string(JSON scene SET "${contacts}" collisionBackend "\"${mode}\"")
    file(WRITE "${tmp}/${mode}.json" "${scene}")
    check_command(0 "${tmp}/${mode}.json" "${tmp}/${mode}")
    expect_field(${mode} solverGroups 5)
    expect_field(${mode} filterRings 2)
    expect_field(${mode} bodyContactStiffness 1000.0)
    expect_field(${mode} analyticColliders 5)
    # Patches 0-3 land on separate primitives. Patch 4 lands on the lower plane.
    foreach(i RANGE 0 3)
      coordinate(${mode} ${i} 2 -0.003 0.06)
    endforeach()
    coordinate(${mode} 4 2 -0.065 -0.02)
  endforeach()
  # Layer, global and indexed component pooling. Cover both checkpoint choices,
  # springs, animated skin, the moving cylinder and both collision paths.
  check_repeatable("${tmp}/legacy" dated 05)
  check_repeatable("${tmp}/lap.json" global 08)
  check_repeatable("${tmp}/cached.json" panels 05)
  check_repeatable("${example}/sleeve.json" sleeve 05)
  coordinate(sleeve-a 5 1 0.026 0.034)
  coordinate(sleeve-a 7 1 0.026 0.034)
  # Two components share a peak-reduction workgroup. The second component
  # must have the same counts, gradient scale and motion as it has on its own.
  set(isolated [=[{
    "format":"nedo.scene/1", "frames":4, "substeps":3, "iterations":4,
    "scaleScope":"component",
    "meshes":[{"name":"cloth","type":"cloth","pins":[0],
      "positions":[[0,0,0],[0.1,0,0],[0,0,0.1]],"triangles":[[0,1,2]]}]
  }]=])
  string(JSON together SET "${isolated}" meshes 0 positions
    "[[2,0,0],[2.2,0,0],[2,0,0.2],[0,0,0],[0.1,0,0],[0,0,0.1]]")
  string(JSON together SET "${together}" meshes 0 triangles "[[0,1,2],[3,4,5]]")
  string(JSON together SET "${together}" meshes 0 pins "[0,1,3]")
  foreach(scene IN ITEMS isolated together)
    file(WRITE "${tmp}/${scene}.json" "${${scene}}")
    check_command(0 "${tmp}/${scene}.json" "${tmp}/${scene}")
  endforeach()
  # Each triangle contributes 3 vertices x 3 coordinates x 4 bytes per frame.
  foreach(frame RANGE 1 3)
    math(EXPR solo_offset "${frame} * 36")
    math(EXPR pair_offset "${frame} * 72 + 36")
    file(READ "${tmp}/isolated/web-dat.f32" solo OFFSET ${solo_offset} LIMIT 36 HEX)
    file(READ "${tmp}/together/web-dat.f32" pair OFFSET ${pair_offset} LIMIT 36 HEX)
    if(NOT solo OR NOT solo STREQUAL pair)
      message(FATAL_ERROR "Component motion changed on frame ${frame}")
    endif()
  endforeach()
  # Force sampling, triangle-level contact, and bilateral filtering.
  check_command(0 "${example}/gust.json" "${tmp}/gust")
  expect_field(gust externalForces 1)
  coordinate(gust 1 2 0.003 0.06)
  coordinate(gust 0 2 0 0)
  file(READ "${tmp}/slide.json" floor)
  string(JSON floor SET "${floor}" meshes 1 collisionMask 0)
  file(WRITE "${tmp}/skip.json" "${floor}")
  check_command(0 "${tmp}/skip.json" "${tmp}/skip")
  coordinate(skip 0 1 -0.00001 0.00001)
  # A 10 mm sphere moves up through a face, far from all three corners.
  set(peg [=[{
    "format":"nedo.scene/1","frames":4,"gravity":[0,0,0],
    "meshes":[{"name":"patch","type":"cloth","triangles":[[0,1,2]],
      "positions":[[-0.05,0,-0.04],[0,0,0.06],[0.05,0,-0.04]],
      "collisionGroup":1,"collisionMask":2}],
    "colliders":[{"type":"sphere","radius":0.01,"collisionGroup":2,"collisionMask":1,
      "center":[[0,-0.016,0],[0,-0.01,0],[0,-0.004,0],[0,0.002,0]]}]
  }]=])
  file(WRITE "${tmp}/peg.json" "${peg}")
  check_repeatable("${tmp}/peg.json" moving 05)
  expect_field(moving-a surfaceContacts ON)
  foreach(i RANGE 0 2)
    coordinate(moving-a ${i} 2 0.01 0.04)
  endforeach()
  check_command(0 --analyze "${tmp}/peg.json" "${tmp}/moving-a" --max-penetration-mm 0.5)
  foreach(side IN ITEMS meshes colliders)
    # Restrict the mask to the object's own group, excluding the other.
    string(JSON group GET "${peg}" ${side} 0 collisionGroup)
    string(JSON masked SET "${peg}" ${side} 0 collisionMask "${group}")
    file(WRITE "${tmp}/${side}.json" "${masked}")
    check_command(0 "${tmp}/${side}.json" "${tmp}/${side}")
    coordinate(${side} 0 2 -0.0001 0.0001)
    check_command(3 --analyze "${tmp}/${side}.json" "${tmp}/${side}" --max-penetration-mm 5)
  endforeach()
  string(JSON pair REMOVE "${peg}" colliders)
  string(JSON pair SET "${pair}" meshes 1 [=[{
    "name":"floor","type":"cloth","pins":[0,1,2],"triangles":[[0,1,2]],
    "positions":[[-0.1,-0.0005,-0.1],[0,-0.0005,0.1],[0.1,-0.0005,-0.1]],
    "collisionGroup":2,"collisionMask":1}]=])
  file(WRITE "${tmp}/pair.json" "${pair}")
  check_command(0 "${tmp}/pair.json" "${tmp}/pair")
  coordinate(pair 0 2 0.005 0.1)
  string(JSON pair SET "${pair}" meshes 1 collisionMask 2)
  file(WRITE "${tmp}/apart.json" "${pair}")
  check_command(0 "${tmp}/apart.json" "${tmp}/apart")
  coordinate(apart 0 2 -0.005 0.005)
  check_repeatable("${example}/contacts.json" components32 05 --fp32)
  expect_field(components32-a precision f32)
  expect_field(components32-a sha 3e6d141a712e698187c412a0b49b60dcc3007f7c4baed737f2a97cc9f780df56)
  coordinate(components32-a 3 2 -0.003 0.06)
  check_repeatable("${tmp}/lap.json" global32 08 --fp32)
  expect_field(global32-a precision f32)
  expect_field(global32-a sha 722d023992e29fbc9c9500164a5200ae0ac21ea6a4576c8d4cf8fc1e8e9f2112)
  check_command(0 "${example}/contacts.json" "${tmp}/float32" --fp32 --no-determinism)
  expect_field(float32 deterministic OFF)
  # A large spring must fail explicitly instead of wrapping a u32 force sum.
  string(JSON overflow SET "${sleeve}" attachments 0 offset "[0,0,1]")
  string(JSON overflow SET "${overflow}" attachments 0 stiffness "100000")
  string(JSON overflow SET "${overflow}" attachments 0 maxForce "0")
  file(WRITE "${tmp}/overflow.json" "${overflow}")
  check_command(0 --validate "${tmp}/overflow.json")
  check_command(1 "${tmp}/overflow.json" "${tmp}/overflow")
  if(NOT last_error MATCHES "Deterministic force accumulator overflow")
    message(FATAL_ERROR "Unexpected overflow diagnostic: ${last_error}")
  endif()
  if(EXISTS "${tmp}/overflow/web-dat.f32")
    message(FATAL_ERROR "Published overflowed positions")
  endif()
endif()
file(REMOVE_RECURSE "${tmp}")
