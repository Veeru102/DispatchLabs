cmake_minimum_required(VERSION 3.18)
project(dispatch_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# One set of flags for this code and for every baseline compiled alongside it, so a
# comparison measures algorithms rather than compiler settings.
set(DISPATCH_OPT_FLAGS -O3)

add_library(dispatch_routing STATIC src/ch_build.cpp src/ch_io.cpp src/ch_query.cpp src/knn.cpp
            src/cch.cpp src/nested_dissection.cpp src/td.cpp src/service.cpp)
target_include_directories(dispatch_routing PUBLIC src)
# Nested dissection tries its four cut directions on separate threads.
find_package(Threads REQUIRED)
target_link_libraries(dispatch_routing PUBLIC Threads::Threads)
target_compile_options(dispatch_routing PRIVATE ${DISPATCH_OPT_FLAGS} -Wall -Wextra -Wpedantic)
set_target_properties(dispatch_routing PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Standalone randomized cross-check against Dijkstra; built with sanitizers when asked.
option(DISPATCH_NATIVE_CHECKS "Build the standalone check program" OFF)
if(DISPATCH_NATIVE_CHECKS)
  add_executable(check_ch tests/check_ch.cpp src/ch_build.cpp src/ch_io.cpp src/ch_query.cpp src/knn.cpp
                 src/cch.cpp src/nested_dissection.cpp src/td.cpp src/service.cpp)
  target_include_directories(check_ch PRIVATE src)
  target_link_libraries(check_ch PRIVATE Threads::Threads)
  target_compile_options(check_ch PRIVATE -O1 -g -Wall -Wextra -fsanitize=address,undefined
                                          -fno-omit-frame-pointer -fno-sanitize-recover=all)
  target_link_options(check_ch PRIVATE -fsanitize=address,undefined)
endif()

# Queries racing metric changes, under ThreadSanitizer (which cannot share a build with ASan).
option(DISPATCH_NATIVE_TSAN "Build the concurrency check program under ThreadSanitizer" OFF)
if(DISPATCH_NATIVE_TSAN)
  add_executable(check_concurrency tests/check_concurrency.cpp src/ch_build.cpp src/ch_io.cpp
                 src/ch_query.cpp src/cch.cpp src/nested_dissection.cpp src/td.cpp src/service.cpp)
  target_include_directories(check_concurrency PRIVATE src)
  target_link_libraries(check_concurrency PRIVATE Threads::Threads)
  target_compile_options(check_concurrency PRIVATE -O1 -g -Wall -Wextra -fsanitize=thread
                                                   -fno-omit-frame-pointer)
  target_link_options(check_concurrency PRIVATE -fsanitize=thread)
endif()

if(SKBUILD OR DISPATCH_NATIVE_PYTHON)
  find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(_core NB_STATIC src/bindings.cpp)
  target_compile_options(_core PRIVATE ${DISPATCH_OPT_FLAGS})
  target_link_libraries(_core PRIVATE dispatch_routing)
  install(TARGETS _core LIBRARY DESTINATION dispatch_native)

  if(DISPATCH_ROUTINGKIT_DIR)
    # RoutingKit, compiled from source with the same flags. Only the files its contraction
    # hierarchies (static and customizable) need: no OSM loader, so no zlib or protobuf.
    # Without OpenMP (Apple clang has none) its parallel customization runs on one thread.
    set(RK ${DISPATCH_ROUTINGKIT_DIR})
    add_library(routingkit STATIC
      ${RK}/src/contraction_hierarchy.cpp
      ${RK}/src/customizable_contraction_hierarchy.cpp
      ${RK}/src/nested_dissection.cpp
      ${RK}/src/bit_vector.cpp
      ${RK}/src/bit_select.cpp
      ${RK}/src/graph_util.cpp
      ${RK}/src/id_mapper.cpp
      ${RK}/src/timer.cpp)
    target_include_directories(routingkit PUBLIC ${RK}/include)
    target_compile_options(routingkit PRIVATE ${DISPATCH_OPT_FLAGS} -w)
    set_target_properties(routingkit PROPERTIES POSITION_INDEPENDENT_CODE ON)
    nanobind_add_module(_routingkit NB_STATIC src/routingkit_bindings.cpp)
    target_compile_options(_routingkit PRIVATE ${DISPATCH_OPT_FLAGS})
    target_link_libraries(_routingkit PRIVATE routingkit dispatch_routing)
    install(TARGETS _routingkit LIBRARY DESTINATION dispatch_native)
  endif()
endif()
