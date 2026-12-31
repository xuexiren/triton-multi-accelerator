cmake_minimum_required(VERSION 3.31.8)
project(triton_multi_accelerator LANGUAGES C CXX)

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/src/server/TRITON_VERSION" TRITON_VERSION LIMIT_COUNT 1)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(TRITON_MIN_CXX_STANDARD 20)
set(BUILD_TESTING OFF CACHE BOOL "Build Triton upstream unit tests")
set(TRITON_ENABLE_LOGGING ON)
set(TRITON_ENABLE_STATS ON)
set(TRITON_ENABLE_ENSEMBLE ON)
option(TRITON_EMBED_PYTHON "Initialize CPython for the Ascend backend" OFF)
set(TRITON_COMMON_ENABLE_PROTOBUF_PYTHON OFF CACHE BOOL "")
set(TRITON_COMMON_ENABLE_GRPC ON CACHE BOOL "" FORCE)
# The server and Core must register each protobuf descriptor only once.
set(TRITON_COMMON_SHARED_PROTO ON)
find_package(Protobuf REQUIRED)
find_package(gRPC CONFIG QUIET)
if(NOT gRPC_FOUND)
  set(gRPC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/compat/grpc")
  find_package(gRPC CONFIG REQUIRED)
endif()

set(FETCHCONTENT_SOURCE_DIR_REPO-COMMON "${CMAKE_CURRENT_SOURCE_DIR}/src/common")
include_directories(BEFORE "${CMAKE_CURRENT_SOURCE_DIR}/compat")
add_subdirectory(src/core/src core)

set(EVHTP_DISABLE_REGEX ON CACHE BOOL "")
set(EVHTP_DISABLE_SSL ON CACHE BOOL "")
set(EVHTP_TRITON_ENABLE_HTTP_CONTIGUOUS ON CACHE BOOL "")
add_subdirectory(src/third_party/libevhtp evhtp EXCLUDE_FROM_ALL)

set(server "${CMAKE_CURRENT_SOURCE_DIR}/src/server/src")
add_executable(tritonserver
  ${server}/main.cc ${server}/classification.cc ${server}/command_line_parser.cc
  ${server}/common.cc ${server}/shared_memory_manager.cc ${server}/triton_signal.cc
  ${server}/http_server.cc ${server}/orca_http.cc)
set_target_properties(tritonserver PROPERTIES
  BUILD_RPATH_USE_ORIGIN TRUE
  BUILD_RPATH "$ORIGIN/../lib")
target_include_directories(tritonserver PRIVATE src/core/include src/common/include)
target_compile_definitions(tritonserver PRIVATE TRITON_ENABLE_HTTP=1 TRITON_ENABLE_LOGGING=1 TRITON_ENABLE_STATS=1)
target_link_libraries(tritonserver PRIVATE triton-core triton-common-logging triton-common-json
  triton-common-async-work-queue triton-common-error evhtp event_pthreads event re2 b64 z dl pthread rt)

if(TRITON_EMBED_PYTHON)
  find_package(Python3 3.11 EXACT REQUIRED COMPONENTS Interpreter Development.Embed)
  set_source_files_properties(${server}/main.cc PROPERTIES COMPILE_DEFINITIONS main=TritonServerMain)
  target_sources(tritonserver PRIVATE compat/server_main.cc)
  target_link_libraries(tritonserver PRIVATE Python3::Python)
endif()

target_sources(tritonserver PRIVATE
  ${server}/grpc/grpc_server.cc ${server}/grpc/grpc_utils.cc
  ${server}/grpc/infer_handler.cc ${server}/grpc/stream_infer_handler.cc)
target_include_directories(tritonserver PRIVATE ${server} ${server}/grpc)
target_compile_definitions(tritonserver PRIVATE TRITON_ENABLE_GRPC=1)
target_link_libraries(tritonserver PRIVATE proto-library grpc-service-library
  grpc-health-library gRPC::grpc++ triton-common-table-printer)
set_target_properties(proto-library PROPERTIES OUTPUT_NAME triton-model-proto
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
