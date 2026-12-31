cmake_minimum_required(VERSION 3.18)
project(cambricon_python_wheel LANGUAGES CXX)

set(ep_source "$ENV{CAMBRICON_EP_SOURCE}")
if(NOT ep_source)
  set(ep_source "${CMAKE_CURRENT_SOURCE_DIR}/../../../../onnxruntime-ep-cambricon")
endif()
get_filename_component(ep_source "${ep_source}" ABSOLUTE)
if(NOT EXISTS "${ep_source}/python/cambricon_session.py")
  message(FATAL_ERROR "Set CAMBRICON_EP_SOURCE to the onnxruntime-ep-cambricon checkout")
endif()
if(NOT DEFINED ENV{ORT_INCLUDE_DIR} AND DEFINED ENV{CAMBRICON_DEPS})
  set(ORT_INCLUDE_DIR "$ENV{CAMBRICON_DEPS}/ort/include" CACHE PATH "ORT public headers")
endif()

# Use the EP's build rules, with only the wheel's install destinations.
add_subdirectory("${ep_source}" ep EXCLUDE_FROM_ALL)
install(TARGETS onnxruntime_ep_cambricon LIBRARY DESTINATION onnxruntime_ep_cambricon/lib)
install(FILES "${ep_source}/python/cambricon_session.py"
        DESTINATION onnxruntime_ep_cambricon RENAME _session.py)
