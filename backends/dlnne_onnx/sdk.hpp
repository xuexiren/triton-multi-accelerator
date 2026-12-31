#pragma once

#include <cuda_runtime_api.h>
#include <dlnne/dlnne.h>
#include <memory>
#include <stdexcept>
#include <string>

namespace nne = dl::nne;

inline void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

struct DeviceError : std::runtime_error {
  cudaError_t status;
  DeviceError(cudaError_t code, const char* operation)
      : std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code)), status(code) {}
  bool fatal() const {
    return status == cudaErrorIllegalAddress || status == cudaErrorLaunchFailure ||
           status == cudaErrorAssert || status == cudaErrorECCUncorrectable ||
           status == cudaErrorDeviceUninitialized;
  }
};

inline void device_call(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw DeviceError(status, operation);
}

struct EngineDeleter {
  template<class T> void operator()(T* ptr) const { ptr->Destroy(); }
};

template<class T> using Owned = std::unique_ptr<T, EngineDeleter>;

template<class T> Owned<T> own(T* value, const char* operation) {
  require(value != nullptr, operation);
  return Owned<T>(value);
}
