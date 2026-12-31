#pragma once
#include "sdk.hpp"
#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

// The socket carries batch sizes and device IPC handles, never tensor data.
template<class T> inline void send_batch_message(int socket, const T& value) {
  ssize_t n;
  do { n = send(socket, &value, sizeof(value), MSG_NOSIGNAL); } while (n < 0 && errno == EINTR);
  require(n == sizeof(value), "send DLNNE worker message");
}

template<class T> inline bool receive_batch_message(int socket, T& value) {
  ssize_t n;
  do { n = recv(socket, &value, sizeof(value), MSG_TRUNC); } while (n < 0 && errno == EINTR);
  if (n == 0) return false;
  require(n == sizeof(value), "receive DLNNE worker message");
  return true;
}

inline bool device_ipc_available(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  DeviceError error(status, operation);
  if (error.fatal()) throw error;
  std::fprintf(stderr, "dlnne_onnx: %s; using shared host buffers\n", error.what());
  cudaGetLastError();
  return false;
}

struct SharedBuffer {
  char* data = nullptr;
  size_t size = 0;
  void map(const std::string& path, size_t bytes, bool create) {
    require(bytes && bytes <= static_cast<uint64_t>(std::numeric_limits<off_t>::max()), "invalid batch buffer size");
    int fd = open(path.c_str(), O_RDWR | O_CLOEXEC | (create ? O_CREAT | O_EXCL : 0), 0600);
    require(fd >= 0, "open shared batch buffer");
    // Reserve backing storage before exposing the mapping to either process.
    int status = create ? posix_fallocate(fd, 0, bytes) : 0;
    struct stat st{};
    void* ptr = MAP_FAILED;
    if (status == 0 && fstat(fd, &st) == 0 && st.st_size == static_cast<off_t>(bytes))
      ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    require(ptr != MAP_FAILED, "allocate or map shared batch buffer");
    data = static_cast<char*>(ptr);
    size = bytes;
  }
  ~SharedBuffer() { if (data) munmap(data, size); }
};

inline size_t allocation_size(size_t stride, size_t batch, size_t offset) {
  require(stride && batch <= (std::numeric_limits<size_t>::max() - offset) / stride,
          "batch buffer too large");
  return offset + stride * batch;
}
