#include "batch_worker.hpp"
#include <cstring>
#include <atomic>
#include <iomanip>
#include <triton/core/tritonbackend.h>
#define PICOJSON_USE_INT64
#include <picojson.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <vector>

extern char** environ;
namespace fs = std::filesystem;
namespace {
using Error = TRITONSERVER_Error;
using Type = TRITONSERVER_DataType;

void check(Error* e) {
  if (e) {
    std::string msg = TRITONSERVER_ErrorMessage(e);
    TRITONSERVER_ErrorDelete(e);
    throw std::runtime_error(msg);
  }
}
void report(Error* e) {
  if (e) {
    std::fprintf(stderr, "dlnne_onnx: %s\n", TRITONSERVER_ErrorMessage(e));
    TRITONSERVER_ErrorDelete(e);
  }
}
Error* failure(const std::exception& e) {
  return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL, e.what());
}
uint64_t now() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct CompilerDirectory {
  char path[32] = "/tmp/dlnne-build-XXXXXX";
  CompilerDirectory() { require(mkdtemp(path), "create private compiler directory"); }
  ~CompilerDirectory() { std::error_code ec; fs::remove_all(path, ec); }
};

struct Worker {
  int socket = -1;
  pid_t pid = -1;
  int join() {
    int status = 0;
    pid_t result;
    do { result = waitpid(pid, &status, 0); } while (result == -1 && errno == EINTR);
    pid = -1;
    return result > 0 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  }
  ~Worker() {
    if (socket >= 0) {
      // A CANN helper may have forked with a duplicate of this endpoint.
      shutdown(socket, SHUT_RDWR);
      close(socket);
    }
    if (pid > 0) join();
  }
};

Owned<nne::Engine> compile(std::string script, const fs::path& model, int device, int max_batch,
                           CompilerDirectory& work, Worker& worker) {
  std::string path = fs::absolute(model).string(), id = std::to_string(device);
  std::string batch = std::to_string(max_batch);
  char child_fd[] = "3";
  char* args[] = {script.data(), work.path, path.data(), id.data(), batch.data(), child_fd, nullptr};
  int pair[2];
  require(socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair) == 0, "create DLNNE worker socket");
  worker.socket = pair[0];
  posix_spawn_file_actions_t actions;
  int error = posix_spawn_file_actions_init(&actions);
  if (!error) {
    error = posix_spawn_file_actions_adddup2(&actions, pair[1], 3);
    if (!error) {
      pid_t child;
      error = posix_spawn(&child, script.c_str(), &actions, nullptr, args, environ);
      if (!error) worker.pid = child;
    }
    posix_spawn_file_actions_destroy(&actions);
  }
  close(pair[1]);
  require(!error, "start DLNNE compiler");
  int ready;
  if (receive_batch_message(worker.socket, ready) && ready == 1) {
    require(max_batch > 0, "invalid DLNNE batch worker handshake");
    return nullptr;
  }
  require(worker.join() == 0, "DLNNE compilation failed for " + path + " (see compiler log)");
  close(worker.socket);
  worker.socket = -1;
  std::ifstream file(fs::path(work.path) / "engine.bin", std::ios::binary | std::ios::ate);
  auto size = file.tellg();
  require(size > 0, "empty DLNNE engine");
  std::vector<char> data(static_cast<size_t>(size));
  file.seekg(0);
  require(static_cast<bool>(file.read(data.data(), size)), "read compiled DLNNE engine");
  return own(nne::Deserialize(data.data(), data.size()), "deserialize DLNNE engine");
}

Type datatype(nne::DataType type) {
  switch (type) {
    case nne::kFLOAT32: return TRITONSERVER_TYPE_FP32;
    case nne::kFLOAT16: return TRITONSERVER_TYPE_FP16;
    case nne::kFLOAT64: return TRITONSERVER_TYPE_FP64;
    case nne::kINT8: return TRITONSERVER_TYPE_INT8;
    case nne::kINT16: return TRITONSERVER_TYPE_INT16;
    case nne::kINT32: return TRITONSERVER_TYPE_INT32;
    case nne::kINT64: return TRITONSERVER_TYPE_INT64;
    case nne::kUINT8: return TRITONSERVER_TYPE_UINT8;
    case nne::kUINT16: return TRITONSERVER_TYPE_UINT16;
    case nne::kUINT32: return TRITONSERVER_TYPE_UINT32;
    case nne::kUINT64: return TRITONSERVER_TYPE_UINT64;
    case nne::kBOOL: return TRITONSERVER_TYPE_BOOL;
    case nne::kBFLOAT16: return TRITONSERVER_TYPE_BF16;
    default: throw std::runtime_error("unsupported DLNNE tensor datatype");
  }
}

struct DeviceFree { void operator()(void* p) const { cudaFree(p); } };
struct Binding {
  std::string name;
  Type type;
  std::vector<int64_t> dims;
  size_t bytes;
  size_t host_offset = 0;
  bool input;
  std::unique_ptr<void, DeviceFree> memory;
};

struct Instance {
  int device;
  int max_batch;
  std::atomic<bool> failed{false};
  std::unique_ptr<CompilerDirectory> work;
  SharedBuffer host;
  Owned<nne::Engine> engine;
  Owned<nne::ExecutionContext> context;
  std::vector<Binding> bindings;
  std::vector<void*> addresses;
  // Stop the importing worker before releasing its device bindings.
  Worker worker;

  Instance(int id, const fs::path& backend_dir, const fs::path& file, const picojson::value& config) : device(id) {
    device_call(cudaSetDevice(device), "select Denglin instance device");
    max_batch = config.contains("max_batch_size") ? config.get("max_batch_size").get<int64_t>() : 0;
    for (const char* field : {"input", "output"}) {
      require(config.get(field).is<picojson::array>() && !config.get(field).get<picojson::array>().empty(),
              std::string("dlnne_onnx requires explicit model ") + field + " tensors");
    }
    work = std::make_unique<CompilerDirectory>();
    engine = compile((backend_dir / "compile-model.sh").string(), file, device, max_batch, *work, worker);
    std::ifstream metadata;
    int count;
    if (engine) {
      work.reset();
      if (max_batch) require(engine->GetMaxBatchSize() >= max_batch, "engine batch capacity below configuration");
      context = own(engine->CreateExecutionContext(), "create DLNNE context");
      count = engine->GetNbBindings();
    } else {
      metadata.open(fs::path(work->path) / "bindings");
      metadata.exceptions(std::ios::failbit | std::ios::badbit);
      metadata >> count;
    }
    require(count > 0, "empty DLNNE binding list");
    size_t total = 0;
    for (int i = 0; i < count; ++i) {
      Binding b{};
      if (engine) {
        const char* name = engine->GetBindingName(i);
        require(name != nullptr, "unnamed DLNNE engine binding");
        b.name = name;
        b.input = engine->BindingIsInput(i);
        b.type = datatype(engine->GetBindingDataType(i));
        auto shape = engine->GetBindingDimensions(i);
        require(shape.nbDims >= 0 && shape.nbDims <= nne::Dims::MAX_DIMS, "invalid binding rank");
        if (max_batch > 0) require(shape.nbDims && shape.d[0] == 1, "implicit binding requires batch 1: " + b.name);
        b.dims.assign(shape.d + (max_batch > 0), shape.d + shape.nbDims);
      } else {
        int type, rank;
        metadata >> std::quoted(b.name) >> b.input >> type >> rank;
        require(rank >= 0 && rank < nne::Dims::MAX_DIMS, "invalid explicit binding rank");
        b.type = datatype(static_cast<nne::DataType>(type));
        b.dims.resize(rank);
        for (auto& dim : b.dims) metadata >> dim;
      }
      b.bytes = TRITONSERVER_DataTypeByteSize(b.type);
      for (auto dim : b.dims) {
        require(dim > 0 && b.bytes <= std::numeric_limits<size_t>::max() / static_cast<size_t>(dim),
                "expected concrete, positive dimensions for " + b.name);
        b.bytes *= dim;
      }
      if (engine) {
        void* ptr = nullptr;
        device_call(cudaMalloc(&ptr, allocation_size(b.bytes, std::max(1, max_batch), 0)), "allocate binding");
        b.memory.reset(ptr);
        addresses.push_back(ptr);
      } else {
        b.host_offset = total;
        total = allocation_size(b.bytes, max_batch, total);
      }
      bindings.push_back(std::move(b));
    }
    if (!engine) setup_worker_buffers(total);
    for (bool input : {true, false}) {
      const auto& items = config.get(input ? "input" : "output").get<picojson::array>();
      size_t matched = 0;
      for (const auto& item : items) {
        const auto name = item.get("name").get<std::string>();
        auto& b = find(name, input);
        require(item.get("data_type").to_str() == std::string("TYPE_") +
                TRITONSERVER_DataTypeString(b.type), "configured datatype mismatch for " + name);
        const bool reshape = item.contains("reshape");
        const auto& spec = reshape ? item.get("reshape").get("shape") : item.get("dims");
        const picojson::array scalar;
        require(spec.is<picojson::array>() || (reshape && spec.is<picojson::null>()), "invalid shape for " + name);
        const auto& dims = spec.is<picojson::array>() ? spec.get<picojson::array>() : scalar;
        // The vendor YOLO config keeps the ONNX singleton in its per-sample reshape.
        if (max_batch && dims.size() == b.dims.size() + 1 && dims[0].to_str() == "1")
          b.dims.insert(b.dims.begin(), 1);
        require(dims.size() == b.dims.size(), "configured rank mismatch for " + name);
        for (size_t k = 0; k < dims.size(); ++k) {
          auto dim = std::stoll(dims[k].to_str());
          require(dim == -1 || dim == b.dims[k], "configured dimension mismatch for " + name);
        }
        ++matched;
      }
      if (input) require(matched == static_cast<size_t>(std::count_if(bindings.begin(), bindings.end(),
          [](const Binding& b){return b.input;})), "model config must list every input");
    }
  }
  void setup_worker_buffers(size_t total) {
    std::vector<cudaIpcMemHandle_t> handles;
    for (auto& binding : bindings) {
      void* ptr = nullptr;
      device_call(cudaMalloc(&ptr, binding.bytes * max_batch), "allocate dynamic binding");
      binding.memory.reset(ptr);
      cudaIpcMemHandle_t handle;
      if (!device_ipc_available(cudaIpcGetMemHandle(&handle, ptr), "export dynamic binding")) break;
      handles.push_back(handle);
    }
    const int use_ipc = handles.size() == bindings.size();
    send_batch_message(worker.socket, use_ipc);
    if (use_ipc) {
      for (const auto& handle : handles) send_batch_message(worker.socket, handle);
    }
    int imported;
    require(receive_batch_message(worker.socket, imported), "initialize DLNNE worker bindings");
    if (imported) return;

    // Devices without IPC support keep the host mapping as a fallback.
    for (auto& binding : bindings) binding.memory.reset();
    host.map((fs::path(work->path) / "tensors").string(), total, true);
    send_batch_message(worker.socket, 1);
    int ready;
    require(receive_batch_message(worker.socket, ready) && ready == 1, "initialize DLNNE host buffers");
  }

  Error* readiness() {
    if (!failed.load()) {
      if (worker.pid > 0) {
        // Inspect the child without reaping it or consuming its inference reply.
        siginfo_t info{};
        int status;
        do { status = waitid(P_PID, worker.pid, &info, WEXITED | WNOHANG | WNOWAIT); }
        while (status < 0 && errno == EINTR);
        if (status == 0 && info.si_pid == 0) return nullptr;
      } else {
        cudaDeviceProp properties;
        const auto status = cudaGetDeviceProperties(&properties, device);
        if (status == cudaSuccess) return nullptr;
        if (!DeviceError(status, "probe Denglin device").fatal())
          return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_UNAVAILABLE, cudaGetErrorString(status));
      }
      failed.store(true);
    }
    return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_UNAVAILABLE,
                                 "Denglin instance lost its worker or device; reload the instance");
  }

  Error* execution_error(const std::exception& e) {
    const auto* error = dynamic_cast<const DeviceError*>(&e);
    if (error && error->fatal()) failed.store(true);
    return failure(e);
  }

  ~Instance() { cudaSetDevice(device); }
  Binding& find(const std::string& name, bool input) {
    for (auto& b : bindings) if (b.name == name && b.input == input) return b;
    throw std::runtime_error("unknown DLNNE binding " + name);
  }

  int copy_inputs(TRITONBACKEND_Request* request, int sample_offset) {
    int batch = 0;
    for (const auto& b : bindings) {
      if (!b.input) continue;
      TRITONBACKEND_Input* input;
      check(TRITONBACKEND_RequestInput(request, b.name.c_str(), &input));
      Type type;
      const int64_t* shape;
      uint32_t rank, count;
      uint64_t bytes;
      check(TRITONBACKEND_InputProperties(input, nullptr, &type, &shape, &rank, &bytes, &count));
      require(type == b.type && rank == b.dims.size() + (max_batch > 0),
              "request tensor type or rank mismatch: " + b.name);
      int64_t samples = max_batch > 0 ? shape[0] : 1;
      require(samples > 0 && samples <= std::max(1, max_batch) - sample_offset &&
              (!batch || samples == batch), "invalid input batch size: " + b.name);
      batch = static_cast<int>(samples);
      if (max_batch > 0) ++shape;
      require(std::equal(b.dims.begin(), b.dims.end(), shape) && bytes == b.bytes * batch,
              "request tensor does not match engine: " + b.name);
      auto* buffer = b.memory ? static_cast<char*>(b.memory.get()) : host.data + b.host_offset;
      auto* dest = buffer + b.bytes * sample_offset;
      size_t offset = 0;
      for (uint32_t j = 0; j < count; ++j) {
        const void* src;
        uint64_t len;
        TRITONSERVER_MemoryType memory = TRITONSERVER_MEMORY_CPU;
        int64_t id = 0;
        check(TRITONBACKEND_InputBuffer(input, j, &src, &len, &memory, &id));
        require(memory != TRITONSERVER_MEMORY_GPU && len <= bytes - offset,
                "invalid host buffer for " + b.name);
        if (len) {
          if (b.memory) device_call(cudaMemcpy(dest + offset, src, len, cudaMemcpyHostToDevice), "copy model input");
          else std::memcpy(dest + offset, src, len);
        }
        offset += len;
      }
      require(offset == bytes, "incomplete input " + b.name);
    }
    return batch;
  }

  void execute(int batch) {
    if (engine) {
      if (!context->Execute(batch, addresses.data())) {
        device_call(cudaGetLastError(), "DLNNE Execute");
        throw std::runtime_error("DLNNE Execute failed");
      }
    } else {
      try {
        // Pageable-host H2D can return before DMA completes. The worker has a separate context.
        if (!host.data) device_call(cudaStreamSynchronize(nullptr), "finish dynamic input copies");
        send_batch_message(worker.socket, batch);
        int completed;
        require(receive_batch_message(worker.socket, completed) && completed == batch, "DLNNE batch worker failed");
      } catch (...) {
        failed.store(true);
        throw;
      }
    }
  }

  void copy_outputs(TRITONBACKEND_Request* request, TRITONBACKEND_Response* response,
                    int sample_offset, int batch) {
    uint32_t count;
    check(TRITONBACKEND_RequestOutputCount(request, &count));
    for (uint32_t j = 0; j < count; ++j) {
      const char* name;
      check(TRITONBACKEND_RequestOutputName(request, j, &name));
      const auto& b = find(name, false);
      TRITONBACKEND_Output* output;
      auto shape = b.dims;
      if (max_batch > 0) shape.insert(shape.begin(), batch);
      check(TRITONBACKEND_ResponseOutput(response, &output, name, b.type, shape.data(), shape.size()));
      TRITONSERVER_MemoryType memory = TRITONSERVER_MEMORY_CPU;
      int64_t id = 0;
      void* dst;
      size_t bytes = b.bytes * batch;
      check(TRITONBACKEND_OutputBuffer(output, &dst, bytes, &memory, &id));
      require(memory != TRITONSERVER_MEMORY_GPU, "host output buffer required");
      if (b.memory) {
        auto* src = static_cast<const char*>(b.memory.get()) + b.bytes * sample_offset;
        device_call(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "copy model output");
      } else {
        std::memcpy(dst, host.data + b.host_offset + b.bytes * sample_offset, bytes);
      }
    }
  }
};
}  // namespace

extern "C" {
Error* TRITONBACKEND_GetBackendAttribute(TRITONBACKEND_Backend*, TRITONBACKEND_BackendAttribute* attr) {
  try {
    int count = 0;
    device_call(cudaGetDeviceCount(&count), "enumerate Denglin devices");
    require(count > 0, "no visible Denglin devices");
    std::vector<uint64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    return TRITONBACKEND_BackendAttributeAddPreferredInstanceGroup(
        attr, TRITONSERVER_INSTANCEGROUPKIND_DENGLIN, 1, ids.data(), ids.size());
  } catch (const std::exception& e) { return failure(e); }
}

Error* TRITONBACKEND_ModelInstanceInitialize(TRITONBACKEND_ModelInstance* instance) {
  try {
    TRITONSERVER_InstanceGroupKind kind;
    check(TRITONBACKEND_ModelInstanceKind(instance, &kind));
    require(kind == TRITONSERVER_INSTANCEGROUPKIND_DENGLIN, "dlnne_onnx requires KIND_DENGLIN");
    int32_t id;
    check(TRITONBACKEND_ModelInstanceDeviceId(instance, &id));
    TRITONBACKEND_Model* model;
    check(TRITONBACKEND_ModelInstanceModel(instance, &model));
    TRITONBACKEND_Backend* backend;
    check(TRITONBACKEND_ModelBackend(model, &backend));
    TRITONBACKEND_ArtifactType backend_type;
    const char* backend_dir;
    check(TRITONBACKEND_BackendArtifacts(backend, &backend_type, &backend_dir));
    TRITONSERVER_Message* raw;
    check(TRITONBACKEND_ModelConfig(model, 1, &raw));
    auto deleter = [](TRITONSERVER_Message* p){report(TRITONSERVER_MessageDelete(p));};
    std::unique_ptr<TRITONSERVER_Message, decltype(deleter)> message(raw, deleter);
    const char* data;
    size_t size;
    check(TRITONSERVER_MessageSerializeToJson(raw, &data, &size));
    picojson::value config;
    require(picojson::parse(config, std::string(data, size)).empty(), "invalid config JSON");
    TRITONBACKEND_ArtifactType artifact;
    const char* path;
    uint64_t version;
    check(TRITONBACKEND_ModelRepository(model, &artifact, &path));
    check(TRITONBACKEND_ModelVersion(model, &version));
    auto name = config.get("default_model_filename").to_str();
    auto file = fs::path(path) / std::to_string(version) /
                (name.empty() || name == "null" ? "model.onnx" : name);
    auto state = std::make_unique<Instance>(id, backend_dir, file, config);
    check(TRITONBACKEND_ModelInstanceSetState(instance, state.get()));
    state.release();
    std::fprintf(stderr, "dlnne_onnx: %s loaded on Denglin device %d\n", file.c_str(), id);
    return nullptr;
  } catch (const std::exception& e) { return failure(e); }
}

Error* TRITONBACKEND_ModelInstanceReady(TRITONBACKEND_ModelInstance* instance) {
  void* state;
  if (auto* error = TRITONBACKEND_ModelInstanceState(instance, &state)) return error;
  try { return static_cast<Instance*>(state)->readiness(); }
  catch (const std::exception& e) { return failure(e); }
}

Error* TRITONBACKEND_ModelInstanceFinalize(TRITONBACKEND_ModelInstance* instance) {
  void* state;
  if (auto* err = TRITONBACKEND_ModelInstanceState(instance, &state)) return err;
  delete static_cast<Instance*>(state);
  return nullptr;
}

Error* TRITONBACKEND_ModelInstanceExecute(TRITONBACKEND_ModelInstance* instance,
                                           TRITONBACKEND_Request** requests, uint32_t count) {
  void* state;
  if (auto* err = TRITONBACKEND_ModelInstanceState(instance, &state)) return err;
  auto* model = static_cast<Instance*>(state);
  struct Result {
    TRITONBACKEND_Response* response = nullptr;
    Error* error = nullptr;
    int offset = 0;
    int samples = 0;
  };
  for (uint32_t first = 0; first < count;) {
    uint32_t limit = model->max_batch ? count : first + 1;
    const auto begin = now();
    std::vector<Result> results(limit - first);
    int batch = 0;
    for (uint32_t i = first; i < limit; ++i) {
      auto& r = results[i - first];
      r.error = TRITONBACKEND_ResponseNew(&r.response, requests[i]);
      if (r.error) continue;
      try {
        require(!model->failed.load(), "Denglin instance is unhealthy");
        device_call(cudaSetDevice(model->device), "select Denglin execution device");
        r.offset = batch;
        r.samples = model->copy_inputs(requests[i], batch);
        batch += r.samples;
      } catch (const std::exception& e) { r.error = model->execution_error(e); }
    }
    const auto start = now();
    bool executed = false;
    if (batch > 0) {
      try { model->execute(batch); executed = true; }
      catch (const std::exception& e) {
        for (auto& r : results) if (!r.error) r.error = model->execution_error(e);
      }
    }
    const auto end = now();
    for (uint32_t i = first; i < limit; ++i) {
      auto& r = results[i - first];
      if (!r.error) {
        try { model->copy_outputs(requests[i], r.response, r.offset, r.samples); }
        catch (const std::exception& e) { r.error = model->execution_error(e); }
      }
      if (r.response) report(TRITONBACKEND_ResponseSend(r.response, TRITONSERVER_RESPONSE_COMPLETE_FINAL, r.error));
      report(TRITONBACKEND_ModelInstanceReportStatistics(instance, requests[i], !r.error, begin, start, end, now()));
      report(r.error);
      report(TRITONBACKEND_RequestRelease(requests[i], TRITONSERVER_REQUEST_RELEASE_ALL));
    }
    if (executed) report(TRITONBACKEND_ModelInstanceReportBatchStatistics(instance, batch, begin, start, end, now()));
    first = limit;
  }
  return nullptr;
}
}
