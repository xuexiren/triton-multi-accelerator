#include "batch_worker.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <vector>

namespace {
size_t element_bytes(nne::DataType type) {
  switch (type) {
    case nne::kUINT8: case nne::kINT8: case nne::kBOOL: return 1;
    case nne::kUINT16: case nne::kINT16: case nne::kFLOAT16: case nne::kBFLOAT16: return 2;
    case nne::kUINT32: case nne::kINT32: case nne::kFLOAT32: return 4;
    case nne::kUINT64: case nne::kINT64: case nne::kFLOAT64: return 8;
    default: throw std::runtime_error("unsupported DLNNE batch tensor datatype");
  }
}

struct Tensor {
  bool input;
  nne::Dims shape;
  size_t stride, offset;
  std::unique_ptr<void, decltype(&cudaFree)> device{nullptr, cudaFree};
};

void set_input_batch(nne::Engine& engine, nne::ExecutionContext& context, int batch) {
  for (int i = 0; i < engine.GetNbBindings(); ++i) {
    if (!engine.BindingIsInput(i)) continue;
    auto shape = engine.GetBindingDimensions(i);
    require(shape.nbDims > 0 && shape.nbDims <= nne::Dims::MAX_DIMS, "invalid input rank");
    shape.d[0] = batch;
    require(context.SetBindingDimensions(i, shape), "set DLNNE input batch dimension");
  }
}
}  // namespace

// Dynamic shape execution loads the Denglin TVM by name. Run it in the
// compiler's SDK environment so CANN's incompatible libtvm.so cannot be selected.
void serve_explicit_batches(nne::Engine& engine, int maximum, int socket) {
  auto context = own(engine.CreateExecutionContext(), "create dynamic DLNNE context");
  set_input_batch(engine, *context, maximum);
  std::ofstream meta("bindings");
  meta.exceptions(std::ios::failbit | std::ios::badbit);
  meta << engine.GetNbBindings() << '\n';
  std::vector<Tensor> tensors;
  std::vector<void*> addresses;
  size_t total = 0;
  for (int i = 0; i < engine.GetNbBindings(); ++i) {
    Tensor t{};
    t.input = engine.BindingIsInput(i);
    t.shape = context->GetBindingDimensions(i);
    require(t.shape.nbDims > 0 && t.shape.nbDims <= nne::Dims::MAX_DIMS && t.shape.d[0] == maximum,
            "explicit tensor must have a leading batch dimension");
    auto type = engine.GetBindingDataType(i);
    const char* name = engine.GetBindingName(i);
    require(name != nullptr, "unnamed dynamic binding");
    meta << std::quoted(name) << ' ' << t.input << ' ' << int(type) << ' ' << t.shape.nbDims - 1;
    t.stride = element_bytes(type);
    for (int k = 1; k < t.shape.nbDims; ++k) {
      require(t.shape.d[k] > 0, "dynamic non-batch extent");
      t.stride = allocation_size(t.stride, t.shape.d[k], 0);
      meta << ' ' << t.shape.d[k];
    }
    meta << '\n';
    t.offset = total;
    total = allocation_size(t.stride, maximum, total);
    tensors.push_back(std::move(t));
  }
  meta.close();
  SharedBuffer host;
  send_batch_message(socket, 1);
  int use_ipc;
  require(receive_batch_message(socket, use_ipc), "receive DLNNE binding mode");
  if (use_ipc) {
    for (auto& t : tensors) {
      cudaIpcMemHandle_t handle;
      require(receive_batch_message(socket, handle), "receive dynamic binding handle");
      if (use_ipc) {
        void* ptr = nullptr;
        use_ipc = device_ipc_available(
            cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess), "import dynamic binding");
        if (use_ipc) {
          t.device.get_deleter() = cudaIpcCloseMemHandle;
          t.device.reset(ptr);
        }
      }
    }
  }
  if (!use_ipc) {
    for (auto& t : tensors) t.device.reset();
  }
  send_batch_message(socket, use_ipc);
  if (!use_ipc) {
    int ready;
    require(receive_batch_message(socket, ready) && ready == 1, "receive DLNNE host buffer");
    host.map("tensors", total, false);
    for (auto& t : tensors) {
      void* ptr = nullptr;
      device_call(cudaMalloc(&ptr, t.stride * maximum), "allocate explicit batch tensor");
      t.device.get_deleter() = cudaFree;
      t.device.reset(ptr);
    }
    send_batch_message(socket, 1);
  }
  for (const auto& t : tensors) addresses.push_back(t.device.get());
  int batch;
  while (receive_batch_message(socket, batch)) {
    require(batch > 0 && batch <= maximum, "invalid execution batch size");
    set_input_batch(engine, *context, batch);
    for (size_t i = 0; i < tensors.size(); ++i) {
      const auto& t = tensors[i];
      if (t.input) {
        if (host.data)
          device_call(cudaMemcpy(t.device.get(), host.data + t.offset, t.stride * batch,
                                 cudaMemcpyHostToDevice), "copy dynamic input");
      } else {
        auto shape = context->GetBindingDimensions(i);
        require(shape.nbDims == t.shape.nbDims && shape.d[0] == batch &&
                std::equal(shape.d + 1, shape.d + shape.nbDims, t.shape.d + 1),
                "DLNNE output dimensions do not match the requested batch");
      }
    }
    require(context->ExecuteV2(addresses.data()), "DLNNE ExecuteV2 failed");
    if (host.data) {
      for (const auto& t : tensors) {
        if (!t.input) device_call(cudaMemcpy(host.data + t.offset, t.device.get(), t.stride * batch,
                                             cudaMemcpyDeviceToHost), "copy dynamic output");
      }
    } else {
      device_call(cudaDeviceSynchronize(), "finish dynamic outputs before replying");
    }
    send_batch_message(socket, batch);
  }
}
