#include <driver/ascend_hal.h>
#include <acl/acl_rt.h>
#include <atomic>
#include <onnxruntime_cxx_api.h>
#include <triton/core/tritonbackend.h>
#define PICOJSON_USE_INT64
#include <picojson.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

std::string cann_model_with_external_paths(const std::filesystem::path& path);

namespace {
using Error = TRITONSERVER_Error;
using Json = picojson::value;
using Object = picojson::object;
using Array = picojson::array;
using Shape = std::vector<int64_t>;

void check(Error* error) {
  if (!error) return;
  std::string message = TRITONSERVER_ErrorMessage(error);
  TRITONSERVER_ErrorDelete(error);
  throw std::runtime_error(message);
}

void log_error(Error* error) {
  if (error) {
    std::fprintf(stderr, "ascend_onnx: %s\n", TRITONSERVER_ErrorMessage(error));
    TRITONSERVER_ErrorDelete(error);
  }
}

Error* failure(const std::exception& e) {
  return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL, e.what());
}

void require(bool condition, const std::string& message) {
  if (!condition) throw std::invalid_argument(message);
}

uint64_t timestamp() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool host_memory(TRITONSERVER_MemoryType type) {
  return type == TRITONSERVER_MEMORY_CPU || type == TRITONSERVER_MEMORY_CPU_PINNED;
}

struct MessageDeleter {
  void operator()(TRITONSERVER_Message* m) const { log_error(TRITONSERVER_MessageDelete(m)); }
};

Json model_config(TRITONBACKEND_Model* model) {
  TRITONSERVER_Message* raw;
  check(TRITONBACKEND_ModelConfig(model, 1, &raw));
  std::unique_ptr<TRITONSERVER_Message, MessageDeleter> msg(raw);
  const char* data;
  size_t size;
  check(TRITONSERVER_MessageSerializeToJson(raw, &data, &size));
  Json result;
  const auto error = picojson::parse(result, std::string(data, size));
  require(error.empty() && result.is<Object>(), "Invalid Triton model configuration: " + error);
  return result;
}

const Array& entries(const Json& cfg, const std::string& key) {
  static const Array empty;
  const auto& value = cfg.get(key);
  return value.is<Array>() ? value.get<Array>() : empty;
}

int64_t integer(const Json& v) {
  if (v.is<int64_t>()) return v.get<int64_t>();
  require(v.is<std::string>(), "Expected an integer in model configuration");
  const auto& s = v.get<std::string>();
  int64_t number = 0;
  const auto r = std::from_chars(s.data(), s.data() + s.size(), number);
  require(r.ec == std::errc() && r.ptr == s.data() + s.size(), "Invalid integer: " + s);
  return number;
}

std::string model_file(TRITONBACKEND_Model* model, const Json& config) {
  TRITONBACKEND_ArtifactType artifact;
  const char* path;
  uint64_t version;
  check(TRITONBACKEND_ModelRepository(model, &artifact, &path));
  check(TRITONBACKEND_ModelVersion(model, &version));
  const auto& configured = config.get("default_model_filename");
  const auto name = configured.is<std::string>() && !configured.get<std::string>().empty()
      ? configured.get<std::string>() : "model.onnx";
  auto file = std::filesystem::path(path) / std::to_string(version) / name;
  if (std::filesystem::is_directory(file)) file /= "model.onnx";
  return file.string();
}

int parameter(const Json& config, const std::string& key, int fallback) {
  const auto& params = config.get("parameters");
  if (!params.is<Object>() || !params.contains(key)) return fallback;
  const auto& p = params.get(key);
  require(p.is<Object>() && p.contains("string_value"), "Expected string_value for " + key);
  const int64_t v = integer(p.get("string_value"));
  require(v >= std::numeric_limits<int>::min() && v <= std::numeric_limits<int>::max(),
          "Parameter out of range: " + key);
  return static_cast<int>(v);
}

Ort::SessionOptions session_options(int device, const Json& config) {
  const auto& api = Ort::GetApi();
  OrtCANNProviderOptions* raw = nullptr;
  Ort::ThrowOnError(api.CreateCANNProviderOptions(&raw));
  std::unique_ptr<OrtCANNProviderOptions, decltype(api.ReleaseCANNProviderOptions)>
      provider(raw, api.ReleaseCANNProviderOptions);
  const int graph = parameter(config, "enable_cann_graph", 1);
  const int dump = parameter(config, "dump_om_model", 0);
  const int strict = parameter(config, "disable_cpu_ep_fallback", 1);
  require((graph == 0 || graph == 1) && (dump == 0 || dump == 1) && (strict == 0 || strict == 1),
          "CANN and CPU fallback flags must be 0 or 1");
  const auto id = std::to_string(device);
  const char* keys[] = {"device_id", "enable_cann_graph", "dump_om_model"};
  const char* values[] = {id.c_str(), graph ? "1" : "0", dump ? "1" : "0"};
  Ort::ThrowOnError(api.UpdateCANNProviderOptions(raw, keys, values, 3));
  Ort::SessionOptions options;
  const auto& optimization = config.get("optimization");
  GraphOptimizationLevel level = ORT_DISABLE_ALL;
  if (optimization.is<Object>() && optimization.get("graph").is<Object>()) {
    const auto& g = optimization.get("graph");
    const auto n = g.contains("level") ? integer(g.get("level")) : 0;
    require(n >= -1 && n <= 2, "Unsupported optimization.graph.level");
    const GraphOptimizationLevel levels[] = {ORT_ENABLE_BASIC, ORT_ENABLE_ALL, ORT_ENABLE_EXTENDED, ORT_DISABLE_ALL};
    level = levels[n + 1];
  }
  options.SetGraphOptimizationLevel(level);
  const int intra = parameter(config, "intra_op_thread_count", 1);
  require(intra >= 0, "intra_op_thread_count must be non-negative");
  options.SetIntraOpNumThreads(intra);
  options.AddConfigEntry("session.disable_cpu_ep_fallback", strict ? "1" : "0");
  options.AppendExecutionProvider_CANN(*provider);
  return options;
}

TRITONSERVER_DataType triton_type(ONNXTensorElementDataType type) {
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return TRITONSERVER_TYPE_BOOL;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return TRITONSERVER_TYPE_INT8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: return TRITONSERVER_TYPE_INT16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return TRITONSERVER_TYPE_INT32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return TRITONSERVER_TYPE_INT64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return TRITONSERVER_TYPE_UINT8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: return TRITONSERVER_TYPE_UINT16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: return TRITONSERVER_TYPE_UINT32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: return TRITONSERVER_TYPE_UINT64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return TRITONSERVER_TYPE_FP16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return TRITONSERVER_TYPE_FP32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return TRITONSERVER_TYPE_FP64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: return TRITONSERVER_TYPE_BF16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING: return TRITONSERVER_TYPE_BYTES;
    default: throw std::invalid_argument("Unsupported ONNX tensor element type " + std::to_string(type));
  }
}

struct TensorSpec {
  std::string name;
  ONNXTensorElementDataType ort_type;
  TRITONSERVER_DataType type;
  Shape shape;

  std::string config_type() const {
    if (type == TRITONSERVER_TYPE_BYTES) return "TYPE_STRING";
    return std::string("TYPE_") + TRITONSERVER_DataTypeString(type);
  }
};

std::vector<TensorSpec> read_specs(Ort::Session& session, bool input) {
  Ort::AllocatorWithDefaultOptions allocator;
  std::vector<TensorSpec> specs;
  const size_t count = input ? session.GetInputCount() : session.GetOutputCount();
  for (size_t i = 0; i < count; ++i) {
    auto name = input ? session.GetInputNameAllocated(i, allocator) : session.GetOutputNameAllocated(i, allocator);
    auto type = input ? session.GetInputTypeInfo(i) : session.GetOutputTypeInfo(i);
    require(type.GetONNXType() == ONNX_TYPE_TENSOR, std::string(name.get()) + " must be a dense tensor");
    auto info = type.GetTensorTypeAndShapeInfo();
    const auto element = info.GetElementType();
    specs.push_back({name.get(), element, triton_type(element), info.GetShape()});
  }
  return specs;
}

size_t find_tensor(const std::vector<TensorSpec>& specs, const std::string& name) {
  const auto it = std::find_if(specs.begin(), specs.end(), [&](const TensorSpec& t) { return t.name == name; });
  require(it != specs.end(), "Unknown model tensor: " + name);
  return static_cast<size_t>(it - specs.begin());
}

int max_batch_size(const Json& config) {
  return config.contains("max_batch_size") ? static_cast<int>(integer(config.get("max_batch_size"))) : 0;
}

Array config_tensors(const std::vector<TensorSpec>& specs, bool batching) {
  Array list;
  for (const auto& spec : specs) {
    require(!batching || (!spec.shape.empty() && spec.shape.front() == -1),
            "Batching requires a dynamic first axis: " + spec.name);
    Array dims;
    for (size_t i = batching ? 1 : 0; i < spec.shape.size(); ++i) dims.emplace_back(spec.shape[i]);
    Object item{{"name", Json(spec.name)}, {"data_type", Json(spec.config_type())}};
    if (dims.empty()) {
      item["reshape"] = Json(Object{{"shape", Json(Array{})}});
      dims.emplace_back(int64_t{1});
    }
    item["dims"] = Json(dims);
    list.emplace_back(item);
  }
  return list;
}

void validate_config(const Json& config, const std::vector<TensorSpec>& specs, bool input) {
  const bool batched = max_batch_size(config) > 0;
  const auto& list = entries(config, input ? "input" : "output");
  std::set<std::string> seen;
  for (const auto& item : list) {
    const auto& spec = specs.at(find_tensor(specs, item.get("name").to_str()));
    require(seen.insert(spec.name).second && item.get("data_type").to_str() == spec.config_type(),
            "Duplicate tensor or datatype mismatch: " + spec.name);
    Shape configured;
    if (batched) {
      require(!spec.shape.empty() && spec.shape.front() == -1, "Expected dynamic batch dimension: " + spec.name);
      configured.push_back(-1);
    }
    const auto& dims = item.get("reshape").is<Object>() ? entries(item.get("reshape"), "shape") : entries(item,"dims");
    for (const auto& d : dims) configured.push_back(integer(d));
    require(configured.size() == spec.shape.size(), "Configured rank mismatch: " + spec.name);
    for (size_t i = 0; i < configured.size(); ++i)
      require(spec.shape[i] < 0 || configured[i] == spec.shape[i], "Configured shape mismatch: " + spec.name);
    if (input) {
      require(!item.get("optional").is<bool>() || !item.get("optional").get<bool>(),
              "Optional model inputs are unsupported: " + spec.name);
    }
  }
  if (input) require(seen.size() == specs.size(), "Configuration must name all required ONNX inputs");
}

size_t elements(const Shape& shape) {
  size_t n = 1;
  for (int64_t d : shape) {
    require(d >= 0 && (!d || n <= std::numeric_limits<size_t>::max() / static_cast<size_t>(d)),
            "Invalid runtime shape or element count overflow");
    n *= d;
  }
  return n;
}

struct Input {
  struct Buffer {
    const void* data;
    size_t size;
  };
  Shape shape;
  std::vector<Buffer> buffers;
  std::vector<std::string> strings;
};

Input read_input(TRITONBACKEND_Request* request, const TensorSpec& spec) {
  TRITONBACKEND_Input* tensor;
  check(TRITONBACKEND_RequestInput(request, spec.name.c_str(), &tensor));
  const int64_t* dims;
  TRITONSERVER_DataType type;
  uint32_t rank, buffers;
  uint64_t size;
  check(TRITONBACKEND_InputProperties(tensor, nullptr, &type, &dims, &rank, &size, &buffers));
  require(type == spec.type && rank == spec.shape.size(), "Invalid input type or rank: " + spec.name);
  Input input;
  if (rank) input.shape.assign(dims, dims + rank);
  for (size_t i = 0; i < rank; ++i)
    require(spec.shape[i] < 0 || dims[i] == spec.shape[i], "Invalid input dimension: " + spec.name);
  const size_t count = elements(input.shape);
  const size_t width = TRITONSERVER_DataTypeByteSize(type);
  if (width) require(size % width == 0 && size / width == count, "Input byte count mismatch: " + spec.name);
  std::vector<uint8_t> encoded;
  if (type == TRITONSERVER_TYPE_BYTES) encoded.resize(size);
  size_t offset = 0;
  for (uint32_t i = 0; i < buffers; ++i) {
    const void* data;
    uint64_t length;
    TRITONSERVER_MemoryType memory = TRITONSERVER_MEMORY_CPU;
    int64_t device = 0;
    check(TRITONBACKEND_InputBuffer(tensor, i, &data, &length, &memory, &device));
    require(host_memory(memory) && length <= size - offset && (!length || data),
            "Invalid or non-host input buffer: " + spec.name);
    if (length) {
      if (type == TRITONSERVER_TYPE_BYTES) std::memcpy(encoded.data() + offset, data, length);
      else input.buffers.push_back({data, static_cast<size_t>(length)});
    }
    offset += length;
  }
  require(offset == size, "Incomplete input: " + spec.name);
  if (type == TRITONSERVER_TYPE_BYTES) {
    offset = 0;
    for (size_t i = 0; i < count; ++i) {
      uint32_t len;
      require(size - offset >= sizeof(len), "Missing BYTES length: " + spec.name);
      std::memcpy(&len, encoded.data() + offset, sizeof(len));
      offset += sizeof(len);
      require(len <= size - offset, "Short BYTES element: " + spec.name);
      input.strings.emplace_back(reinterpret_cast<const char*>(encoded.data() + offset), len);
      offset += len;
    }
    require(offset == size, "Extra BYTES data: " + spec.name);
  }
  return input;
}

struct Request {
  TRITONBACKEND_Request* raw;
  TRITONBACKEND_Response* response = nullptr;
  Error* error = nullptr;
  std::vector<Input> inputs;
  std::vector<size_t> outputs;
  size_t batch = 1;
  uint64_t compute_start = 0, compute_end = 0;
  explicit Request(TRITONBACKEND_Request* r) : raw(r) {}
};

void write_output(Request& request, const TensorSpec& spec, const Ort::Value& value,
                  bool batched, size_t start, size_t batch) {
  auto info = value.GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();
  require(info.GetElementType() == spec.ort_type, "Unexpected ORT output type: " + spec.name);
  size_t offset = 0;
  if (batched) {
    require(!shape.empty() && shape[0] == static_cast<int64_t>(batch), "Output batch size mismatch: " + spec.name);
    offset = start * (info.GetElementCount() / batch);
    shape[0] = request.batch;
  }
  const size_t count = elements(shape);
  TRITONBACKEND_Output* output;
  check(TRITONBACKEND_ResponseOutput(request.response, &output, spec.name.c_str(), spec.type,
                                     shape.data(), shape.size()));
  const void* src = nullptr;
  size_t size = 0;
  std::vector<uint32_t> lengths;
  if (spec.type == TRITONSERVER_TYPE_BYTES) {
    lengths.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const auto length = value.GetStringTensorElementLength(offset + i);
      require(length <= UINT32_MAX, "BYTES output element too large");
      require(size <= std::numeric_limits<size_t>::max() - sizeof(uint32_t) - length,
              "BYTES output too large");
      lengths.push_back(static_cast<uint32_t>(length));
      size += sizeof(uint32_t) + length;
    }
  } else {
    // ORT Run uses the CPU output allocator unless a device output is explicitly bound.
    require(value.GetTensorMemoryInfo().GetDeviceType() == OrtMemoryInfoDeviceType_CPU, "Expected host output");
    const auto width = TRITONSERVER_DataTypeByteSize(spec.type);
    size = count * width;
    if (size) src = static_cast<const uint8_t*>(value.GetTensorRawData()) + offset * width;
  }
  TRITONSERVER_MemoryType memory = TRITONSERVER_MEMORY_CPU;
  int64_t device = 0;
  void* dst;
  check(TRITONBACKEND_OutputBuffer(output, &dst, size, &memory, &device));
  require(host_memory(memory), "Expected host response buffer: " + spec.name);
  if (spec.type == TRITONSERVER_TYPE_BYTES) {
    auto* cursor = static_cast<uint8_t*>(dst);
    for (size_t i = 0; i < lengths.size(); ++i) {
      const auto length = lengths[i];
      std::memcpy(cursor, &length, sizeof(length));
      cursor += sizeof(length);
      if (length) value.GetStringTensorElement(length, offset + i, cursor);
      cursor += length;
    }
  } else if (size) {
    std::memmove(dst, src, size);
  }
}

Ort::Env& runtime_env(TRITONBACKEND_Model* model) {
  TRITONBACKEND_Backend* backend;
  check(TRITONBACKEND_ModelBackend(model, &backend));
  void* state;
  check(TRITONBACKEND_BackendState(backend, &state));
  return *static_cast<Ort::Env*>(state);
}

Ort::Session create_session(TRITONBACKEND_Model* model, const Json& cfg, int device) {
  const auto file = model_file(model, cfg);
  auto options = session_options(device, cfg);
  if (parameter(cfg, "enable_cann_graph", 1)) {
    const auto graph = cann_model_with_external_paths(file);
    if (!graph.empty()) {
      options.AddConfigEntry("session.load_model_format", "ONNX");
      return Ort::Session(runtime_env(model), graph.data(), graph.size(), options);
    }
  }
  return Ort::Session(runtime_env(model), file.c_str(), options);
}

struct Instance {
  Ort::Session session;
  Ort::MemoryInfo host = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<TensorSpec> inputs, outputs;
  int max_batch;
  int device_id;
  std::atomic<bool> device_failed{false};

  Error* readiness() {
    if (!device_failed.load()) {
      aclrtDeviceStatus status;
      const auto err = aclrtQueryDeviceStatus(device_id, &status);
      if (err != ACL_SUCCESS)
        return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_UNAVAILABLE,
            ("cannot query Ascend device " + std::to_string(device_id) + ": " + std::to_string(err)).c_str());
      if (status == ACL_RT_DEVICE_STATUS_NORMAL) return nullptr;
      device_failed.store(true);
    }
    return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_UNAVAILABLE, "Ascend device is unhealthy; reload the instance after recovery");
  }


  Instance(TRITONBACKEND_Model* model, const Json& cfg, int device)
      : session(create_session(model, cfg, device)),
        inputs(read_specs(session, true)), outputs(read_specs(session, false)), max_batch(max_batch_size(cfg)), device_id(device) {
    validate_config(cfg, inputs, true);
    validate_config(cfg, outputs, false);
  }

  void prepare(Request& r) const {
    require(!device_failed.load(), "Ascend instance is unhealthy");
    for (const auto& spec : inputs) {
      r.inputs.emplace_back(read_input(r.raw, spec));
      if (max_batch) {
        const auto n = r.inputs.back().shape.at(0);
        require(n > 0 && n <= max_batch, "Request batch exceeds model limits");
        if (r.inputs.size() == 1) r.batch = n;
        require(r.batch == static_cast<size_t>(n), "Inconsistent batch dimensions");
      }
    }
    uint32_t count;
    check(TRITONBACKEND_RequestOutputCount(r.raw, &count));
    for (uint32_t i = 0; i < count; ++i) {
      const char* name;
      check(TRITONBACKEND_RequestOutputName(r.raw, i, &name));
      r.outputs.push_back(find_tensor(outputs, name));
    }
  }

  bool compatible(const Request& a, const Request& b) const {
    if (!max_batch) return false;
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto& x = a.inputs[i].shape;
      const auto& y = b.inputs[i].shape;
      if (!std::equal(x.begin()+1, x.end(), y.begin()+1, y.end())) return false;
    }
    return true;
  }

  void run(const std::vector<Request*>& group, size_t batch) {
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<Ort::Value> values;
    std::vector<const char*> input_names, output_names;
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto& spec = inputs[i];
      auto shape = group.front()->inputs[i].shape;
      if (max_batch) shape[0] = batch;
      input_names.push_back(spec.name.c_str());
      // Triton owns the input buffers until RequestRelease, after Run and output delivery.
      const auto& first = group.front()->inputs[i];
      if (group.size() == 1 && first.buffers.size() == 1) {
        const auto& buffer = first.buffers.front();
        values.emplace_back(Ort::Value::CreateTensor(host, const_cast<void*>(buffer.data), buffer.size,
                                                     shape.data(), shape.size(), spec.ort_type));
        continue;
      }
      auto v = Ort::Value::CreateTensor(allocator, shape.data(), shape.size(), spec.ort_type);
      size_t offset = 0;
      for (const auto* r : group) {
        const auto& in = r->inputs[i];
        if (spec.type == TRITONSERVER_TYPE_BYTES) {
          for (const auto& s : in.strings) {
            auto* dst = v.GetResizedStringTensorElementBuffer(offset++, s.size());
            if (!s.empty()) std::memcpy(dst, s.data(), s.size());
          }
        } else {
          for (const auto& buffer : in.buffers) {
            std::memcpy(static_cast<uint8_t*>(v.GetTensorMutableRawData()) + offset, buffer.data, buffer.size);
            offset += buffer.size;
          }
        }
      }
      values.emplace_back(std::move(v));
    }
    std::vector<size_t> result_index(outputs.size(), outputs.size());
    for (const auto* r : group) {
      for (auto index : r->outputs) {
        if (result_index[index] != outputs.size()) continue;
        result_index[index] = output_names.size();
        output_names.push_back(outputs[index].name.c_str());
      }
    }
    // Execute even when a client asks for no response tensors.
    if (output_names.empty()) {
      for (const auto& output : outputs) output_names.push_back(output.name.c_str());
    }
    std::vector<Ort::Value> results;
    try {
      results = session.Run(Ort::RunOptions{nullptr}, input_names.data(), values.data(), values.size(),
                               output_names.data(), output_names.size());
    } catch (const Ort::Exception&) {
      log_error(readiness());
      throw;
    }
    size_t start = 0;
    for (auto* r : group) {
      try {
        for (auto index : r->outputs) {
          const auto pos = result_index[index];
          write_output(*r, outputs[index], results[pos], max_batch > 0, start, batch);
        }
      } catch (const std::exception& e) { r->error = failure(e); }
      start += r->batch;
    }
  }
};
}  // namespace

extern "C" {
Error* TRITONBACKEND_Initialize(TRITONBACKEND_Backend* backend) {
  uint32_t major, minor;
  if (auto* e = TRITONBACKEND_ApiVersion(&major, &minor)) return e;
  if (major != TRITONBACKEND_API_VERSION_MAJOR || minor < TRITONBACKEND_API_VERSION_MINOR)
    return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_UNSUPPORTED, "Incompatible Triton Backend API version");
  try {
    auto env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "ascend_onnx");
    check(TRITONBACKEND_BackendSetState(backend, env.get()));
    env.release();
    return nullptr;
  } catch (const std::exception& e) { return failure(e); }
}

Error* TRITONBACKEND_Finalize(TRITONBACKEND_Backend* backend) {
  void* state;
  if (auto* error = TRITONBACKEND_BackendState(backend, &state)) return error;
  delete static_cast<Ort::Env*>(state);
  return nullptr;
}

Error* TRITONBACKEND_GetBackendAttribute(TRITONBACKEND_Backend*, TRITONBACKEND_BackendAttribute* a) {
  try {
    uint32_t count = 0;
    if (drvGetDevNum(&count) != DRV_ERROR_NONE || !count) throw std::runtime_error("No visible Ascend NPU");
    std::vector<uint64_t> devices(count);
    std::iota(devices.begin(), devices.end(), uint64_t{0});
    return TRITONBACKEND_BackendAttributeAddPreferredInstanceGroup(
        a, TRITONSERVER_INSTANCEGROUPKIND_NPU, 1, devices.data(), count);
  } catch (const std::exception& e) { return failure(e); }
}

Error* TRITONBACKEND_ModelInitialize(TRITONBACKEND_Model* model) {
  try {
    bool complete;
    check(TRITONBACKEND_ModelAutoCompleteConfig(model, &complete));
    if (!complete) return nullptr;
    auto cfg = model_config(model);
    const bool need_inputs = entries(cfg, "input").empty(), need_outputs = entries(cfg, "output").empty();
    if (!need_inputs && !need_outputs) return nullptr;
    int device = 0;
    const auto& groups = entries(cfg, "instance_group");
    if (!groups.empty() && !entries(groups.front(), "npus").empty())
      device = static_cast<int>(integer(entries(groups.front(), "npus").front()));
    auto session = create_session(model, cfg, device);
    auto& obj = cfg.get<Object>();
    if (need_inputs) obj["input"] = Json(config_tensors(read_specs(session, true), max_batch_size(cfg) > 0));
    if (need_outputs) obj["output"] = Json(config_tensors(read_specs(session, false), max_batch_size(cfg) > 0));
    const auto text = cfg.serialize();
    TRITONSERVER_Message* raw;
    check(TRITONSERVER_MessageNewFromSerializedJson(&raw, text.data(), text.size()));
    std::unique_ptr<TRITONSERVER_Message, MessageDeleter> msg(raw);
    check(TRITONBACKEND_ModelSetConfig(model, 1, raw));
    return nullptr;
  } catch (const std::exception& e) { return failure(e); }
}

Error* TRITONBACKEND_ModelInstanceInitialize(TRITONBACKEND_ModelInstance* instance) {
  try {
    TRITONBACKEND_Model* model;
    int32_t device;
    TRITONSERVER_InstanceGroupKind kind;
    check(TRITONBACKEND_ModelInstanceKind(instance, &kind));
    require(kind == TRITONSERVER_INSTANCEGROUPKIND_NPU, "Configure this instance with KIND_NPU");
    check(TRITONBACKEND_ModelInstanceDeviceId(instance, &device));
    check(TRITONBACKEND_ModelInstanceModel(instance, &model));
    const auto cfg = model_config(model);
    auto state = std::make_unique<Instance>(model, cfg, device);
    check(TRITONBACKEND_ModelInstanceSetState(instance, state.get()));
    state.release();
    std::fprintf(stderr, "ascend_onnx: %s loaded on CANN device %d, CPU EP fallback %s\n",
                 model_file(model, cfg).c_str(), device,
                 parameter(cfg, "disable_cpu_ep_fallback", 1) ? "disabled" : "enabled");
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
  if (auto* e = TRITONBACKEND_ModelInstanceState(instance, &state)) return e;
  delete static_cast<Instance*>(state);
  return nullptr;
}

Error* TRITONBACKEND_ModelInstanceExecute(TRITONBACKEND_ModelInstance* instance,
                                          TRITONBACKEND_Request** requests, uint32_t count) {
  void* state;
  if (auto* e = TRITONBACKEND_ModelInstanceState(instance, &state)) return e;
  auto& backend = *static_cast<Instance*>(state);
  const auto begin = timestamp();
  std::vector<Request> work;
  std::vector<Request*> valid;
  std::vector<Request*> group;
  // Returning an error here leaves ownership of all requests with Triton.
  try {
    work.reserve(count);
    valid.reserve(count);
    group.reserve(count);
  } catch (const std::exception& e) { return failure(e); }
  for (uint32_t i = 0; i < count; ++i) {
    auto& r = work.emplace_back(requests[i]);
    r.error = TRITONBACKEND_ResponseNew(&r.response, r.raw);
    if (r.error) continue;
    try {
      backend.prepare(r);
      valid.push_back(&r);
    } catch (const std::exception& e) { r.error = failure(e); }
  }
  for (size_t i = 0; i < valid.size();) {
    const auto start = timestamp();
    group.clear();
    group.push_back(valid[i++]);
    size_t batch = group.front()->batch;
    while (i < valid.size() && backend.compatible(*group.front(), *valid[i]) &&
           batch + valid[i]->batch <= static_cast<size_t>(backend.max_batch)) {
      batch += valid[i]->batch;
      group.push_back(valid[i++]);
    }
    try { backend.run(group, batch); }
    catch (const std::exception& e) {
      for (auto* r : group) if (!r->error) r->error = failure(e);
    }
    const auto end = timestamp();
    for (auto* r : group) {
      r->compute_start = start;
      r->compute_end = end;
    }
    log_error(TRITONBACKEND_ModelInstanceReportBatchStatistics(instance, batch, begin, start, end, end));
  }
  for (auto& r : work) {
    const auto end = timestamp();
    if (r.response) log_error(TRITONBACKEND_ResponseSend(r.response, TRITONSERVER_RESPONSE_COMPLETE_FINAL, r.error));
    log_error(TRITONBACKEND_ModelInstanceReportStatistics(instance, r.raw, !r.error, begin,
              r.compute_start ? r.compute_start : begin, r.compute_end ? r.compute_end : end, end));
    if (r.error) log_error(r.error);
    log_error(TRITONBACKEND_RequestRelease(r.raw, TRITONSERVER_REQUEST_RELEASE_ALL));
  }
  return nullptr;
}
}
