#include "ascend_model.pb.h"

#include <algorithm>
#include <strings.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace pb = google::protobuf;
using Tensor = triton_ascend::onnx::TensorProto;

class ExternalWeights {
 public:
  explicit ExternalWeights(const fs::path& directory) : directory_(directory) {}

  void resolve(pb::Message& message) {
    if (message.GetDescriptor() == Tensor::descriptor()) {
      resolve_tensor(static_cast<Tensor&>(message));
      return;
    }
    const auto* reflection = message.GetReflection();
    std::vector<const pb::FieldDescriptor*> fields;
    reflection->ListFields(message, &fields);
    for (const auto* field : fields) {
      if (field->cpp_type() != pb::FieldDescriptor::CPPTYPE_MESSAGE) continue;
      if (field->is_repeated()) {
        const int count = reflection->FieldSize(message, field);
        for (int i = 0; i < count; ++i)
          resolve(*reflection->MutableRepeatedMessage(&message, field, i));
      } else {
        resolve(*reflection->MutableMessage(&message, field));
      }
    }
  }

  bool found() const { return !files_.empty(); }

 private:
  void resolve_tensor(Tensor& tensor) {
    if (tensor.data_location() != Tensor::EXTERNAL) return;
    triton_ascend::onnx::StringStringEntryProto* location = nullptr;
    for (auto& entry : *tensor.mutable_external_data()) {
      if (entry.key() != "location") continue;
      if (location) throw std::invalid_argument("Duplicate external location in " + tensor.name());
      location = &entry;
    }
    if (!location || location->value().empty())
      throw std::invalid_argument("Missing external location in " + tensor.name());
    auto it = files_.find(location->value());
    if (it == files_.end()) {
      const fs::path relative(location->value());
      if (relative.is_absolute() || location->value().find('\0') != std::string::npos ||
          std::find(relative.begin(), relative.end(), fs::path("..")) != relative.end())
        throw std::invalid_argument("Expected model-relative external weight path: " + relative.string());
      const fs::path path = fs::canonical(directory_ / relative);
      if (!fs::is_regular_file(path))
        throw std::invalid_argument("Expected regular external weight file: " + path.string());
      it = files_.emplace(location->value(), path.string()).first;
    }
    location->set_value(it->second);
  }

  fs::path directory_;
  std::map<std::string, std::string> files_;
};
}  // namespace

// CANN compiles a serialized subgraph on first Run, without the ONNX filename.
// Give only its session-local graph absolute weight paths. Preserve offsets,
// lengths and external storage even when the weights together exceed 2 GiB.
std::string cann_model_with_external_paths(const std::filesystem::path& path) {
  // ORT selects its native format by filename when loading from disk.
  if (strcasecmp(path.extension().c_str(), ".ort") == 0) return {};
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("Cannot open model: " + path.string());
  triton_ascend::onnx::ModelProto model;
  if (!model.ParseFromIstream(&input))
    throw std::runtime_error("Cannot parse ONNX model: " + path.string());
  ExternalWeights weights(path.parent_path());
  weights.resolve(model);
  if (!weights.found()) return {};
  std::string graph;
  if (!model.SerializeToString(&graph))
    throw std::runtime_error("Cannot serialize CANN graph for " + path.string());
  return graph;
}
