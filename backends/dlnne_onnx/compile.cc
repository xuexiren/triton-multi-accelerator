#include "batch_worker.hpp"
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <fcntl.h>

void serve_explicit_batches(nne::Engine&, int maximum, int socket);

namespace {
// The vendor converter resolves external tensor locations relative to the ONNX
// file it opens. Keep those relative paths and a shell-safe parser argument.
std::string stage_model(const std::filesystem::path& model) {
  namespace fs = std::filesystem;
  const fs::path inputs = "inputs";
  fs::create_directory(inputs);
  for (const auto& entry : fs::directory_iterator(model.parent_path())) {
    if (entry.path() != model) {
      fs::create_symlink(entry.path(), inputs / entry.path().filename());
    }
  }
  auto alias = inputs / "model.onnx";
  for (unsigned i = 1; fs::is_symlink(alias); ++i) {
    alias = inputs / ("model-" + std::to_string(i) + ".onnx");
  }
  fs::create_symlink(model, alias);
  return alias.string();
}

void add_batch_profile(nne::Builder& builder, nne::Network& network, int maximum,
                       int argc, char** argv) {
  auto* profile = builder.CreateOptimizationProfile();
  require(profile != nullptr, "create DLNNE batch profile");
  require(argc > 7 && (argc - 7) % 2 == 0, "invalid input profile arguments");
  for (int i = 7; i < argc; i += 2) {
    nne::Dims shape{};
    shape.nbDims = 1;
    std::istringstream dimensions(argv[i + 1]);
    std::string token;
    while (std::getline(dimensions, token, ',')) {
      require(shape.nbDims < nne::Dims::MAX_DIMS, "batch profile rank exceeds SDK limit");
      shape.d[shape.nbDims++] = std::stoi(token);
    }
    const int sizes[] = {1, std::max(1, maximum / 2), maximum};
    for (int k = 0; k < 3; ++k) {
      shape.d[0] = sizes[k];
      require(profile->SetDimensions(argv[i], static_cast<nne::OptProfileSelector>(k),
                                     nne::kInput, shape), "set batch profile for " + std::string(argv[i]));
    }
  }
  require(network.AddOptimizationProfile(profile) >= 0, "attach DLNNE batch profile");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc >= 4, "Expected working directory, model path and device ID");
    if (argc > 5) require(fcntl(std::stoi(argv[5]), F_SETFD, FD_CLOEXEC) == 0, "protect worker socket");
    const auto model = std::filesystem::absolute(argv[2]);
    std::filesystem::current_path(argv[1]);
    const auto parser_input = stage_model(model);
    device_call(cudaSetDevice(std::stoi(argv[3])), "select Denglin compiler device");
    auto builder = own(nne::CreateInferBuilder(), "create DLNNE builder");
    const int max_batch = argc >= 5 ? std::stoi(argv[4]) : 0;
    const bool explicit_batch = argc >= 7 && std::string(argv[6]) == "explicit";
    auto network = own(explicit_batch ? builder->CreateNetworkV2(nne::kEXPLICIT_BATCH)
                                      : builder->CreateNetwork(), "create DLNNE network");
    auto parser = own(nne::CreateParser(), "create ONNX parser");
    builder->SetBuilderConfig(nne::BuilderConfig{});
    if (explicit_batch) add_batch_profile(*builder, *network, max_batch, argc, argv);
    else if (max_batch > 0) builder->SetMaxBatchSize(max_batch);
    require(parser->Parse(parser_input.c_str(), *network), "DLNNE could not parse " + model.string());
    auto engine = own(builder->BuildEngine(*network), "build DLNNE engine");
    if (explicit_batch) {
      serve_explicit_batches(*engine, max_batch, std::stoi(argv[5]));
      return 0;
    }
    auto blob = own(engine->Serialize(), "serialize DLNNE engine");
    std::ofstream stream("engine.bin", std::ios::binary);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.write(static_cast<const char*>(blob->Data()), blob->Size());
    stream.close();
    if (argc > 5) send_batch_message(std::stoi(argv[5]), 0);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "dlnne_onnx compiler: %s\n", e.what());
    return 1;
  }
}
