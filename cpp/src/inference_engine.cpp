#include "marketshift/inference_engine.hpp"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>

namespace marketshift {
namespace {

Ort::Env& env() {
    static Ort::Env e{ORT_LOGGING_LEVEL_WARNING, "marketshift"};
    return e;
}

Ort::SessionOptions options(int threads) {
    Ort::SessionOptions o;
    o.SetIntraOpNumThreads(threads);
    o.SetInterOpNumThreads(1);
    o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (threads == 1) o.AddConfigEntry("session.intra_op.allow_spinning", "0");
    return o;
}

}  // namespace

struct InferenceEngine::Impl {
    Ort::Session session;
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    ModelInfo info;
    std::string in_name, out_name;

    Impl(const std::string& path, int threads) : session(env(), path.c_str(), options(threads)) {}

    [[nodiscard]] std::string meta(const char* key) const {
        Ort::AllocatorWithDefaultOptions alloc;
        const auto v = session.GetModelMetadata().LookupCustomMetadataMapAllocated(key, alloc);
        if (!v) throw std::runtime_error(std::string("model metadata is missing '") + key + "'");
        return v.get();
    }
};

InferenceEngine::InferenceEngine(const std::string& path, int threads) {
    try {
        impl_ = std::make_unique<Impl>(path, threads);
    } catch (const Ort::Exception& e) { throw std::runtime_error(std::string("cannot load model: ") + e.what()); }
    Impl& m = *impl_;
    Ort::AllocatorWithDefaultOptions alloc;
    if (m.session.GetInputCount() != 1 || m.session.GetOutputCount() != 1)
        throw std::runtime_error("expected a model with one input and one output");
    m.in_name = m.session.GetInputNameAllocated(0, alloc).get();
    m.out_name = m.session.GetOutputNameAllocated(0, alloc).get();
    m.info.version = m.meta("model_version");
    m.info.schema_version = std::stoi(m.meta("feature_schema_version"));
    m.info.context = std::stoll(m.meta("context"));
    m.info.targets = std::stoll(m.meta("targets"));
    m.info.quantiles = std::stoll(m.meta("quantiles"));
    std::istringstream names(m.meta("features"));
    for (std::string f; std::getline(names, f, ',');) m.info.features.push_back(f);

    const auto in_type = m.session.GetInputTypeInfo(0);
    const auto shape = in_type.GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 3 || shape[1] != m.info.context || shape[2] != static_cast<std::int64_t>(m.info.features.size()))
        throw std::runtime_error("model input shape does not match its metadata");
}

InferenceEngine::~InferenceEngine() = default;
InferenceEngine::InferenceEngine(InferenceEngine&&) noexcept = default;
InferenceEngine& InferenceEngine::operator=(InferenceEngine&&) noexcept = default;

const ModelInfo& InferenceEngine::info() const noexcept { return impl_->info; }

void InferenceEngine::require_features(const std::vector<std::string>& names, int schema_version) const {
    if (schema_version != impl_->info.schema_version || names != impl_->info.features)
        throw std::runtime_error("feature schema mismatch between engine and model " + impl_->info.version);
}

void InferenceEngine::run(std::span<const float> x, std::size_t batch, std::span<float> out) {
    Impl& m = *impl_;
    const std::array<std::int64_t, 3> in{static_cast<std::int64_t>(batch), m.info.context,
                                         static_cast<std::int64_t>(m.info.features.size())};
    const std::array<std::int64_t, 3> os{static_cast<std::int64_t>(batch), m.info.targets, m.info.quantiles};
    if (batch == 0 || x.size() != static_cast<std::size_t>(in[0] * in[1] * in[2]) ||
        out.size() != static_cast<std::size_t>(os[0] * os[1] * os[2]))
        throw std::invalid_argument("inference buffer size mismatch");
    // ONNX Runtime takes a mutable pointer but does not write to input tensors.
    auto xi = Ort::Value::CreateTensor<float>(m.memory, const_cast<float*>(x.data()), x.size(), in.data(), in.size());
    auto yo = Ort::Value::CreateTensor<float>(m.memory, out.data(), out.size(), os.data(), os.size());
    const char* in_names[] = {m.in_name.c_str()};
    const char* out_names[] = {m.out_name.c_str()};
    m.session.Run(Ort::RunOptions{nullptr}, in_names, &xi, 1, out_names, &yo, 1);
}

}  // namespace marketshift
