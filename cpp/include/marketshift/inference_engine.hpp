#pragma once
// Native ONNX Runtime inference. Feature normalisation lives inside the exported graph, so the engine feeds
// raw feature-engine output and refuses models whose recorded schema does not match.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace marketshift {

struct ModelInfo {
    std::string version;
    std::vector<std::string> features;
    int schema_version{};
    std::int64_t context{};
    std::int64_t targets{};
    std::int64_t quantiles{};
};

class InferenceEngine {
public:
    /// Throws std::runtime_error if the file cannot be loaded or its metadata/shape is inconsistent.
    explicit InferenceEngine(const std::string& model_path, int threads = 1);
    ~InferenceEngine();
    InferenceEngine(InferenceEngine&&) noexcept;
    InferenceEngine& operator=(InferenceEngine&&) noexcept;

    /// Throws unless the model was trained on exactly these features, in this order.
    void require_features(const std::vector<std::string>& names, int schema_version) const;

    /// x: batch * context * features, row-major. out: batch * targets * quantiles, in basis points.
    void run(std::span<const float> x, std::size_t batch, std::span<float> out);
    [[nodiscard]] const ModelInfo& info() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace marketshift
