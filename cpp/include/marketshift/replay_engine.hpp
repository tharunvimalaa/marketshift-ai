#pragma once
// Deterministic replay of one venue/instrument/session from recorded files.
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "marketshift/csv_reader.hpp"
#include "marketshift/feature_engine.hpp"

namespace marketshift {

struct ReplayOptions {
    bool threaded{true};           // decode on a producer thread; output is identical either way
    std::size_t batch{1 << 16};    // events per batch
    std::size_t queue_batches{8};  // bound on decoded-but-unprocessed batches
    std::uint64_t max_events{0};   // 0 = whole session
    double speed{0};               // 0 = unpaced; otherwise multiples of recorded time
};

/// Merges book and trade files by receipt time. Order inside each file is preserved; on equal receipt times
/// book events come first. The merge key never decreases, so later data cannot overtake earlier data.
class MergedReader {
public:
    MergedReader(const std::string& book_path, const std::string& trades_path);
    bool read(std::vector<MarketEvent>& out, std::size_t max);
    [[nodiscard]] std::uint64_t rejected() const noexcept;

private:
    struct Stream {
        TardisCsvReader reader;
        std::vector<MarketEvent> buf{};
        std::size_t pos{0};
        TimestampUs key{0};
        bool done{false};
        const MarketEvent* peek();
    };
    Stream book_;
    std::optional<Stream> trades_;
};

using BatchFn = std::function<void(std::span<const MarketEvent>)>;

/// Streams all events through `fn` in order, one call per batch. Returns the number of rejected input lines.
std::uint64_t replay(const std::string& book_path, const std::string& trades_path, const ReplayOptions& opt, const BatchFn& fn);

struct SessionResult {
    SampleTable table;
    EngineStats stats;
    std::uint64_t rejected_lines{};
    std::vector<std::string> feature_names;
};

/// Full native path: decode -> book -> features and matured labels.
SessionResult process_session(const std::string& book_path, const std::string& trades_path, const EngineConfig& cfg,
                              const ReplayOptions& opt = {});

}  // namespace marketshift
