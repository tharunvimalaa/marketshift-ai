#pragma once
// Streaming feature and matured-label computation on a fixed receipt-time grid.
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "marketshift/liquidity_cost.hpp"
#include "marketshift/order_book.hpp"
#include "marketshift/rolling.hpp"

namespace marketshift {

inline constexpr int kFeatureSchemaVersion = 1;

struct EngineConfig {
    std::int64_t sample_us{1'000'000};
    std::vector<double> notionals{10'000, 100'000, 500'000};  // quote currency
    std::vector<int> horizons{5, 30, 60};                     // in samples
    std::size_t top_k{25};                                    // levels exported per side (0 = none)
    std::int64_t stale_us{10'000'000};                        // no book event for this long => invalid sample
    int reset_after{10};                                      // consecutive invalid samples that clear windows
};

/// Row-major sample table. Row i is the state observable at receipt time ts[i].
struct SampleTable {
    std::vector<TimestampUs> ts;
    std::vector<std::uint8_t> valid;  // book valid and fresh
    std::vector<float> features;      // n x feature_count
    std::vector<double> mid;          // NaN when invalid
    std::vector<double> cost;         // n x (Q*2): visible cost now, order size fixed at the current mid
    std::vector<double> matured;      // n x (H*Q*2): cost now of the order sized at ts - h (label of ts - h)
    std::vector<double> book_px;      // n x 2 x top_k
    std::vector<float> book_qty;      // n x 2 x top_k
    [[nodiscard]] std::size_t rows() const noexcept { return ts.size(); }
};

struct EngineStats {
    std::uint64_t events{}, book_events{}, trades{}, dropped{}, snapshots{}, crossed_events{}, timestamp_regressions{};
    std::uint64_t samples{}, invalid_samples{}, stale_samples{}, crossed_samples{}, window_resets{};
};

/// Feed events in receipt order with on_event(); a row is appended to table() for every grid time once the
/// first event strictly after it arrives, so each row contains exactly the events with local_ts <= row time.
class FeatureEngine {
public:
    explicit FeatureEngine(EngineConfig cfg);

    void on_event(const MarketEvent& e);
    /// Emits all grid times <= t. Call at end of session, or on a clock tick in live operation.
    void advance_to(TimestampUs t);
    void end_snapshot() noexcept { book_.end_snapshot(); }
    /// Drops book state after a sequence gap or disconnect; windows are kept unless the outage is long.
    void invalidate() {
        book_.invalidate();
        has_prev_ = false;
    }

    [[nodiscard]] const OrderBook& book() const noexcept { return book_; }
    [[nodiscard]] const EngineConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const EngineStats& stats() const noexcept { return stats_; }
    [[nodiscard]] SampleTable& table() noexcept { return table_; }
    [[nodiscard]] std::size_t feature_count() const noexcept { return names_.size(); }
    [[nodiscard]] const std::vector<std::string>& feature_names() const noexcept { return names_; }

private:
    void sample(TimestampUs t);
    void write_features(TimestampUs t, double mid, std::span<float> out);
    void reset_windows();
    void update_ofi();

    EngineConfig cfg_;
    OrderBook book_;
    EngineStats stats_;
    SampleTable table_;
    std::vector<std::string> names_;

    TimestampUs next_sample_{0}, last_local_{0}, last_book_ts_{0};
    bool prev_snapshot_{false};

    // Best quotes after the previous valid event, for event-level order flow imbalance.
    bool has_prev_{false};
    Level prev_bid_{}, prev_ask_{};

    // Accumulators for the current sample interval.
    double ofi_{0}, buy_usd_{0}, sell_usd_{0};
    std::uint32_t trades_{0}, updates_{0};

    // Windows, in samples.
    RingBuffer<double> log_mid_{301};
    RollingStats ret2_10_{10}, ret2_60_{60}, ret2_300_{300}, retprod_60_{60};
    RollingStats ofi_10_{10}, ofi_60_{60}, flow_10_{10}, flow_60_{60}, ntr_60_{60}, spread_60_{60}, depth_60_{60};
    std::vector<RollingStats> cost_60_, cost_300_;
    double last_ret_{0};
    int invalid_run_{0};
    std::vector<double> mid_hist_;  // mids by sample age for label sizing; NaN when invalid
    std::size_t hist_pos_{0};
};

}  // namespace marketshift
