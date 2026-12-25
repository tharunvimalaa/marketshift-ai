#pragma once
// Event-driven simulation of hypothetical parent orders against the recorded visible book.
// The replayed market does not react to simulated fills: this measures visible-book cost, not market impact.
#include <cstdint>
#include <queue>
#include <string>
#include <vector>

#include "marketshift/liquidity_cost.hpp"
#include "marketshift/order_book.hpp"

namespace marketshift {

struct ParentOrder {
    std::int64_t id{};
    Side side{Side::Bid};  // Bid = buy
    double notional{};     // converted to a fixed quantity at the arrival midpoint
    TimestampUs arrival{};
    TimestampUs deadline{};
    int slots{10};                   // decision points, equally spaced from arrival
    double max_child_fraction{1.0};  // of parent quantity
    double participation{1.0};       // of each visible level
};

enum class PolicyKind : std::uint8_t { Immediate, TimeSliced, Tilt, UncertaintyTilt };

struct PolicySpec {
    std::string name;
    PolicyKind kind{PolicyKind::TimeSliced};
    int forecast{-1};   // index into the forecast series used by the tilt policies
    double kappa{1.0};  // tilt strength
};

/// Forecasts of next-slot cost for one child size. Values at ts[i] must be computable at ts[i].
struct ForecastSeries {
    std::vector<TimestampUs> ts;
    std::vector<double> lo[2], mid[2], hi[2];  // indexed by side
    std::vector<std::uint8_t> abstain;
    TimestampUs max_age{10'000'000};
};

enum class Reason : std::uint8_t {
    Immediate,
    Scheduled,
    CheapNow,
    ExpensiveNow,
    Abstained,
    NoForecast,
    FinalSlot,
    Sweep,
    BookInvalid
};

struct Decision {
    std::int64_t parent{};
    int policy{};
    TimestampUs ts{};
    Qty qty{}, remaining{};
    double cost_now{kNaN}, forecast{kNaN};
    Reason reason{};
};

struct Fill {
    std::int64_t parent{};
    int policy{};
    TimestampUs decided{}, executed{};
    Qty qty{};
    double vwap{}, mid{}, cost_bps{}, decision_mid{};
};

struct ParentResult {
    std::int64_t parent{};
    int policy{};
    bool started{false};
    Qty qty{}, filled{};
    double arrival_mid{kNaN};
    double shortfall_bps{kNaN};  // filled quantity versus arrival midpoint, excluding fees
    double liquidity_bps{kNaN};  // part paid to spread and depth at execution
    double timing_bps{kNaN};     // part due to midpoint drift since arrival; liquidity + timing = shortfall
    double fee_bps{0};
    double vwap{kNaN};
    double worst_child_bps{kNaN};
    double mean_delay_s{kNaN};  // quantity-weighted time from arrival to fill
    int children{0};
    [[nodiscard]] double completion() const noexcept {
        return qty > 0 ? static_cast<double>(filled) / static_cast<double>(qty) : 0;
    }
};

struct SimConfig {
    TimestampUs latency{0};
    double fee_bps{0};
    bool record_detail{false};
    TimestampUs stale{10'000'000};
};

class ExecutionSimulator {
public:
    ExecutionSimulator(SimConfig cfg, std::vector<ParentOrder> parents, std::vector<PolicySpec> policies,
                       std::vector<ForecastSeries> forecasts);

    /// Runs every action scheduled strictly before `t` against `book`, which must hold all events before `t`.
    /// `last_update` is the receipt time of the newest book event; older books than SimConfig::stale are unusable.
    void run_until(TimestampUs t, const OrderBook& book, TimestampUs last_update);
    /// Computes results. Actions later than the last run_until() never happen; their quantity stays unfilled.
    void finish();

    [[nodiscard]] const std::vector<ParentResult>& results() const noexcept { return results_; }
    [[nodiscard]] const std::vector<Decision>& decisions() const noexcept { return decisions_; }
    [[nodiscard]] const std::vector<Fill>& fills() const noexcept { return fills_; }

private:
    enum class ActionKind : std::uint8_t { Arrive, Decide, Execute };
    struct Action {
        TimestampUs time{};
        std::uint64_t seq{};
        std::size_t run{};
        ActionKind kind{};
        int slot{};
        Qty qty{};
        TimestampUs decided{};
        double decision_mid{};
        bool operator>(const Action& o) const noexcept { return time != o.time ? time > o.time : seq > o.seq; }
    };
    struct Run {  // one parent under one policy
        std::size_t parent{};
        int policy{};
        Qty qty{}, filled{}, in_flight{};
        Int128 notional{};
        double liq{0}, timing{0}, delay{0};
        bool sweep_pending{false};
    };

    void schedule(Action a);
    [[nodiscard]] bool usable(const OrderBook& b, TimestampUs t) const { return b.valid() && t - last_update_ <= cfg_.stale; }
    void arrive(const Action& a, const OrderBook& book);
    void decide(const Action& a, const OrderBook& book);
    void execute(const Action& a, const OrderBook& book);
    [[nodiscard]] double tilt(const PolicySpec& p, const ParentOrder& o, TimestampUs t, double now, Reason& why, double& fc);

    SimConfig cfg_;
    std::vector<ParentOrder> parents_;
    std::vector<PolicySpec> policies_;
    std::vector<ForecastSeries> forecasts_;
    std::vector<Run> runs_;
    std::vector<ParentResult> results_;
    std::vector<Decision> decisions_;
    std::vector<Fill> fills_;
    std::priority_queue<Action, std::vector<Action>, std::greater<>> queue_;
    std::uint64_t seq_{0};
    TimestampUs last_update_{0};
};

/// Replays a session's book through the simulator.
void simulate_session(const std::string& book_path, ExecutionSimulator& sim, std::uint64_t max_events = 0);

}  // namespace marketshift
