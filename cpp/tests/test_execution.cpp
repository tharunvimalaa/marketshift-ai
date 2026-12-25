#include <gtest/gtest.h>

#include <cmath>
#include <map>
#include <stdexcept>

#include "helpers.hpp"
#include "marketshift/execution_engine.hpp"

using namespace ms_test;

namespace {
constexpr TimestampUs S = 1'000'000;
constexpr TimestampUs T0 = 1'700'000'000 * S;

/// Drives a simulator from explicit events in the same way as simulate_session.
void drive(ExecutionSimulator& sim, const std::vector<MarketEvent>& ev) {
    OrderBook b;
    TimestampUs last = 0;
    for (const auto& e : ev) {
        if (e.local_ts > last) sim.run_until(e.local_ts, b, last);
        last = e.local_ts;
        b.apply(e);
    }
    sim.run_until(last + 1, b, last);
    sim.finish();
}

/// Constant book (bid 99, ask 101, deep second level) refreshed every second.
std::vector<MarketEvent> flat(int seconds, double top = 1, double deep = 100) {
    std::vector<MarketEvent> v{snap(T0, Side::Bid, 99, top), snap(T0, Side::Ask, 101, top), snap(T0, Side::Bid, 98, deep),
                               snap(T0, Side::Ask, 102, deep)};
    for (int i = 1; i <= seconds; ++i) v.push_back(upd(T0 + i * S, Side::Ask, 150, i));
    return v;
}
ParentOrder parent(double notional, Side s = Side::Bid) {
    return {.id = 1, .side = s, .notional = notional, .arrival = T0 + 2 * S, .deadline = T0 + 12 * S, .slots = 5};
}
ForecastSeries constant_forecast(double lo, double mid, double hi, bool abstain = false) {
    ForecastSeries f;
    for (int i = 0; i < 20; ++i) {
        f.ts.push_back(T0 + i * S);
        for (int s = 0; s < 2; ++s) {
            f.lo[s].push_back(lo);
            f.mid[s].push_back(mid);
            f.hi[s].push_back(hi);
        }
        f.abstain.push_back(abstain);
    }
    return f;
}
}  // namespace

TEST(Execution, ImmediateVersusSlicedAccounting) {
    ExecutionSimulator sim({.fee_bps = 10, .record_detail = true}, {parent(500)},
                           {{"imm", PolicyKind::Immediate}, {"twap", PolicyKind::TimeSliced}}, {});
    drive(sim, flat(20));
    const auto& imm = sim.results()[0];
    const auto& tw = sim.results()[1];
    // qty = 500/100 = 5: immediate buys 1@101 + 4@102; slices of 1 all fill at 101.
    EXPECT_DOUBLE_EQ(imm.completion(), 1.0);
    EXPECT_NEAR(imm.shortfall_bps, 1e4 * (101.8 - 100) / 100, 1e-9);
    EXPECT_NEAR(imm.fee_bps, 10 * 1.018, 1e-9);
    EXPECT_EQ(imm.children, 1);
    EXPECT_NEAR(tw.shortfall_bps, 100.0, 1e-9);
    EXPECT_EQ(tw.children, 5);
    EXPECT_NEAR(tw.mean_delay_s, 4.0, 1e-9);
}

TEST(Execution, SellSideIsSymmetric) {
    ExecutionSimulator sim({}, {parent(500, Side::Ask)}, {{"imm", PolicyKind::Immediate}}, {});
    drive(sim, flat(20));
    EXPECT_NEAR(sim.results()[0].shortfall_bps, 180.0, 1e-9);
}

TEST(Execution, LatencyUsesTheBookAtArrivalOfTheChild) {
    auto ev = flat(20);
    // The ask doubles away 100 ms after the decision; with 200 ms latency the child must pay the new price.
    std::vector<MarketEvent> moved;
    for (const auto& e : ev) {
        if (e.local_ts == T0 + 3 * S) { moved.push_back(upd(T0 + 2 * S + 100'000, Side::Ask, 101, 0)); }
        moved.push_back(e);
    }
    ExecutionSimulator fast({.latency = 0}, {parent(100)}, {{"imm", PolicyKind::Immediate}}, {});
    ExecutionSimulator slow({.latency = 200'000}, {parent(100)}, {{"imm", PolicyKind::Immediate}}, {});
    drive(fast, moved);
    drive(slow, moved);
    EXPECT_NEAR(fast.results()[0].vwap, 101, 1e-9);
    EXPECT_NEAR(slow.results()[0].vwap, 102, 1e-9);
    const auto& r = slow.results()[0];
    EXPECT_NEAR(r.liquidity_bps + r.timing_bps, r.shortfall_bps, 1e-9);
    EXPECT_GT(r.timing_bps, 0);
}

TEST(Execution, UnfilledQuantityIsReportedNotHidden) {
    ExecutionSimulator sim({}, {parent(5000)}, {{"imm", PolicyKind::Immediate}, {"twap", PolicyKind::TimeSliced}}, {});
    drive(sim, {snap(T0, Side::Bid, 99, 1), snap(T0, Side::Ask, 101, 1), upd(T0 + S, Side::Bid, 98, 1),
                upd(T0 + 10 * S, Side::Bid, 97, 1)});
    for (const auto& r : sim.results()) {
        EXPECT_LT(r.completion(), 1.0);
        EXPECT_GT(r.qty, r.filled);
    }
}

TEST(Execution, ArrivalOnUnusableBookIsNotStarted) {
    ExecutionSimulator sim({}, {parent(100)}, {{"imm", PolicyKind::Immediate}}, {});
    drive(sim, {snap(T0, Side::Bid, 99, 1), snap(T0 + 1, Side::Ask, 98, 1), upd(T0 + 20 * S, Side::Bid, 97, 1)});
    EXPECT_FALSE(sim.results()[0].started);
}

TEST(Execution, TiltDirectionAbstentionAndMandatoryCompletion) {
    // Current cost of a small slice is 100 bps.
    ExecutionSimulator sim({.record_detail = true}, {parent(100)},
                           {{"cheap_later", PolicyKind::Tilt, 0},
                            {"dear_later", PolicyKind::Tilt, 1},
                            {"abstain", PolicyKind::UncertaintyTilt, 2},
                            {"unsure", PolicyKind::UncertaintyTilt, 3}},
                           {constant_forecast(20, 25, 30), constant_forecast(390, 400, 410),
                            constant_forecast(20, 25, 30, true), constant_forecast(1, 90, 9000)});
    drive(sim, flat(20));
    std::map<int, Decision> first;
    for (const auto& d : sim.decisions()) first.try_emplace(d.policy, d);
    EXPECT_EQ(first[0].reason, Reason::ExpensiveNow);
    EXPECT_EQ(first[0].qty, 0);
    EXPECT_EQ(first[1].reason, Reason::CheapNow);
    EXPECT_EQ(first[1].qty, to_atoms(0.4));  // clamped at twice the 0.2 slice
    EXPECT_EQ(first[2].reason, Reason::Abstained);
    EXPECT_EQ(first[2].qty, to_atoms(0.2));
    EXPECT_NEAR(static_cast<double>(first[3].qty), static_cast<double>(to_atoms(0.2)),
                0.01 * static_cast<double>(to_atoms(0.2)));
    for (const auto& r : sim.results()) EXPECT_DOUBLE_EQ(r.completion(), 1.0);  // deferral never escapes the order
}

TEST(Execution, ForecastsFromTheFutureAreInvisible) {
    ForecastSeries f = constant_forecast(20, 25, 30);
    for (auto& t : f.ts) t += 100 * S;
    ExecutionSimulator sim({.record_detail = true}, {parent(100)}, {{"tilt", PolicyKind::Tilt, 0}}, {f});
    drive(sim, flat(20));
    for (const auto& d : sim.decisions()) EXPECT_TRUE(d.reason == Reason::NoForecast || d.reason == Reason::FinalSlot);
}

TEST(Execution, FillsReconcileWithResults) {
    ExecutionSimulator sim({.latency = 50'000, .record_detail = true},
                           {{.id = 7,
                             .side = Side::Bid,
                             .notional = 90'000,
                             .arrival = 1'700'000'000'000'000 + S,
                             .deadline = 1'700'000'000'000'000 + 9 * S,
                             .slots = 8,
                             .max_child_fraction = 0.3,
                             .participation = 0.5}},
                           {{"twap", PolicyKind::TimeSliced}, {"imm", PolicyKind::Immediate}}, {});
    drive(sim, random_stream(20'000, 9));
    for (int p = 0; p < 2; ++p) {
        double q = 0, n = 0;
        for (const auto& f : sim.fills())
            if (f.policy == p) {
                q += from_atoms(f.qty);
                n += from_atoms(f.qty) * f.vwap;
                EXPECT_GE(f.executed, f.decided + 50'000);
            }
        const auto& r = sim.results()[static_cast<std::size_t>(p)];
        ASSERT_GT(q, 0);
        EXPECT_NEAR(q, from_atoms(r.filled), 1e-9);
        EXPECT_NEAR(n / q, r.vwap, 1e-6);
        EXPECT_NEAR(r.liquidity_bps + r.timing_bps, r.shortfall_bps, 1e-6);
    }
}

TEST(Execution, RejectsInvalidConfiguration) {
    EXPECT_THROW(ExecutionSimulator({}, {parent(100)}, {{"t", PolicyKind::Tilt}}, {}), std::invalid_argument);
    EXPECT_THROW(ExecutionSimulator({}, {parent(-1)}, {{"i", PolicyKind::Immediate}}, {}), std::invalid_argument);
    EXPECT_THROW(ExecutionSimulator({.latency = -1}, {}, {}, {}), std::invalid_argument);
}

namespace {
/// Side-specific, time-varying forecast: value(side, second).
template <class F>
ForecastSeries varying(F value, TimestampUs offset = 0) {
    ForecastSeries f;
    for (int i = 0; i < 20; ++i) {
        f.ts.push_back(T0 + i * S + offset);
        for (int s = 0; s < 2; ++s) {
            f.lo[s].push_back(value(s, i) / 2);
            f.mid[s].push_back(value(s, i));
            f.hi[s].push_back(value(s, i) * 4);
        }
        f.abstain.push_back(0);
    }
    return f;
}
}  // namespace

TEST(Execution, UsesLatestForecastAtOrBeforeTheDecisionForItsOwnSide) {
    const auto value = [](int side, int sec) { return 50.0 + 10 * sec + 1000 * side; };
    for (const Side side : {Side::Bid, Side::Ask}) {
        for (const TimestampUs offset : {TimestampUs{0}, TimestampUs{1}}) {  // one microsecond late means not yet known
            ExecutionSimulator sim({.record_detail = true}, {parent(100, side)}, {{"t", PolicyKind::Tilt, 0}},
                                   {varying(value, offset)});
            drive(sim, flat(20));
            const auto& d = sim.decisions().front();
            ASSERT_EQ(d.ts, T0 + 2 * S);
            EXPECT_DOUBLE_EQ(d.forecast, value(static_cast<int>(side), offset ? 1 : 2));
        }
    }
}

TEST(Execution, StaleForecastsAreIgnored) {
    auto f = constant_forecast(20, 25, 30);
    f.max_age = 500'000;
    for (auto& t : f.ts) t -= 600'000;
    ExecutionSimulator sim({.record_detail = true}, {parent(100)}, {{"t", PolicyKind::Tilt, 0}}, {f});
    drive(sim, flat(20));
    EXPECT_EQ(sim.decisions().front().reason, Reason::NoForecast);
}

// Forecast equal to the cost of one base slice: there is no reason to deviate, at any slot, even after earlier tilts.
TEST(Execution, CurrentCostIsPricedAtTheForecastSize) {
    ParentOrder o = parent(1000);  // 10 units in 5 slots: base slice 2 = 1@101 + 1@102 = 150 bps
    ExecutionSimulator sim({.record_detail = true}, {o}, {{"t", PolicyKind::Tilt, 0}},
                           {varying([](int, int sec) { return sec <= 2 ? 300.0 : 150.0; })});
    drive(sim, flat(20));
    const auto& d = sim.decisions();
    EXPECT_EQ(d[0].reason, Reason::CheapNow);
    for (std::size_t i = 0; i + 1 < d.size(); ++i) EXPECT_NEAR(d[i].cost_now, 150.0, 1e-9);
    EXPECT_NEAR(static_cast<double>(d[1].qty), static_cast<double>(d[1].remaining) / 4, 2);
}

TEST(Execution, UncertaintyWeightUsesTheBoundTowardsTheCurrentCost) {
    // Cost now 100. Forecast 200 with lo 100, hi 800: edge log 2, distance to lo log 2, so full weight.
    ExecutionSimulator sim({.record_detail = true}, {parent(500)}, {{"u", PolicyKind::UncertaintyTilt, 0}},
                           {varying([](int, int) { return 200.0; })});
    drive(sim, flat(20));
    const auto& d = sim.decisions().front();
    EXPECT_NEAR(static_cast<double>(d.qty) / static_cast<double>(d.remaining) * 5, 1 + std::log(2.0), 1e-6);
}

TEST(Execution, SweepsLeftoverUntilTheDeadlineAndNeverAfter) {
    // One unit is visible at a time; it is replenished each second. Fifteen units are wanted within 10 s.
    std::vector<MarketEvent> ev{snap(T0, Side::Bid, 99, 1), snap(T0, Side::Ask, 101, 1)};
    for (int i = 1; i <= 30; ++i) ev.push_back(upd(T0 + i * S, Side::Bid, 98, i));
    ParentOrder o = parent(1500);
    ExecutionSimulator sim({.latency = 300'000, .record_detail = true}, {o}, {{"imm", PolicyKind::Immediate}}, {});
    drive(sim, ev);
    ASSERT_GT(sim.fills().size(), 3u);
    for (const auto& f : sim.fills()) EXPECT_LE(f.executed, o.deadline);
    EXPECT_LT(sim.results()[0].completion(), 1.0);
}

TEST(Execution, ActionsSeeEventsAtTheirOwnTimestamp) {
    auto ev = flat(20);
    std::vector<MarketEvent> moved;
    for (const auto& e : ev) {
        moved.push_back(e);
        if (e.local_ts == T0 + 2 * S) moved.push_back(upd(T0 + 2 * S, Side::Ask, 101, 0));
    }
    ExecutionSimulator sim({}, {parent(100)}, {{"imm", PolicyKind::Immediate}}, {});
    drive(sim, moved);
    EXPECT_NEAR(sim.results()[0].vwap, 102, 1e-9);
}

TEST(Execution, ChildrenArrivingAfterTheDeadlineDoNotFill) {
    // The last slot decides 8 s after arrival; with 3 s latency its child arrives 1 s after the deadline.
    const ParentOrder o = parent(500);
    ExecutionSimulator sim({.latency = 3 * S, .record_detail = true}, {o}, {{"twap", PolicyKind::TimeSliced}}, {});
    drive(sim, flat(20));
    EXPECT_EQ(sim.fills().size(), 4u);
    EXPECT_NEAR(sim.results()[0].completion(), 0.8, 1e-9);
}

TEST(Execution, ChildSizeCapHoldsAndTheRestIsSwept) {
    ParentOrder o = parent(500);
    o.max_child_fraction = 0.4;
    ExecutionSimulator sim({.record_detail = true}, {o}, {{"imm", PolicyKind::Immediate}}, {});
    drive(sim, flat(20));
    ASSERT_EQ(sim.fills().size(), 3u);
    for (const auto& f : sim.fills()) EXPECT_LE(f.qty, sim.results()[0].qty * 2 / 5);
    EXPECT_DOUBLE_EQ(sim.results()[0].completion(), 1.0);
}
