#include "marketshift/execution_engine.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "marketshift/replay_engine.hpp"

namespace marketshift {
namespace {
constexpr TimestampUs kRetryUs = 1'000'000;
double sign(Side s) { return s == Side::Bid ? 1.0 : -1.0; }
}  // namespace

ExecutionSimulator::ExecutionSimulator(SimConfig cfg, std::vector<ParentOrder> parents, std::vector<PolicySpec> policies,
                                       std::vector<ForecastSeries> forecasts)
    : cfg_(cfg), parents_(std::move(parents)), policies_(std::move(policies)), forecasts_(std::move(forecasts)) {
    if (cfg_.latency < 0 || cfg_.fee_bps < 0) throw std::invalid_argument("latency and fees must be non-negative");
    for (const auto& p : policies_) {
        const bool needs = p.kind == PolicyKind::Tilt || p.kind == PolicyKind::UncertaintyTilt;
        if (needs && (p.forecast < 0 || static_cast<std::size_t>(p.forecast) >= forecasts_.size()))
            throw std::invalid_argument("policy " + p.name + " needs a forecast series");
    }
    for (const auto& f : forecasts_) {
        if (!std::ranges::is_sorted(f.ts)) throw std::invalid_argument("forecast timestamps must be sorted");
        for (int s = 0; s < 2; ++s)
            if (f.lo[s].size() != f.ts.size() || f.mid[s].size() != f.ts.size() || f.hi[s].size() != f.ts.size())
                throw std::invalid_argument("forecast arrays differ in length");
        if (f.abstain.size() != f.ts.size()) throw std::invalid_argument("forecast arrays differ in length");
    }
    for (std::size_t i = 0; i < parents_.size(); ++i) {
        const ParentOrder& o = parents_[i];
        if (!(o.notional > 0) || o.slots < 1 || o.deadline <= o.arrival || !(o.participation > 0 && o.participation <= 1) ||
            !(o.max_child_fraction > 0 && o.max_child_fraction <= 1))
            throw std::invalid_argument("invalid parent order");
        for (std::size_t p = 0; p < policies_.size(); ++p) {
            runs_.push_back({.parent = i, .policy = static_cast<int>(p)});
            results_.push_back({.parent = o.id, .policy = static_cast<int>(p)});
            schedule({.time = o.arrival, .run = runs_.size() - 1, .kind = ActionKind::Arrive});
        }
    }
}

void ExecutionSimulator::schedule(Action a) {
    a.seq = seq_++;
    queue_.push(a);
}

void ExecutionSimulator::run_until(TimestampUs t, const OrderBook& book, TimestampUs last_update) {
    last_update_ = last_update;
    while (!queue_.empty() && queue_.top().time < t) {
        const Action a = queue_.top();
        queue_.pop();
        switch (a.kind) {
            case ActionKind::Arrive: arrive(a, book); break;
            case ActionKind::Decide: decide(a, book); break;
            case ActionKind::Execute: execute(a, book); break;
        }
    }
}

void ExecutionSimulator::arrive(const Action& a, const OrderBook& book) {
    Run& r = runs_[a.run];
    const ParentOrder& o = parents_[r.parent];
    // An order that arrives on an unusable book is reported as not started; every policy sees the same state.
    if (!usable(book, a.time)) return;
    ParentResult& res = results_[a.run];
    res.started = true;
    res.arrival_mid = book.mid();
    r.qty = res.qty = to_atoms(o.notional / res.arrival_mid);
    decide({.time = a.time, .run = a.run, .kind = ActionKind::Decide, .slot = 0}, book);
}

double ExecutionSimulator::tilt(const PolicySpec& p, const ParentOrder& o, TimestampUs t, double now, Reason& why, double& fc) {
    const ForecastSeries& f = forecasts_[static_cast<std::size_t>(p.forecast)];
    const auto it = std::ranges::upper_bound(f.ts, t);
    why = Reason::NoForecast;
    if (it == f.ts.begin() || std::isnan(now) || now <= 0) return 1.0;
    const auto i = static_cast<std::size_t>(it - f.ts.begin()) - 1;
    const auto s = static_cast<std::size_t>(o.side);
    if (t - f.ts[i] > f.max_age || !(f.mid[s][i] > 0)) return 1.0;
    fc = f.mid[s][i];
    const bool uncertain = p.kind == PolicyKind::UncertaintyTilt;
    if (uncertain && f.abstain[i]) {
        why = Reason::Abstained;
        return 1.0;
    }
    const double edge = std::log(fc / now);  // > 0: waiting is expected to cost more than trading now
    double weight = 1.0;
    if (uncertain) {
        const double bound = edge > 0 ? f.lo[s][i] : f.hi[s][i];
        const double half = bound > 0 ? std::abs(std::log(fc / bound)) : 0.0;
        weight = half > 0 ? std::min(1.0, std::abs(edge) / half) : 0.0;
    }
    why = edge > 0 ? Reason::CheapNow : edge < 0 ? Reason::ExpensiveNow : Reason::Scheduled;
    return std::clamp(1.0 + p.kappa * weight * edge, 0.0, 2.0);
}

void ExecutionSimulator::decide(const Action& a, const OrderBook& book) {
    Run& r = runs_[a.run];
    const ParentOrder& o = parents_[r.parent];
    const PolicySpec& p = policies_[static_cast<std::size_t>(r.policy)];
    const Qty remaining = r.qty - r.filled - r.in_flight;
    const bool last = a.slot >= o.slots - 1;
    if (a.slot < o.slots - 1 && p.kind != PolicyKind::Immediate)
        schedule({.time = o.arrival + (o.deadline - o.arrival) * (a.slot + 1) / o.slots,
                  .run = a.run,
                  .kind = ActionKind::Decide,
                  .slot = a.slot + 1});
    if (remaining <= 0) return;

    Decision d{.parent = o.id, .policy = r.policy, .ts = a.time, .remaining = remaining};
    Qty want = remaining;
    if (!usable(book, a.time)) {
        // Nothing can be priced now. Earlier slots roll the quantity forward; the last one keeps retrying.
        d.reason = Reason::BookInvalid;
        if (cfg_.record_detail) decisions_.push_back(d);
        if ((last || p.kind == PolicyKind::Immediate) && a.time + kRetryUs < o.deadline)
            schedule(
                {.time = a.time + kRetryUs, .run = a.run, .kind = ActionKind::Decide, .slot = std::max(a.slot, o.slots - 1)});
        return;
    }
    if (p.kind == PolicyKind::Immediate) {
        d.reason = a.slot == 0 ? Reason::Immediate : Reason::Sweep;
    } else if (last) {
        d.reason = r.sweep_pending ? Reason::Sweep : Reason::FinalSlot;
    } else {
        const Qty base = remaining / (o.slots - a.slot);
        double mult = 1.0;
        d.reason = Reason::Scheduled;
        // Forecasts refer to one base slice of the parent, so the current cost is priced at that size too. Pricing the
        // (changing) remaining slice would mix a size effect into the comparison.
        d.cost_now = liquidity_cost_bps(book, o.side, r.qty / o.slots);
        if (p.kind != PolicyKind::TimeSliced) mult = tilt(p, o, a.time, d.cost_now, d.reason, d.forecast);
        want = std::min(remaining, static_cast<Qty>(static_cast<double>(base) * mult));
    }
    want = std::min(want, std::max<Qty>(1, static_cast<Qty>(static_cast<double>(r.qty) * o.max_child_fraction)));
    d.qty = want;
    if (cfg_.record_detail) decisions_.push_back(d);
    if (want > 0) {
        r.in_flight += want;
        schedule({.time = a.time + cfg_.latency,
                  .run = a.run,
                  .kind = ActionKind::Execute,
                  .slot = a.slot,
                  .qty = want,
                  .decided = a.time,
                  .decision_mid = book.mid()});
    }
}

void ExecutionSimulator::execute(const Action& a, const OrderBook& book) {
    Run& r = runs_[a.run];
    const ParentOrder& o = parents_[r.parent];
    ParentResult& res = results_[a.run];
    r.in_flight -= a.qty;
    if (usable(book, a.time) && a.time <= o.deadline) {
        const WalkResult w = walk_book(book, o.side, a.qty, o.participation);
        if (w.filled > 0) {
            const double mid = book.mid(), vwap = w.vwap(), q = from_atoms(w.filled), s = sign(o.side);
            r.filled += w.filled;
            r.notional += w.notional;
            r.liq += s * (vwap - mid) * q;
            r.timing += s * (mid - res.arrival_mid) * q;
            r.delay += q * static_cast<double>(a.time - o.arrival) * 1e-6;
            const double c = 1e4 * s * (vwap - mid) / mid;
            res.worst_child_bps = std::isnan(res.worst_child_bps) ? c : std::max(res.worst_child_bps, c);
            ++res.children;
            if (cfg_.record_detail)
                fills_.push_back({o.id, r.policy, a.decided, a.time, w.filled, vwap, mid, c, a.decision_mid});
        }
    }
    // Quantity that could not be filled stays an obligation: once the schedule is exhausted, sweep each second.
    const bool schedule_done =
        policies_[static_cast<std::size_t>(r.policy)].kind == PolicyKind::Immediate || a.slot >= o.slots - 1;
    if (schedule_done && r.filled + r.in_flight < r.qty && a.time + kRetryUs + cfg_.latency <= o.deadline) {
        r.sweep_pending = true;
        schedule({.time = a.time + kRetryUs, .run = a.run, .kind = ActionKind::Decide, .slot = std::max(a.slot, o.slots - 1)});
    }
}

void ExecutionSimulator::finish() {
    for (std::size_t i = 0; i < runs_.size(); ++i) {
        const Run& r = runs_[i];
        ParentResult& res = results_[i];
        res.filled = r.filled;
        if (r.filled <= 0) continue;
        const double q = from_atoms(r.filled), base = res.arrival_mid * q;
        const double s = sign(parents_[r.parent].side);
        res.vwap = static_cast<double>(r.notional) / static_cast<double>(r.filled) / static_cast<double>(kScale);
        res.shortfall_bps = 1e4 * s * (res.vwap - res.arrival_mid) / res.arrival_mid;
        res.liquidity_bps = 1e4 * r.liq / base;
        res.timing_bps = 1e4 * r.timing / base;
        res.fee_bps = cfg_.fee_bps * res.vwap / res.arrival_mid;
        res.mean_delay_s = r.delay / q;
    }
}

void simulate_session(const std::string& book_path, ExecutionSimulator& sim, std::uint64_t max_events) {
    OrderBook book;
    TimestampUs last = 0;
    replay(book_path, "", {.max_events = max_events}, [&](std::span<const MarketEvent> events) {
        for (const MarketEvent& e : events) {
            const TimestampUs t = std::max(last, e.local_ts);
            if (t > last) sim.run_until(t, book, last);
            last = t;
            book.apply(e);
        }
    });
    sim.run_until(last + 1, book, last);
    sim.finish();
}

}  // namespace marketshift
