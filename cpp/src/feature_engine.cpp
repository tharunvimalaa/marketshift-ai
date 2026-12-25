#include "marketshift/feature_engine.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace marketshift {
namespace {

constexpr double kEps = 1e-12;
constexpr std::array<int, 3> kDepthLevels{5, 10, 25};
constexpr std::array<double, 4> kBandsBps{1, 5, 10, 25};

std::string cost_tag(double q, int s) { return (s == 0 ? "buy_" : "sell_") + std::to_string(static_cast<long long>(q)); }

/// Depth near the touch for one side, gathered in a single walk.
struct SideDepth {
    std::array<double, 3> qty{};  // cumulative base quantity at kDepthLevels
    std::array<double, 4> usd{};  // notional within kBandsBps of mid
    double top_qty{0};
};

template <class SideT>
SideDepth gather(const SideT& side, double mid, double sign) {
    SideDepth d;
    int i = 0;
    double cum = 0;
    side.walk([&](Level l) {
        const double p = from_atoms(l.price), q = from_atoms(l.qty);
        const double dist = 1e4 * sign * (p - mid) / mid;
        ++i;
        if (i == 1) d.top_qty = q;
        if (i <= kDepthLevels.back()) {
            cum += q;
            for (std::size_t k = 0; k < kDepthLevels.size(); ++k)
                if (i <= kDepthLevels[k]) d.qty[k] = cum;
        }
        for (std::size_t k = 0; k < kBandsBps.size(); ++k)
            if (dist <= kBandsBps[k]) d.usd[k] += p * q;
        return i < kDepthLevels.back() || dist <= kBandsBps.back();
    });
    return d;
}

double imbalance(double b, double a) { return (b - a) / (b + a + kEps); }

}  // namespace

FeatureEngine::FeatureEngine(EngineConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.sample_us <= 0 || cfg_.notionals.empty() || cfg_.horizons.empty())
        throw std::invalid_argument("invalid engine configuration");
    for (int h : cfg_.horizons)
        if (h <= 0) throw std::invalid_argument("horizons must be positive");
    for (double q : cfg_.notionals)
        if (!(q > 0)) throw std::invalid_argument("notionals must be positive");

    names_ = {"log_spread_bps", "imb_l1", "microprice_dev_bps", "ret_1_bps", "ret_5_bps", "ret_30_bps", "ret_300_bps"};
    for (int k : kDepthLevels) names_.push_back("imb_l" + std::to_string(k));
    for (const char* s : {"bid", "ask"})
        for (double b : kBandsBps)
            names_.push_back(std::string("log_usd_") + s + "_" + std::to_string(static_cast<int>(b)) + "bps");
    for (const char* n : {"conc_bid",     "conc_ask",      "ofi_1",       "ofi_10",      "ofi_60",
                          "log_trades_1", "log_trades_60", "flow_1",      "flow_10",     "flow_60",
                          "log_rv_10",    "log_rv_60",     "log_rv_300",  "autocorr_60", "log_spread_dev_60",
                          "spread_cv_60", "log_updates_1", "staleness_s", "tod_sin",     "tod_cos"})
        names_.emplace_back(n);
    for (const char* p : {"log_cost_", "log_cost60_", "log_cost300_"})
        for (double q : cfg_.notionals)
            for (int s = 0; s < 2; ++s) names_.push_back(p + cost_tag(q, s));

    const std::size_t nc = cfg_.notionals.size() * 2;
    cost_60_.assign(nc, RollingStats(60));
    cost_300_.assign(nc, RollingStats(300));
    mid_hist_.assign(static_cast<std::size_t>(*std::ranges::max_element(cfg_.horizons)) + 1, kNaN);
}

void FeatureEngine::reset_windows() {
    log_mid_.clear();
    for (RollingStats* r : {&ret2_10_, &ret2_60_, &ret2_300_, &retprod_60_, &ofi_10_, &ofi_60_, &flow_10_, &flow_60_, &ntr_60_,
                            &spread_60_, &depth_60_})
        r->clear();
    for (auto& r : cost_60_) r.clear();
    for (auto& r : cost_300_) r.clear();
    last_ret_ = 0;
}

void FeatureEngine::update_ofi() {
    // Cont, Kukanov & Stoikov (2014) event contribution from successive best quotes.
    if (!book_.valid()) {
        has_prev_ = false;
        return;
    }
    const Level b = book_.best_bid(), a = book_.best_ask();
    if (has_prev_) {
        double e = 0;
        if (b.price >= prev_bid_.price) e += from_atoms(b.qty);
        if (b.price <= prev_bid_.price) e -= from_atoms(prev_bid_.qty);
        if (a.price <= prev_ask_.price) e -= from_atoms(a.qty);
        if (a.price >= prev_ask_.price) e += from_atoms(prev_ask_.qty);
        ofi_ += e;
    }
    prev_bid_ = b;
    prev_ask_ = a;
    has_prev_ = true;
}

void FeatureEngine::on_event(const MarketEvent& e) {
    // Receipt timestamps that step backwards are processed in file order at the latest time already seen.
    const TimestampUs t = std::max(e.local_ts, last_local_);
    if (e.local_ts < last_local_) ++stats_.timestamp_regressions;
    if (next_sample_ == 0) next_sample_ = (t / cfg_.sample_us + 1) * cfg_.sample_us;
    if (t > next_sample_) advance_to(t - 1);
    last_local_ = t;
    ++stats_.events;

    if (e.type == EventType::Trade) {
        ++stats_.trades;
        ++trades_;
        (e.side == Side::Bid ? buy_usd_ : sell_usd_) += from_atoms(e.price) * from_atoms(e.qty);
        return;
    }
    const bool snap = e.type == EventType::Snapshot;
    if (snap && !prev_snapshot_) ++stats_.snapshots;
    prev_snapshot_ = snap;
    if (!book_.apply(e)) {
        ++stats_.dropped;
        return;
    }
    ++stats_.book_events;
    ++updates_;
    last_book_ts_ = t;
    if (book_.status() == BookStatus::Crossed) ++stats_.crossed_events;
    update_ofi();
}

void FeatureEngine::advance_to(TimestampUs t) {
    if (next_sample_ == 0) return;
    while (next_sample_ <= t) {
        sample(next_sample_);
        next_sample_ += cfg_.sample_us;
    }
}

void FeatureEngine::sample(TimestampUs t) {
    const std::size_t nf = names_.size(), nc = cfg_.notionals.size() * 2, nh = cfg_.horizons.size();
    const std::size_t row = table_.rows();
    const BookStatus st = book_.status();
    const bool stale = t - last_book_ts_ > cfg_.stale_us;
    const bool ok = st == BookStatus::Valid && !stale;
    ++stats_.samples;
    if (!ok) ++stats_.invalid_samples;
    if (stale) ++stats_.stale_samples;
    if (st == BookStatus::Crossed) ++stats_.crossed_samples;

    table_.ts.push_back(t);
    table_.valid.push_back(ok ? 1 : 0);
    table_.features.resize((row + 1) * nf, std::numeric_limits<float>::quiet_NaN());
    table_.cost.resize((row + 1) * nc, kNaN);
    table_.matured.resize((row + 1) * nc * nh, kNaN);
    table_.book_px.resize((row + 1) * 2 * cfg_.top_k, kNaN);
    table_.book_qty.resize((row + 1) * 2 * cfg_.top_k, 0.0f);

    const double mid = ok ? book_.mid() : kNaN;
    table_.mid.push_back(mid);
    mid_hist_[hist_pos_] = mid;

    if (ok) {
        invalid_run_ = 0;
        double* cost = table_.cost.data() + row * nc;
        for (std::size_t q = 0; q < cfg_.notionals.size(); ++q)
            for (int s = 0; s < 2; ++s)
                cost[q * 2 + static_cast<std::size_t>(s)] =
                    liquidity_cost_bps(book_, static_cast<Side>(s), to_atoms(cfg_.notionals[q] / mid));
        double* mat = table_.matured.data() + row * nc * nh;
        for (std::size_t h = 0; h < nh; ++h) {
            const std::size_t n = mid_hist_.size();
            const double m0 = mid_hist_[(hist_pos_ + n - static_cast<std::size_t>(cfg_.horizons[h])) % n];
            if (std::isnan(m0)) continue;
            for (std::size_t q = 0; q < cfg_.notionals.size(); ++q)
                for (int s = 0; s < 2; ++s)
                    mat[(h * cfg_.notionals.size() + q) * 2 + static_cast<std::size_t>(s)] =
                        liquidity_cost_bps(book_, static_cast<Side>(s), to_atoms(cfg_.notionals[q] / m0));
        }
        write_features(t, mid, std::span(table_.features).subspan(row * nf, nf));
        for (std::size_t s = 0; s < 2 && cfg_.top_k > 0; ++s) {
            double* px = table_.book_px.data() + (row * 2 + s) * cfg_.top_k;
            float* qt = table_.book_qty.data() + (row * 2 + s) * cfg_.top_k;
            std::size_t i = 0;
            const auto take = [&](Level l) {
                px[i] = from_atoms(l.price);
                qt[i] = static_cast<float>(from_atoms(l.qty));
                return ++i < cfg_.top_k;
            };
            if (s == 0) book_.bids().walk(take);
            else book_.asks().walk(take);
        }
    } else if (++invalid_run_ == cfg_.reset_after) {
        reset_windows();
        ++stats_.window_resets;
    }
    hist_pos_ = (hist_pos_ + 1) % mid_hist_.size();
    ofi_ = buy_usd_ = sell_usd_ = 0;
    trades_ = updates_ = 0;
}

void FeatureEngine::write_features(TimestampUs t, double mid, std::span<float> out) {
    const Level b = book_.best_bid(), a = book_.best_ask();
    const double bp = from_atoms(b.price), ap = from_atoms(a.price), bq = from_atoms(b.qty), aq = from_atoms(a.qty);
    const double spread = 1e4 * (ap - bp) / mid;
    const double micro = (ap * bq + bp * aq) / (bq + aq + kEps);
    const double lm = std::log(mid);

    // Returns are taken between valid samples; the newest is relative to the previous valid sample.
    const double r1 = log_mid_.size() ? 1e4 * (lm - log_mid_.back(0)) : 0.0;
    if (log_mid_.size()) {
        retprod_60_.push(r1 * last_ret_);
        for (RollingStats* r : {&ret2_10_, &ret2_60_, &ret2_300_}) r->push(r1 * r1);
    }
    last_ret_ = r1;
    log_mid_.push(lm);
    const auto ret = [&](std::size_t n) { return 1e4 * (lm - log_mid_.back(std::min(n, log_mid_.size() - 1))); };

    const SideDepth db = gather(book_.bids(), mid, -1.0), da = gather(book_.asks(), mid, 1.0);
    const double flow = buy_usd_ - sell_usd_;
    depth_60_.push(0.5 * (bq + aq));
    ofi_10_.push(ofi_);
    ofi_60_.push(ofi_);
    flow_10_.push(flow);
    flow_60_.push(flow);
    ntr_60_.push(static_cast<double>(trades_));
    spread_60_.push(spread);
    const double dn = depth_60_.mean() + kEps;
    const auto slog = [](double x) { return std::copysign(std::log1p(std::abs(x)), x); };  // signed log
    const auto pos_log = [](double x) { return std::log(std::max(x, 1e-4)); };

    std::size_t i = 0;
    const auto put = [&](double x) { out[i++] = static_cast<float>(x); };
    put(pos_log(spread));
    put(imbalance(bq, aq));
    put(1e4 * (micro - mid) / mid);
    put(r1);
    put(ret(5));
    put(ret(30));
    put(ret(300));
    for (std::size_t k = 0; k < kDepthLevels.size(); ++k) put(imbalance(db.qty[k], da.qty[k]));
    for (double x : db.usd) put(std::log1p(x));
    for (double x : da.usd) put(std::log1p(x));
    put(db.top_qty / (db.qty[1] + kEps));
    put(da.top_qty / (da.qty[1] + kEps));
    put(slog(ofi_ / dn));
    put(slog(ofi_10_.sum() / dn));
    put(slog(ofi_60_.sum() / dn));
    put(std::log1p(static_cast<double>(trades_)));
    put(std::log1p(ntr_60_.sum()));
    put(slog(flow / 1e3));
    put(slog(flow_10_.sum() / 1e3));
    put(slog(flow_60_.sum() / 1e3));
    for (const RollingStats* r : {&ret2_10_, &ret2_60_, &ret2_300_}) put(0.5 * std::log(r->mean() + 1e-4));
    const double v = ret2_60_.mean();
    put(v > 1e-9 ? std::clamp(retprod_60_.mean() / v, -1.0, 1.0) : 0.0);
    put(pos_log(spread) - pos_log(spread_60_.mean()));
    put(spread_60_.stddev() / (spread_60_.mean() + 1e-6));
    put(std::log1p(static_cast<double>(updates_)));
    put(static_cast<double>(t - last_book_ts_) * 1e-6);
    const double day = static_cast<double>(t % 86'400'000'000) / 86'400e6 * 2.0 * std::numbers::pi;  // UTC phase
    put(std::sin(day));
    put(std::cos(day));

    const std::size_t nc = cost_60_.size();
    const double* cost = table_.cost.data() + (table_.rows() - 1) * nc;
    for (std::size_t c = 0; c < nc; ++c) {
        // Unfillable samples do not enter the trailing means; the instantaneous feature stays NaN.
        if (!std::isnan(cost[c])) {
            cost_60_[c].push(cost[c]);
            cost_300_[c].push(cost[c]);
        }
        put(std::isnan(cost[c]) ? kNaN : pos_log(cost[c]));
    }
    for (const auto& r : cost_60_) put(r.size() ? pos_log(r.mean()) : kNaN);
    for (const auto& r : cost_300_) put(r.size() ? pos_log(r.mean()) : kNaN);
}

}  // namespace marketshift
