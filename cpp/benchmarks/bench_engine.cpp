// Synthetic microbenchmarks. Real-event measurements come from `marketshift containers|features|replay`.
#include <benchmark/benchmark.h>

#include <random>

#include "marketshift/feature_engine.hpp"

using namespace marketshift;

namespace {

std::vector<MarketEvent> stream(int depth, std::size_t n, bool churn) {
    std::mt19937_64 g(42);
    std::vector<MarketEvent> v;
    const auto add = [&](EventType t, Side s, std::int64_t cents, double q, TimestampUs ts) {
        MarketEvent e;
        e.type = t;
        e.side = s;
        e.price = cents * (kScale / 100);
        e.qty = to_atoms(q);
        e.local_ts = e.exchange_ts = ts;
        v.push_back(e);
    };
    for (int i = 1; i <= depth; ++i) {
        add(EventType::Snapshot, Side::Bid, 6'000'000 - i, 1, 1'000'000);
        add(EventType::Snapshot, Side::Ask, 6'000'000 + i, 1, 1'000'000);
    }
    std::geometric_distribution<std::int64_t> dist(0.02);
    for (std::size_t i = 0; i < n; ++i) {
        const Side s = g() & 1 ? Side::Bid : Side::Ask;
        const std::int64_t d = 1 + std::min<std::int64_t>(dist(g), depth - 1);
        add(EventType::Update, s, 6'000'000 + (s == Side::Bid ? -d : d),
            churn && (g() & 1) ? 0.0 : 0.5 + static_cast<double>(g() % 100) / 50, 1'000'000 + static_cast<TimestampUs>(i) * 50);
    }
    return v;
}

template <class Book>
void BM_Snapshot(benchmark::State& st) {
    const auto v = stream(static_cast<int>(st.range(0)), 0, false);
    Book b;
    for (auto _ : st) {
        b.invalidate();
        for (const auto& e : v) b.apply(e);
        benchmark::DoNotOptimize(b);
    }
    st.SetItemsProcessed(st.iterations() * static_cast<std::int64_t>(v.size()));
}

template <class Book>
void BM_Update(benchmark::State& st) {
    const int depth = static_cast<int>(st.range(0));
    const auto v = stream(depth, 1 << 16, st.range(1) != 0);
    Book b;
    const std::size_t head = static_cast<std::size_t>(2 * depth);
    for (std::size_t i = 0; i < head; ++i) b.apply(v[i]);
    std::size_t i = head;
    for (auto _ : st) {
        b.apply(v[i]);
        if (++i == v.size()) i = head;
        benchmark::ClobberMemory();
    }
    st.SetItemsProcessed(st.iterations());
}

template <class Book>
void BM_TopK(benchmark::State& st) {
    const auto v = stream(5000, 0, false);
    Book b;
    for (const auto& e : v) b.apply(e);
    std::vector<Level> out(static_cast<std::size_t>(st.range(0)));
    for (auto _ : st) {
        benchmark::DoNotOptimize(b.top_k(Side::Bid, out));
        benchmark::ClobberMemory();
    }
}

void BM_BestQuote(benchmark::State& st) {
    const auto v = stream(5000, 0, false);
    OrderBook b;
    for (const auto& e : v) b.apply(e);
    for (auto _ : st) {
        benchmark::DoNotOptimize(b);
        auto x = b.best_bid();
        auto y = b.best_ask();
        benchmark::DoNotOptimize(x);
        benchmark::DoNotOptimize(y);
    }
}

void BM_LiquidityCost(benchmark::State& st) {
    const auto v = stream(20'000, 0, false);
    OrderBook b;
    for (const auto& e : v) b.apply(e);
    const Qty q = to_atoms(static_cast<double>(st.range(0)) / 60'000.0);
    for (auto _ : st) benchmark::DoNotOptimize(liquidity_cost_bps(b, Side::Bid, q));
}

void BM_RollingStats(benchmark::State& st) {
    RollingStats r(static_cast<std::size_t>(st.range(0)));
    double x = 0.1;
    for (auto _ : st) {
        r.push(x);
        x = x * 1.0000001 + 1e-9;
        benchmark::DoNotOptimize(r.variance());
    }
}

/// Naive alternative to the rolling accumulator: recompute the whole window per push.
void BM_RecomputeStats(benchmark::State& st) {
    const auto n = static_cast<std::size_t>(st.range(0));
    RingBuffer<double> b(n);
    for (std::size_t i = 0; i < n; ++i) b.push(static_cast<double>(i));
    double x = 0.1;
    for (auto _ : st) {
        b.push(x);
        x = x * 1.0000001 + 1e-9;
        double m = 0, v = 0;
        for (std::size_t i = 0; i < n; ++i) m += b.back(i);
        m /= static_cast<double>(n);
        for (std::size_t i = 0; i < n; ++i) v += (b.back(i) - m) * (b.back(i) - m);
        benchmark::DoNotOptimize(v);
    }
}

void BM_FeatureEngine(benchmark::State& st) {
    const auto v = stream(5000, 1 << 18, true);
    for (auto _ : st) {
        EngineConfig c;
        c.top_k = 0;
        FeatureEngine e(c);
        for (const auto& x : v) e.on_event(x);
        benchmark::DoNotOptimize(e.table().rows());
    }
    st.SetItemsProcessed(st.iterations() * static_cast<std::int64_t>(v.size()));
}

}  // namespace

BENCHMARK(BM_Snapshot<MapBook>)->Arg(1000)->Arg(20'000);
BENCHMARK(BM_Snapshot<VectorBook>)->Arg(1000)->Arg(20'000);
BENCHMARK(BM_Snapshot<TickArrayBook>)->Arg(1000)->Arg(20'000);
BENCHMARK(BM_Update<MapBook>)->ArgsProduct({{1000, 20'000}, {0, 1}});
BENCHMARK(BM_Update<VectorBook>)->ArgsProduct({{1000, 20'000}, {0, 1}});
BENCHMARK(BM_Update<TickArrayBook>)->ArgsProduct({{1000, 20'000}, {0, 1}});
BENCHMARK(BM_TopK<MapBook>)->Arg(10)->Arg(25);
BENCHMARK(BM_TopK<VectorBook>)->Arg(10)->Arg(25);
BENCHMARK(BM_TopK<TickArrayBook>)->Arg(10)->Arg(25);
BENCHMARK(BM_BestQuote);
BENCHMARK(BM_LiquidityCost)->Arg(10'000)->Arg(500'000);
BENCHMARK(BM_RollingStats)->Arg(60)->Arg(300);
BENCHMARK(BM_RecomputeStats)->Arg(60)->Arg(300);
BENCHMARK(BM_FeatureEngine)->Unit(benchmark::kMillisecond);
