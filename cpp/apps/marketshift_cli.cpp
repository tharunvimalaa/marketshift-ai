// Standalone native entry point: replay, container comparison, feature processing and model inference.
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

#include "marketshift/replay_engine.hpp"
#ifdef MS_HAVE_ORT
#include "marketshift/inference_engine.hpp"
#endif

using namespace marketshift;
using Clock = std::chrono::steady_clock;

namespace {

using Args = std::map<std::string, std::string>;

double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

double peak_rss_mb() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
    return static_cast<double>(u.ru_maxrss) / 1e6;
#else
    return static_cast<double>(u.ru_maxrss) / 1e3;
#endif
}

std::string need(const Args& a, const std::string& k) {
    const auto it = a.find(k);
    if (it == a.end()) throw std::invalid_argument("missing --" + k);
    return it->second;
}
std::string get(const Args& a, const std::string& k, const std::string& d) {
    const auto it = a.find(k);
    return it == a.end() ? d : it->second;
}

std::vector<MarketEvent> load(const Args& a) {
    std::vector<MarketEvent> ev;
    replay(need(a, "book"), get(a, "trades", ""), {.max_events = std::stoull(get(a, "max-events", "0"))},
           [&](std::span<const MarketEvent> b) { ev.insert(ev.end(), b.begin(), b.end()); });
    return ev;
}

/// End-to-end throughput from compressed file to features, plus a state checksum for determinism checks.
int cmd_replay(const Args& a) {
    ReplayOptions opt{.threaded = get(a, "threads", "2") != "1",
                      .max_events = std::stoull(get(a, "max-events", "0")),
                      .speed = std::stod(get(a, "speed", "0"))};
    EngineConfig cfg;
    cfg.top_k = std::stoul(get(a, "top-k", "0"));
    const auto t0 = Clock::now();
    const SessionResult r = process_session(need(a, "book"), get(a, "trades", ""), cfg, opt);
    const double s = seconds(t0, Clock::now());
    std::uint64_t h = 1469598103934665603ull;  // FNV-1a over the raw feature bytes
    const auto* p = reinterpret_cast<const unsigned char*>(r.table.features.data());
    for (std::size_t i = 0; i < r.table.features.size() * sizeof(float); ++i) h = (h ^ p[i]) * 1099511628211ull;
    std::printf(
        "{\"events\":%llu,\"samples\":%llu,\"invalid_samples\":%llu,\"rejected\":%llu,\"seconds\":%.4f,"
        "\"events_per_s\":%.0f,\"threads\":%d,\"peak_rss_mb\":%.1f,\"feature_hash\":\"%016llx\"}\n",
        static_cast<unsigned long long>(r.stats.events), static_cast<unsigned long long>(r.stats.samples),
        static_cast<unsigned long long>(r.stats.invalid_samples), static_cast<unsigned long long>(r.rejected_lines), s,
        static_cast<double>(r.stats.events) / s, opt.threaded ? 2 : 1, peak_rss_mb(), static_cast<unsigned long long>(h));
    return 0;
}

template <class Book>
void time_book(const char* name, const std::vector<MarketEvent>& ev, int reps) {
    std::vector<double> t;
    Int128 check = 0;
    std::size_t depth = 0;
    for (int r = 0; r < reps; ++r) {
        Book b;
        Int128 c = 0;
        const auto t0 = Clock::now();
        for (const MarketEvent& e : ev) {
            b.apply(e);
            if (b.valid()) c += b.best_bid().price + b.best_ask().qty;
        }
        t.push_back(seconds(t0, Clock::now()));
        check = c;
        depth = b.bids().size() + b.asks().size();
    }
    std::ranges::sort(t);
    std::printf(
        "{\"container\":\"%s\",\"events\":%zu,\"reps\":%d,\"median_s\":%.5f,\"min_s\":%.5f,\"events_per_s\":%.0f,"
        "\"final_levels\":%zu,\"checksum\":%lld}\n",
        name, ev.size(), reps, t[t.size() / 2], t[0], static_cast<double>(ev.size()) / t[t.size() / 2], depth,
        static_cast<long long>(check % 1000000007));
}

/// Book-only replay of the same decoded events through each container; checksums must agree.
int cmd_containers(const Args& a) {
    const auto ev = load(a);
    const int reps = std::stoi(get(a, "reps", "5"));
    time_book<MapBook>("ordered_map", ev, reps);
    time_book<VectorBook>("sorted_vector", ev, reps);
    time_book<TickArrayBook>("tick_array", ev, reps);
    return 0;
}

/// Decoded events through the feature engine only (no I/O).
int cmd_features(const Args& a) {
    const auto ev = load(a);
    const int reps = std::stoi(get(a, "reps", "5"));
    std::vector<double> t;
    std::size_t rows = 0;
    for (int r = 0; r < reps; ++r) {
        EngineConfig cfg;
        cfg.top_k = 0;
        FeatureEngine e(cfg);
        const auto t0 = Clock::now();
        for (const MarketEvent& x : ev) e.on_event(x);
        t.push_back(seconds(t0, Clock::now()));
        rows = e.table().rows();
    }
    std::ranges::sort(t);
    std::printf("{\"events\":%zu,\"rows\":%zu,\"reps\":%d,\"median_s\":%.5f,\"min_s\":%.5f,\"events_per_s\":%.0f}\n", ev.size(),
                rows, reps, t[t.size() / 2], t[0], static_cast<double>(ev.size()) / t[t.size() / 2]);
    return 0;
}

#ifdef MS_HAVE_ORT
std::vector<float> read_floats(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<float> v(static_cast<std::size_t>(f.tellg()) / sizeof(float));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    return v;
}

/// Runs a raw float32 input file (batch x context x features) through a model and writes float32 output.
int cmd_infer(const Args& a) {
    InferenceEngine eng(need(a, "model"), std::stoi(get(a, "threads", "1")));
    const auto x = read_floats(need(a, "input"));
    const auto& i = eng.info();
    const std::size_t per = static_cast<std::size_t>(i.context) * i.features.size();
    if (x.empty() || x.size() % per) throw std::runtime_error("input size is not a multiple of the model input");
    const std::size_t n = x.size() / per, on = static_cast<std::size_t>(i.targets * i.quantiles);
    const std::size_t batch = std::stoul(get(a, "batch", "64"));
    std::vector<float> y(n * on);
    for (std::size_t s = 0; s < n; s += batch) {
        const std::size_t b = std::min(batch, n - s);
        eng.run(std::span(x).subspan(s * per, b * per), b, std::span(y).subspan(s * on, b * on));
    }
    std::ofstream(need(a, "output"), std::ios::binary)
        .write(reinterpret_cast<const char*>(y.data()), static_cast<std::streamsize>(y.size() * sizeof(float)));
    std::printf("{\"model\":\"%s\",\"rows\":%zu}\n", i.version.c_str(), n);
    return 0;
}

/// Cold start, warm single-row latency distribution, and batched throughput.
int cmd_bench_infer(const Args& a) {
    const int threads = std::stoi(get(a, "threads", "1")), iters = std::stoi(get(a, "iters", "5000"));
    const auto t0 = Clock::now();
    InferenceEngine eng(need(a, "model"), threads);
    const double load_ms = 1e3 * seconds(t0, Clock::now());
    const auto& i = eng.info();
    const std::size_t per = static_cast<std::size_t>(i.context) * i.features.size(),
                      on = static_cast<std::size_t>(i.targets * i.quantiles);
    const auto x = read_floats(need(a, "input"));
    const std::size_t n = x.size() / per;
    if (n == 0) throw std::runtime_error("no input rows");
    std::vector<float> y(on);
    const auto once = [&](std::size_t k) {
        const auto s = Clock::now();
        eng.run(std::span(x).subspan((k % n) * per, per), 1, y);
        return 1e6 * seconds(s, Clock::now());
    };
    const double first_us = once(0);
    for (int k = 0; k < std::max(100, iters / 10); ++k) once(static_cast<std::size_t>(k));
    std::vector<double> us;
    us.reserve(static_cast<std::size_t>(iters));
    for (int k = 0; k < iters; ++k) us.push_back(once(static_cast<std::size_t>(k)));
    std::ranges::sort(us);
    const auto pct = [&](double p) {
        return us[std::min(us.size() - 1, static_cast<std::size_t>(p * static_cast<double>(us.size())))];
    };
    const std::size_t batch = std::min<std::size_t>(n, 256);
    std::vector<float> yb(batch * on);
    const auto s = Clock::now();
    int reps = 0;
    while (seconds(s, Clock::now()) < 1.0) {
        eng.run(std::span(x).first(batch * per), batch, yb);
        ++reps;
    }
    const double rows_s = static_cast<double>(batch) * reps / seconds(s, Clock::now());
    std::printf(
        "{\"model\":\"%s\",\"threads\":%d,\"iters\":%d,\"load_ms\":%.3f,\"first_us\":%.2f,\"p50_us\":%.2f,\"p95_us\":%.2f,"
        "\"p99_us\":%.2f,\"batch\":%zu,\"batched_rows_per_s\":%.0f,\"peak_rss_mb\":%.1f}\n",
        i.version.c_str(), threads, iters, load_ms, first_us, pct(0.5), pct(0.95), pct(0.99), batch, rows_s, peak_rss_mb());
    return 0;
}

/// Fully native event-to-forecast path: replay a session and predict every `stride` samples.
int cmd_forecast(const Args& a) {
    InferenceEngine eng(need(a, "model"));
    EngineConfig cfg;
    cfg.top_k = 0;
    FeatureEngine fe(cfg);
    eng.require_features(fe.feature_names(), kFeatureSchemaVersion);
    const auto L = static_cast<std::size_t>(eng.info().context), F = fe.feature_count(),
               stride = std::stoul(get(a, "stride", "5"));
    const auto on = static_cast<std::size_t>(eng.info().targets * eng.info().quantiles);
    std::ofstream out(need(a, "output"));
    out.precision(9);
    out << "ts";
    for (std::size_t i = 0; i < on; ++i) out << ",y" << i;
    out << '\n';
    std::vector<float> y(on);
    std::size_t row = 0, run = 0, preds = 0;
    const auto t0 = Clock::now();
    const auto drain = [&] {
        const SampleTable& t = fe.table();
        for (; row < t.rows(); ++row) {
            run = t.valid[row] ? run + 1 : 0;
            if (run < L || t.ts[row] / cfg.sample_us % static_cast<std::int64_t>(stride)) continue;
            eng.run(std::span(t.features).subspan((row + 1 - L) * F, L * F), 1, y);
            out << t.ts[row];
            for (float v : y) out << ',' << v;
            out << '\n';
            ++preds;
        }
    };
    replay(need(a, "book"), get(a, "trades", ""), {.max_events = std::stoull(get(a, "max-events", "0"))},
           [&](std::span<const MarketEvent> b) {
               for (const auto& e : b) fe.on_event(e);
               drain();
           });
    std::printf("{\"model\":\"%s\",\"predictions\":%zu,\"events\":%llu,\"seconds\":%.3f}\n", eng.info().version.c_str(), preds,
                static_cast<unsigned long long>(fe.stats().events), seconds(t0, Clock::now()));
    return 0;
}
#endif

constexpr const char* kUsage =
    "usage: marketshift <command> [--key value ...]\n"
    "  replay       --book F [--trades F] [--threads 1|2] [--max-events N] [--speed X] [--top-k K]\n"
    "  containers   --book F [--max-events N] [--reps R]\n"
    "  features     --book F [--trades F] [--max-events N] [--reps R]\n"
    "  infer        --model F --input F.f32 --output F.f32 [--threads T] [--batch B]\n"
    "  bench-infer  --model F --input F.f32 [--threads T] [--iters N]\n"
    "  forecast     --model F --book F [--trades F] --output F.csv [--stride S] [--max-events N]\n";

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::fputs(kUsage, stderr);
            return 2;
        }
        const std::string cmd = argv[1];
        Args a;
        for (int i = 2; i < argc; i += 2) {
            if (std::strncmp(argv[i], "--", 2) != 0 || i + 1 >= argc)
                throw std::invalid_argument(std::string("bad argument ") + argv[i]);
            a[argv[i] + 2] = argv[i + 1];
        }
        if (cmd == "replay") return cmd_replay(a);
        if (cmd == "containers") return cmd_containers(a);
        if (cmd == "features") return cmd_features(a);
#ifdef MS_HAVE_ORT
        if (cmd == "infer") return cmd_infer(a);
        if (cmd == "bench-infer") return cmd_bench_infer(a);
        if (cmd == "forecast") return cmd_forecast(a);
#endif
        std::fputs(kUsage, stderr);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
