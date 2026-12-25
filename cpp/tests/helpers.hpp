#pragma once
#include <zlib.h>

#include <unistd.h>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "marketshift/order_book.hpp"

namespace ms_test {
using namespace marketshift;

inline MarketEvent ev(TimestampUs t, EventType type, Side s, double p, double q) {
    MarketEvent e;
    e.exchange_ts = e.local_ts = t;
    e.type = type;
    e.side = s;
    e.price = to_atoms(p);
    e.qty = to_atoms(q);
    return e;
}
inline MarketEvent snap(TimestampUs t, Side s, double p, double q) { return ev(t, EventType::Snapshot, s, p, q); }
inline MarketEvent upd(TimestampUs t, Side s, double p, double q) { return ev(t, EventType::Update, s, p, q); }

/// Random but uncrossed update stream around a drifting mid; includes deletes and one mid-stream snapshot.
inline std::vector<MarketEvent> random_stream(std::size_t n, unsigned seed) {
    std::mt19937_64 g(seed);
    std::vector<MarketEvent> out;
    std::int64_t mid = 1'000'000;  // cents
    TimestampUs t = 1'700'000'000'000'000;
    const auto snapshot = [&] {
        for (int i = 1; i <= 200; ++i) {
            out.push_back(snap(t, Side::Bid, static_cast<double>(mid - i) / 100, 1.0 + i % 7));
            out.push_back(snap(t, Side::Ask, static_cast<double>(mid + i) / 100, 1.0 + i % 5));
        }
    };
    snapshot();
    for (std::size_t i = 0; i < n; ++i) {
        t += static_cast<TimestampUs>(g() % 2000);
        if (i == n / 2) {
            mid += 90'000;
            snapshot();
        }
        const Side s = g() % 2 ? Side::Bid : Side::Ask;
        const auto far = static_cast<std::int64_t>(g() % 50 == 0 ? g() % 900'000 : g() % 300);
        const std::int64_t px = s == Side::Bid ? mid - 1 - far : mid + 1 + far;
        out.push_back(upd(t, s, static_cast<double>(px) / 100, g() % 3 == 0 ? 0.0 : static_cast<double>(g() % 100'000) / 1e4));
    }
    return out;
}

struct TempFile {
    std::filesystem::path path;
    explicit TempFile(const std::string& text, const std::string& name) {
        path = std::filesystem::temp_directory_path() / ("ms_" + std::to_string(getpid()) + "_" + name);
        gzFile f = gzopen(path.c_str(), "wb");
        gzwrite(f, text.data(), static_cast<unsigned>(text.size()));
        gzclose(f);
    }
    ~TempFile() { std::filesystem::remove(path); }
};

inline const std::string kBookHeader = "exchange,symbol,timestamp,local_timestamp,is_snapshot,side,price,amount\n";
inline const std::string kTradeHeader = "exchange,symbol,timestamp,local_timestamp,id,side,price,amount\n";

inline std::string to_csv(const std::vector<MarketEvent>& v) {
    std::string s = kBookHeader;
    for (const auto& e : v)
        s += "x,Y," + std::to_string(e.exchange_ts) + "," + std::to_string(e.local_ts) + "," +
             (e.type == EventType::Snapshot ? "true" : "false") + "," + (e.side == Side::Bid ? "bid" : "ask") + "," +
             std::to_string(from_atoms(e.price)) + "," + std::to_string(from_atoms(e.qty)) + "\n";
    return s;
}
}  // namespace ms_test
