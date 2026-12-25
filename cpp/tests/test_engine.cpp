#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <thread>

#include "helpers.hpp"
#include "marketshift/bounded_queue.hpp"
#include "marketshift/replay_engine.hpp"

using namespace ms_test;

TEST(Parse, ExactDecimals) {
    std::int64_t v = 0;
    ASSERT_TRUE(parse_atoms("61168.62", v));
    EXPECT_EQ(v, 6'116'862'000'000);
    ASSERT_TRUE(parse_atoms("0", v));
    EXPECT_EQ(v, 0);
    ASSERT_TRUE(parse_atoms("0.00000001", v));
    EXPECT_EQ(v, 1);
    ASSERT_TRUE(parse_atoms("0.000000015", v));
    EXPECT_EQ(v, 2);
    ASSERT_TRUE(parse_atoms("1e-7", v));
    EXPECT_EQ(v, 10);
    for (const char* bad : {"", "-1", ".", "1.2.3", "abc", "nan", "99999999999999999"})
        EXPECT_FALSE(parse_atoms(bad, v)) << bad;
}

// The file spans several read buffers, so rows are split at arbitrary points, and some rows need the strict parser.
TEST(Parse, EveryRowSurvivesBufferBoundariesAndOddFormats) {
    const auto want = random_stream(250'000, 21);
    std::string text = kBookHeader;
    std::size_t i = 0, bad = 0;
    for (const auto& e : want) {
        const std::string body = std::to_string(from_atoms(e.price)) + "," + std::to_string(from_atoms(e.qty));
        const std::string head = "x,Y," + std::to_string(e.exchange_ts) + "," + std::to_string(e.local_ts) + "," +
                                 (e.type == EventType::Snapshot ? "true" : "false") + "," +
                                 (e.side == Side::Bid ? "bid" : "ask") + ",";
        text += head + body + (i % 7 == 0 ? "\r\n" : "\n");
        if (++i % 1000 == 0) {
            text += i % 2000 ? "x,Y,1,2,maybe,bid,1,1\n" : head + "12.5.1,3\n";
            ++bad;
        }
    }
    ASSERT_GT(text.size(), std::size_t{10} << 20);
    const TempFile f(text, "bounds.csv.gz");
    TardisCsvReader r(f.path, TardisCsvReader::Kind::Book);
    std::vector<MarketEvent> got;
    while (r.read(got, 4096)) {}
    ASSERT_EQ(got.size(), want.size());
    EXPECT_EQ(r.rejected(), bad);
    for (std::size_t k = 0; k < want.size(); ++k) {
        ASSERT_EQ(got[k].local_ts, want[k].local_ts);
        ASSERT_EQ(got[k].price, want[k].price);
        ASSERT_EQ(got[k].qty, to_atoms(std::stod(std::to_string(from_atoms(want[k].qty)))));
        ASSERT_EQ(got[k].side, want[k].side);
        ASSERT_EQ(got[k].type, want[k].type);
    }
}

TEST(Parse, OversizedNumbersAreRejectedNotWrapped) {
    std::string text = kBookHeader;
    text += "x,Y,1,2,false,bid,1.5,1\n";
    for (const char* n : {"9999999999999999999", "92233720369", "123456789012345678901234"})
        text += std::string("x,Y,1,2,false,bid,") + n + ",1\n" + "x,Y,1,2,false,bid,1," + n + "\n";
    const TempFile f(text, "big.csv.gz");
    TardisCsvReader r(f.path, TardisCsvReader::Kind::Book);
    std::vector<MarketEvent> got;
    while (r.read(got, 16)) {}
    EXPECT_EQ(got.size(), 1u);
    EXPECT_EQ(r.rejected(), 6u);
}

TEST(Rolling, MatchesDirectComputationUnderScaleChanges) {
    std::mt19937_64 g(1);
    std::normal_distribution<double> z;
    RollingStats r(60);
    std::vector<double> all;
    for (int i = 0; i < 20'000; ++i) {
        const double x = z(g) * (i % 5000 < 100 ? 1e6 : 1e-3);
        r.push(x);
        all.push_back(x);
        const std::size_t n = std::min<std::size_t>(60, all.size());
        double m = 0, v = 0;
        for (std::size_t k = all.size() - n; k < all.size(); ++k) m += all[k];
        m /= static_cast<double>(n);
        for (std::size_t k = all.size() - n; k < all.size(); ++k) v += (all[k] - m) * (all[k] - m);
        v /= static_cast<double>(n);
        if (i % 5000 > 300 && i % 5000 < 4900) {
            ASSERT_NEAR(r.mean(), m, 1e-9 + 1e-9 * std::abs(m));
            ASSERT_NEAR(r.variance(), v, 1e-9 + 1e-6 * v);
        }
    }
}

TEST(Rolling, RingBufferWraps) {
    RingBuffer<int> b(3);
    for (int i = 0; i < 5; ++i) b.push(i);
    EXPECT_TRUE(b.full());
    EXPECT_EQ(b.back(0), 4);
    EXPECT_EQ(b.back(2), 2);
}

EngineConfig small() {
    EngineConfig c;
    c.notionals = {500, 5000};
    c.horizons = {1, 3};
    c.top_k = 5;
    return c;
}
constexpr TimestampUs S = 1'000'000;
constexpr TimestampUs T0 = 1'700'000'000 * S;

TEST(Features, RowContainsExactlyEventsUpToItsTimestamp) {
    FeatureEngine e(small());
    e.on_event(snap(T0 + 1, Side::Bid, 99, 10));
    e.on_event(snap(T0 + 1, Side::Ask, 101, 10));
    e.on_event(upd(T0 + 2, Side::Ask, 102, 10));
    e.on_event(upd(T0 + S, Side::Bid, 100, 10));        // exactly on the grid: included in row T0+S
    e.on_event(upd(T0 + S + 1, Side::Bid, 100.5, 10));  // one microsecond later: excluded
    ASSERT_EQ(e.table().rows(), 1u);
    EXPECT_EQ(e.table().ts[0], T0 + S);
    EXPECT_DOUBLE_EQ(e.table().mid[0], 100.5);
    e.advance_to(T0 + 2 * S);
    EXPECT_DOUBLE_EQ(e.table().mid[1], 100.75);
}

double feature(FeatureEngine& e, std::size_t row, const std::string& name) {
    const auto& n = e.feature_names();
    const auto it = std::ranges::find(n, name);
    if (it == n.end()) throw std::runtime_error("no feature " + name);
    return static_cast<double>(e.table().features[row * n.size() + static_cast<std::size_t>(it - n.begin())]);
}

TEST(Features, OrderFlowAndTradeFlowSigns) {
    FeatureEngine e(small());
    e.on_event(snap(T0 + 1, Side::Bid, 99, 10));
    e.on_event(snap(T0 + 1, Side::Ask, 101, 10));
    e.on_event(upd(T0 + 1, Side::Bid, 50, 1));                    // an update ends the snapshot
    e.on_event(upd(T0 + 2, Side::Ask, 101, 25));                  // more supply at the same price: selling pressure
    e.on_event(ev(T0 + 3, EventType::Trade, Side::Bid, 101, 1));  // the taker buys
    e.advance_to(T0 + S);
    EXPECT_LT(feature(e, 0, "ofi_1"), 0);
    EXPECT_GT(feature(e, 0, "flow_1"), 0);
    e.on_event(upd(T0 + S + 1, Side::Bid, 99, 30));  // more demand
    e.on_event(ev(T0 + S + 2, EventType::Trade, Side::Ask, 99, 1));
    e.advance_to(T0 + 2 * S);
    EXPECT_GT(feature(e, 1, "ofi_1"), 0);
    EXPECT_LT(feature(e, 1, "flow_1"), 0);
}

TEST(Features, DepthBandsAreMeasuredFromTheMidpoint) {
    FeatureEngine e(small());
    for (const auto& [d, q] : {std::pair{0.5, 1.0}, {9.8, 2.0}, {10.2, 4.0}}) {  // distance in bps from a mid of 10,000
        e.on_event(snap(T0 + 1, Side::Bid, 10'000 - d, q));
        e.on_event(snap(T0 + 1, Side::Ask, 10'000 + d, q));
    }
    e.on_event(upd(T0 + 1, Side::Bid, 50, 1));  // an update ends the snapshot
    e.advance_to(T0 + S);
    EXPECT_NEAR(feature(e, 0, "log_usd_ask_10bps"), std::log1p(10'000.5 + 2 * 10'009.8), 1e-5);
    EXPECT_NEAR(feature(e, 0, "log_usd_bid_10bps"), std::log1p(9'999.5 + 2 * 9'990.2), 1e-5);
}

TEST(Features, MaturedLabelDoesNotResizeTheOrderWhenTheMidMoves) {
    FeatureEngine e(small());
    e.on_event(snap(T0 + 1, Side::Bid, 99, 100));
    e.on_event(snap(T0 + 1, Side::Ask, 101, 100));
    e.on_event(upd(T0 + 1, Side::Bid, 50, 1));  // an update ends the snapshot
    e.advance_to(T0 + S);                       // mid 100: the 500 USD order is 5 units
    e.on_event(upd(T0 + S + 1, Side::Ask, 101, 0));
    e.on_event(upd(T0 + S + 1, Side::Bid, 100, 100));
    e.on_event(upd(T0 + S + 1, Side::Ask, 120, 4.8));
    e.on_event(upd(T0 + S + 1, Side::Ask, 130, 100));
    e.advance_to(T0 + 2 * S);  // mid 110; at this mid 500 USD would be 4.55 units and fill at 120
    const double vwap = (4.8 * 120 + 0.2 * 130) / 5;
    EXPECT_NEAR(e.table().matured[1 * e.table().matured.size() / e.table().rows()], 1e4 * (vwap - 110) / 110, 1e-6);
}

TEST(Features, MaturedLabelUsesDecisionTimeQuantity) {
    FeatureEngine e(small());
    e.on_event(snap(T0 + 1, Side::Bid, 99, 1));
    e.on_event(snap(T0 + 1, Side::Ask, 101, 1));
    e.on_event(upd(T0 + 2, Side::Ask, 111, 100));
    e.advance_to(T0 + S);  // mid 100, q = 500/100 = 5
    e.on_event(upd(T0 + S + 5, Side::Bid, 109, 1));
    e.on_event(upd(T0 + S + 6, Side::Ask, 101, 0));
    e.advance_to(T0 + 2 * S);  // mid 110
    const auto& t = e.table();
    // buy 5 @ 111 against mid 110; label column [h=1][Q=500][buy]
    EXPECT_NEAR(t.matured[1 * 8 + 0], 1e4 * (111.0 - 110.0) / 110.0, 1e-9);
    EXPECT_TRUE(std::isnan(t.matured[0]));          // nothing matured at the first row
    EXPECT_TRUE(std::isnan(t.matured[1 * 8 + 1]));  // selling 5 exceeds the 2 bid units recorded
}

TEST(Features, StaleBookIsInvalidAndLongOutageResetsWindows) {
    FeatureEngine e(small());
    e.on_event(snap(T0 + 1, Side::Bid, 99, 1));
    e.on_event(snap(T0 + 1, Side::Ask, 101, 1));
    e.on_event(upd(T0 + 2, Side::Ask, 102, 1));
    e.advance_to(T0 + 40 * S);
    EXPECT_EQ(e.table().valid[5], 1);
    EXPECT_EQ(e.table().valid[20], 0);
    EXPECT_TRUE(std::isnan(e.table().features[20 * e.feature_count()]));
    EXPECT_EQ(e.stats().window_resets, 1u);
}

TEST(Features, FutureEventsNeverChangeEarlierRows) {
    auto a = random_stream(30'000, 11);
    auto b = a;
    for (std::size_t i = b.size() / 2; i < b.size(); ++i) b[i].qty = b[i].qty * 3 + 1;
    const TimestampUs cut = a[a.size() / 2].local_ts;
    FeatureEngine x(small()), y(small());
    for (const auto& e : a) x.on_event(e);
    for (const auto& e : b) y.on_event(e);
    std::size_t rows = 0;
    while (rows < x.table().rows() && x.table().ts[rows] < cut) ++rows;
    ASSERT_GT(rows, 5u);
    const std::size_t n = rows * x.feature_count();
    EXPECT_EQ(0, std::memcmp(x.table().features.data(), y.table().features.data(), n * sizeof(float)));
    EXPECT_NE(0, std::memcmp(x.table().features.data(), y.table().features.data(), x.table().features.size() * sizeof(float)));
}

TEST(Replay, ThreadedAndSerialOutputsAreIdenticalAndRepeatable) {
    const TempFile f(to_csv(random_stream(60'000, 5)), "book.csv.gz");
    const auto run = [&](bool threaded, std::size_t batch) {
        return process_session(f.path, "", small(), {.threaded = threaded, .batch = batch, .queue_batches = 2});
    };
    const auto a = run(false, 1000), b = run(true, 777), c = run(true, 1 << 16);
    ASSERT_GT(a.table.rows(), 20u);
    ASSERT_EQ(a.table.features.size(), b.table.features.size());
    const std::size_t n = a.table.features.size() * sizeof(float);
    EXPECT_EQ(0, std::memcmp(a.table.features.data(), b.table.features.data(), n));
    EXPECT_EQ(0, std::memcmp(a.table.features.data(), c.table.features.data(), n));
    EXPECT_EQ(a.stats.events, b.stats.events);
}

TEST(Replay, MergesTradesByReceiptTimeAndCountsRejects) {
    const TempFile book(kBookHeader + "x,Y,1,10,true,bid,99,1\nx,Y,1,10,true,ask,101,1\nx,Y,2,30,false,ask,101,2\ngarbage\n",
                        "b.csv.gz");
    const TempFile trades(kTradeHeader + "x,Y,5,10,1,buy,101,1\nx,Y,5,20,2,sell,99,1\nx,Y,5,40,3,buy,101,1", "t.csv.gz");
    std::vector<TimestampUs> ts;
    std::vector<EventType> ty;
    const auto rejected = replay(book.path, trades.path, {}, [&](std::span<const MarketEvent> v) {
        for (const auto& e : v) {
            ts.push_back(e.local_ts);
            ty.push_back(e.type);
        }
    });
    EXPECT_EQ(rejected, 1u);
    EXPECT_EQ(ts, (std::vector<TimestampUs>{10, 10, 10, 20, 30, 40}));
    EXPECT_EQ(ty[2], EventType::Trade);
}

TEST(Replay, ErrorsPropagateFromBothSides) {
    EXPECT_THROW(process_session("/nonexistent", "", small()), std::runtime_error);
    const TempFile bad("a,b,c\n", "bad.csv.gz");
    EXPECT_THROW(process_session(bad.path, "", small()), std::runtime_error);
    const TempFile f(to_csv(random_stream(5000, 5)), "ok.csv.gz");
    EXPECT_THROW(replay(f.path, "", {.batch = 10, .queue_batches = 1},
                        [](std::span<const MarketEvent>) { throw std::logic_error("consumer"); }),
                 std::logic_error);
}

TEST(Queue, BackpressureAndDrain) {
    BoundedQueue<int> q(4);
    std::atomic<int> pushed{0};
    std::thread p([&] {
        for (int i = 0; i < 10'000; ++i) {
            q.push(i);
            ++pushed;
        }
        q.close();
    });
    int expect = 0;
    while (auto v = q.pop()) {
        ASSERT_EQ(*v, expect++);
        ASSERT_LE(pushed.load(), expect + 5);
    }
    p.join();
    EXPECT_EQ(expect, 10'000);
    EXPECT_FALSE(q.push(1));
}
