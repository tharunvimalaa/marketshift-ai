#include <gtest/gtest.h>

#include "helpers.hpp"
#include "marketshift/liquidity_cost.hpp"

using namespace ms_test;

template <class B>
class BookTest : public testing::Test {};
using Books = testing::Types<MapBook, VectorBook, TickArrayBook>;
TYPED_TEST_SUITE(BookTest, Books);

template <class B>
void seed(B& b) {
    for (int i = 1; i <= 3; ++i) {
        b.apply(snap(1, Side::Bid, 100.0 - i, i));
        b.apply(snap(1, Side::Ask, 100.0 + i, i));
    }
    b.end_snapshot();
}

TYPED_TEST(BookTest, SnapshotThenUpdates) {
    TypeParam b;
    EXPECT_FALSE(b.apply(upd(0, Side::Bid, 50, 1)));  // unknown base state
    EXPECT_EQ(b.status(), BookStatus::Uninitialised);
    seed(b);
    ASSERT_TRUE(b.valid());
    EXPECT_EQ(b.best_bid(), (Level{to_atoms(99), to_atoms(1)}));
    EXPECT_EQ(b.best_ask(), (Level{to_atoms(101), to_atoms(1)}));
    EXPECT_DOUBLE_EQ(b.mid(), 100.0);
    b.apply(upd(2, Side::Bid, 99, 0));  // delete best
    EXPECT_EQ(b.best_bid().price, to_atoms(98));
    b.apply(upd(3, Side::Bid, 99.5, 4));  // new best
    b.apply(upd(3, Side::Bid, 99.5, 5));  // replace size
    EXPECT_EQ(b.best_bid(), (Level{to_atoms(99.5), to_atoms(5)}));
    b.apply(upd(4, Side::Ask, 77, 0));  // deleting an absent level is a no-op
    EXPECT_EQ(b.asks().size(), 3u);
}

TYPED_TEST(BookTest, SnapshotRunReplacesBook) {
    TypeParam b;
    seed(b);
    b.apply(snap(5, Side::Bid, 10, 1));
    EXPECT_EQ(b.status(), BookStatus::InSnapshot);
    b.apply(snap(5, Side::Ask, 12, 1));
    b.apply(upd(6, Side::Ask, 13, 1));
    ASSERT_TRUE(b.valid());
    EXPECT_EQ(b.bids().size(), 1u);
    EXPECT_EQ(b.asks().size(), 2u);
}

TYPED_TEST(BookTest, CrossedOneSidedAndInvalid) {
    TypeParam b;
    seed(b);
    b.apply(upd(2, Side::Bid, 101, 1));
    EXPECT_EQ(b.status(), BookStatus::Crossed);
    b.apply(upd(3, Side::Bid, 101, 0));
    EXPECT_TRUE(b.valid());
    for (int i = 1; i <= 3; ++i) b.apply(upd(4, Side::Ask, 100.0 + i, 0));
    EXPECT_EQ(b.status(), BookStatus::OneSided);
    MarketEvent bad = upd(5, Side::Ask, 101, 1);
    bad.qty = -1;
    EXPECT_FALSE(b.apply(bad));
    bad.qty = 1;
    bad.price = 0;
    EXPECT_FALSE(b.apply(bad));
    b.invalidate();
    EXPECT_EQ(b.status(), BookStatus::Uninitialised);
}

TYPED_TEST(BookTest, DepthIsOrderedFromTheTouch) {
    TypeParam b;
    for (const auto& e : random_stream(5000, 3)) b.apply(e);
    std::vector<Level> l(50);
    ASSERT_EQ(b.top_k(Side::Bid, l), 50u);
    for (std::size_t i = 1; i < l.size(); ++i) EXPECT_GT(l[i - 1].price, l[i].price);
    ASSERT_EQ(b.top_k(Side::Ask, l), 50u);
    for (std::size_t i = 1; i < l.size(); ++i) EXPECT_LT(l[i - 1].price, l[i].price);
}

TYPED_TEST(BookTest, VisibleVwapCostAndInsufficientDepth) {
    TypeParam b;
    seed(b);  // asks 1@101 2@102 3@103; bids 1@99 2@98 3@97
    const WalkResult w = walk_book(b, Side::Bid, to_atoms(2));
    EXPECT_TRUE(w.complete());
    EXPECT_EQ(w.levels, 2);
    EXPECT_DOUBLE_EQ(w.vwap(), 101.5);
    EXPECT_NEAR(liquidity_cost_bps(b, Side::Bid, to_atoms(2)), 150.0, 1e-9);
    EXPECT_NEAR(liquidity_cost_bps(b, Side::Ask, to_atoms(2)), 150.0, 1e-9);
    EXPECT_TRUE(std::isnan(liquidity_cost_bps(b, Side::Bid, to_atoms(6.5))));
    EXPECT_EQ(walk_book(b, Side::Bid, to_atoms(6.5)).filled, to_atoms(6));
    EXPECT_EQ(walk_book(b, Side::Bid, to_atoms(10), 0.5).filled, to_atoms(3));
    EXPECT_TRUE(std::isnan(liquidity_cost_bps(b, Side::Bid, 0)));
}

// Every container must agree with the map after every event, including far levels and re-centring.
TEST(BookDifferential, ContainersAgreeOnRandomStreams) {
    for (unsigned seed_ = 0; seed_ < 5; ++seed_) {
        MapBook m;
        VectorBook v;
        TickArrayBook t;
        std::size_t i = 0;
        for (const auto& e : random_stream(20'000, seed_)) {
            m.apply(e);
            v.apply(e);
            t.apply(e);
            ASSERT_EQ(m.status(), v.status());
            ASSERT_EQ(m.status(), t.status());
            if (!m.bids().empty()) {
                ASSERT_EQ(m.best_bid(), v.best_bid());
                ASSERT_EQ(m.best_bid(), t.best_bid());
            }
            if (!m.asks().empty()) {
                ASSERT_EQ(m.best_ask(), v.best_ask());
                ASSERT_EQ(m.best_ask(), t.best_ask());
            }
            if (++i % 500 == 0) {
                for (Side s : {Side::Bid, Side::Ask}) {
                    std::vector<Level> a(5000), b(5000), c(5000);
                    a.resize(m.top_k(s, a));
                    b.resize(v.top_k(s, b));
                    c.resize(t.top_k(s, c));
                    ASSERT_EQ(a, b);
                    ASSERT_EQ(a, c);
                }
            }
        }
    }
}
