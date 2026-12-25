#pragma once
// L2 book reconstruction over interchangeable side containers. All containers expose the same interface so
// they can be differentially tested against each other and benchmarked on the same events.
#include <algorithm>
#include <bit>
#include <cstddef>
#include <functional>
#include <map>
#include <span>
#include <vector>

#include "marketshift/market_event.hpp"

namespace marketshift {

struct Level {
    Price price{};
    Qty qty{};
    friend bool operator==(const Level&, const Level&) = default;
};

/// Reference container: obviously correct, O(log n), one node allocation per level.
template <Side S>
class MapSide {
    using Cmp = std::conditional_t<S == Side::Bid, std::greater<Price>, std::less<Price>>;
    std::map<Price, Qty, Cmp> levels_;

public:
    void set(Price p, Qty q) {
        if (q <= 0) levels_.erase(p);
        else levels_.insert_or_assign(p, q);
    }
    void clear() noexcept { levels_.clear(); }
    [[nodiscard]] bool empty() const noexcept { return levels_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return levels_.size(); }
    [[nodiscard]] Level best() const { return {levels_.begin()->first, levels_.begin()->second}; }
    /// Visit levels from best outwards until `f` returns false.
    template <class F>
    void walk(F&& f) const {
        for (const auto& [p, q] : levels_)
            if (!f(Level{p, q})) return;
    }
};

/// Sorted contiguous storage with the best level at the BACK: most activity is near the touch, so inserts and
/// erases shift few elements. Prices and sizes are separate arrays so searches touch only price cache lines.
template <Side S>
class VectorSide {
    std::vector<Price> px_;
    std::vector<Qty> qty_;

    static constexpr bool worse(Price a, Price b) noexcept { return S == Side::Bid ? a < b : a > b; }

    [[nodiscard]] std::size_t lower_bound(Price p) const noexcept {
        // Gallop from the touch, then binary search inside the bracket.
        std::size_t hi = px_.size(), step = 8;
        while (hi > 0) {
            const std::size_t lo = hi > step ? hi - step : 0;
            if (worse(px_[lo], p) || lo == 0) {
                const auto first = px_.begin() + static_cast<std::ptrdiff_t>(lo);
                const auto last = px_.begin() + static_cast<std::ptrdiff_t>(hi);
                return static_cast<std::size_t>(std::lower_bound(first, last, p, worse) - px_.begin());
            }
            hi = lo + 1;  // px_[lo] is not worse than p, so the answer is at or before lo
            step *= 4;
        }
        return 0;
    }

public:
    VectorSide() {
        px_.reserve(1 << 15);
        qty_.reserve(1 << 15);
    }
    void set(Price p, Qty q) {
        const std::size_t i = lower_bound(p);
        const auto at = static_cast<std::ptrdiff_t>(i);
        const bool found = i < px_.size() && px_[i] == p;
        if (q <= 0) {
            if (found) {
                px_.erase(px_.begin() + at);
                qty_.erase(qty_.begin() + at);
            }
        } else if (found) {
            qty_[i] = q;
        } else {
            px_.insert(px_.begin() + at, p);
            qty_.insert(qty_.begin() + at, q);
        }
    }
    void clear() noexcept {
        px_.clear();
        qty_.clear();
    }
    [[nodiscard]] bool empty() const noexcept { return px_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return px_.size(); }
    [[nodiscard]] Level best() const noexcept { return {px_.back(), qty_.back()}; }
    template <class F>
    void walk(F&& f) const {
        for (std::size_t i = px_.size(); i-- > 0;)
            if (!f(Level{px_[i], qty_[i]})) return;
    }
};

/// Tick-indexed window around the touch with an occupancy bitmap; far or off-grid prices live in a map.
/// O(1) updates inside the window; re-centres when the best level leaves it.
template <Side S>
class TickArraySide {
    static constexpr std::size_t kTicks = std::size_t{1} << 16;
    static constexpr std::size_t kWords = kTicks / 64;
    Price tick_;
    Price base_{0};  // price of slot 0
    bool anchored_{false};
    std::vector<Qty> slot_ = std::vector<Qty>(kTicks, 0);
    std::vector<std::uint64_t> bits_ = std::vector<std::uint64_t>(kWords, 0);
    std::size_t in_window_{0};
    std::ptrdiff_t best_{-1};  // slot of the best in-window level
    MapSide<S> far_;

    static constexpr bool better(Price a, Price b) noexcept { return S == Side::Bid ? a > b : a < b; }
    [[nodiscard]] std::ptrdiff_t index(Price p) const noexcept {
        const Price d = p - base_;
        if (!anchored_ || d < 0 || d % tick_ != 0 || d / tick_ >= static_cast<Price>(kTicks)) return -1;
        return static_cast<std::ptrdiff_t>(d / tick_);
    }
    /// Next occupied slot at or beyond `i`, moving away from the touch; -1 if none.
    [[nodiscard]] std::ptrdiff_t scan(std::ptrdiff_t i) const noexcept {
        if (i < 0 || i >= static_cast<std::ptrdiff_t>(kTicks)) return -1;
        auto w = static_cast<std::ptrdiff_t>(i / 64);
        const auto b = static_cast<unsigned>(i % 64);
        if constexpr (S == Side::Bid) {
            std::uint64_t m = bits_[static_cast<std::size_t>(w)] & (~std::uint64_t{0} >> (63 - b));
            while (!m) {
                if (--w < 0) return -1;
                m = bits_[static_cast<std::size_t>(w)];
            }
            return w * 64 + 63 - std::countl_zero(m);
        } else {
            std::uint64_t m = bits_[static_cast<std::size_t>(w)] & (~std::uint64_t{0} << b);
            while (!m) {
                if (++w >= static_cast<std::ptrdiff_t>(kWords)) return -1;
                m = bits_[static_cast<std::size_t>(w)];
            }
            return w * 64 + std::countr_zero(m);
        }
    }
    void anchor(Price p) {
        std::vector<Level> keep;
        keep.reserve(in_window_ + far_.size());
        walk([&](Level l) {
            keep.push_back(l);
            return true;
        });
        std::fill(slot_.begin(), slot_.end(), 0);
        std::fill(bits_.begin(), bits_.end(), 0);
        far_.clear();
        in_window_ = 0;
        best_ = -1;
        base_ = p - tick_ * static_cast<Price>(kTicks / 2);
        anchored_ = true;
        for (const Level& l : keep) put(l.price, l.qty);
    }
    void put(Price p, Qty q) {
        const std::ptrdiff_t i = index(p);
        if (i < 0) {
            far_.set(p, q);
            return;
        }
        const auto u = static_cast<std::size_t>(i);
        const bool had = slot_[u] > 0;
        if (q > 0) {
            slot_[u] = q;
            if (!had) {
                bits_[u / 64] |= std::uint64_t{1} << (u % 64);
                ++in_window_;
            }
            if (best_ < 0 || (S == Side::Bid ? i > best_ : i < best_)) best_ = i;
        } else if (had) {
            slot_[u] = 0;
            bits_[u / 64] &= ~(std::uint64_t{1} << (u % 64));
            --in_window_;
            if (i == best_) best_ = scan(i);
        }
    }
    [[nodiscard]] Level at(std::ptrdiff_t i) const noexcept {
        return {base_ + tick_ * static_cast<Price>(i), slot_[static_cast<std::size_t>(i)]};
    }

public:
    explicit TickArraySide(Price tick = kScale / 100) : tick_(tick) {}
    void set(Price p, Qty q) {
        if (!anchored_ && q > 0) anchor(p);
        // A new best outside the window, or an exhausted window, forces a re-centre.
        const bool outside = index(p) < 0;
        const bool new_best = q > 0 && (empty() || better(p, best().price));
        put(p, q);
        if (outside && new_best && (p - base_) % tick_ == 0) anchor(p);
        else if (in_window_ == 0 && !far_.empty() && (far_.best().price - base_) % tick_ == 0) anchor(far_.best().price);
    }
    void clear() {
        std::fill(slot_.begin(), slot_.end(), 0);
        std::fill(bits_.begin(), bits_.end(), 0);
        far_.clear();
        in_window_ = 0;
        best_ = -1;
        anchored_ = false;
    }
    [[nodiscard]] bool empty() const noexcept { return in_window_ == 0 && far_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return in_window_ + far_.size(); }
    [[nodiscard]] Level best() const {
        if (best_ < 0) return far_.best();
        const Level l = at(best_);
        return !far_.empty() && better(far_.best().price, l.price) ? far_.best() : l;
    }
    template <class F>
    void walk(F&& f) const {
        // Merge the window with far levels in price order.
        std::ptrdiff_t i = best_;
        bool go = true;
        const auto window_until = [&](const Level* limit) {
            while (go && i >= 0) {
                const Level l = at(i);
                if (limit && better(limit->price, l.price)) return;
                go = f(l);
                i = scan(S == Side::Bid ? i - 1 : i + 1);
            }
        };
        far_.walk([&](Level l) {
            window_until(&l);
            if (go) go = f(l);
            return go;
        });
        window_until(nullptr);
    }
};

enum class BookStatus : std::uint8_t { Uninitialised, InSnapshot, Valid, Crossed, OneSided };

template <class BidSide, class AskSide>
class BasicOrderBook {
    BidSide bids_;
    AskSide asks_;
    bool initialised_{false};
    bool in_snapshot_{false};

public:
    /// Applies one book event. A snapshot run replaces the whole book; updates before the first snapshot are
    /// dropped because the levels they modify are unknown. Returns false if the event was not applied.
    bool apply(const MarketEvent& e) {
        if (e.type == EventType::Trade || e.price <= 0 || e.qty < 0) return false;
        if (e.type == EventType::Snapshot) {
            if (!in_snapshot_) {
                bids_.clear();
                asks_.clear();
                in_snapshot_ = true;
                initialised_ = true;
            }
        } else {
            if (!initialised_) return false;
            in_snapshot_ = false;
        }
        if (e.side == Side::Bid) bids_.set(e.price, e.qty);
        else asks_.set(e.price, e.qty);
        return true;
    }
    /// Marks a snapshot run as finished (used by feeds that deliver a snapshot as one message).
    void end_snapshot() noexcept { in_snapshot_ = false; }
    void invalidate() {
        bids_.clear();
        asks_.clear();
        initialised_ = false;
        in_snapshot_ = false;
    }

    [[nodiscard]] BookStatus status() const {
        if (!initialised_) return BookStatus::Uninitialised;
        if (in_snapshot_) return BookStatus::InSnapshot;
        if (bids_.empty() || asks_.empty()) return BookStatus::OneSided;
        return bids_.best().price >= asks_.best().price ? BookStatus::Crossed : BookStatus::Valid;
    }
    [[nodiscard]] bool valid() const { return status() == BookStatus::Valid; }
    [[nodiscard]] const BidSide& bids() const noexcept { return bids_; }
    [[nodiscard]] const AskSide& asks() const noexcept { return asks_; }
    [[nodiscard]] Level best_bid() const { return bids_.best(); }
    [[nodiscard]] Level best_ask() const { return asks_.best(); }
    [[nodiscard]] double mid() const { return 0.5 * (from_atoms(bids_.best().price) + from_atoms(asks_.best().price)); }
    /// Copies up to out.size() best levels; returns the number written.
    std::size_t top_k(Side s, std::span<Level> out) const {
        std::size_t n = 0;
        if (out.empty()) return 0;
        const auto take = [&](Level l) {
            out[n++] = l;
            return n < out.size();
        };
        if (s == Side::Bid) bids_.walk(take);
        else asks_.walk(take);
        return n;
    }
};

using MapBook = BasicOrderBook<MapSide<Side::Bid>, MapSide<Side::Ask>>;
using VectorBook = BasicOrderBook<VectorSide<Side::Bid>, VectorSide<Side::Ask>>;
using TickArrayBook = BasicOrderBook<TickArraySide<Side::Bid>, TickArraySide<Side::Ask>>;
using OrderBook = TickArrayBook;  // fastest on real events; see docs/performance_report.md

}  // namespace marketshift
