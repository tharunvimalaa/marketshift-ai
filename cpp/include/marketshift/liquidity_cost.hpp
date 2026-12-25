#pragma once
// Visible-book liquidity cost of a hypothetical marketable order.
#include "marketshift/order_book.hpp"

namespace marketshift {

struct WalkResult {
    Qty requested{};
    Qty filled{};
    Int128 notional{};  // sum(price * qty) in atoms^2, exact
    int levels{};
    [[nodiscard]] bool complete() const noexcept { return filled == requested && requested > 0; }
    [[nodiscard]] double vwap() const noexcept {
        return filled > 0 ? static_cast<double>(notional) / static_cast<double>(filled) / static_cast<double>(kScale) : kNaN;
    }
};

/// Walks the opposite side of the book for an order. `taker` = Bid means the hypothetical order buys.
/// `participation` caps how much of each visible level may be taken.
template <class Book>
[[nodiscard]] WalkResult walk_book(const Book& book, Side taker, Qty qty, double participation = 1.0) {
    WalkResult r{.requested = qty};
    if (qty <= 0) return r;
    const auto visit = [&](Level l) {
        const Qty avail = participation >= 1.0 ? l.qty : static_cast<Qty>(static_cast<double>(l.qty) * participation);
        const Qty take = std::min(avail, qty - r.filled);
        if (take > 0) {
            r.filled += take;
            r.notional += static_cast<Int128>(l.price) * take;
            ++r.levels;
        }
        return r.filled < qty;
    };
    if (taker == Side::Bid) book.asks().walk(visit);
    else book.bids().walk(visit);
    return r;
}

/// C_s = 1e4 * s * (VWAP - mid) / mid in basis points; NaN when recorded depth cannot fill the order.
template <class Book>
[[nodiscard]] double liquidity_cost_bps(const Book& book, Side taker, Qty qty) {
    const WalkResult r = walk_book(book, taker, qty);
    if (!r.complete()) return kNaN;
    const double m = book.mid();
    return 1e4 * (taker == Side::Bid ? 1.0 : -1.0) * (r.vwap() - m) / m;
}

}  // namespace marketshift
