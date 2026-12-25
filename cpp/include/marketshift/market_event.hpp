#pragma once
// Canonical event types. Prices and quantities are fixed-point int64 in 1e-8 units ("atoms"), so book keys
// compare exactly. Timestamps are int64 microseconds since the Unix epoch.
#include <cmath>
#include <cstdint>
#include <limits>

namespace marketshift {

using Price = std::int64_t;
using Qty = std::int64_t;
using TimestampUs = std::int64_t;
__extension__ using Int128 = __int128;

inline constexpr std::int64_t kScale = 100'000'000;
inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

[[nodiscard]] inline std::int64_t to_atoms(double x) noexcept {
    return static_cast<std::int64_t>(std::llround(x * static_cast<double>(kScale)));
}
[[nodiscard]] constexpr double from_atoms(std::int64_t x) noexcept {
    return static_cast<double>(x) / static_cast<double>(kScale);
}

enum class Side : std::uint8_t { Bid = 0, Ask = 1 };  // resting side, or aggressor (Bid = buy) for trades
enum class EventType : std::uint8_t { Update = 0, Snapshot = 1, Trade = 2 };

struct MarketEvent {
    TimestampUs exchange_ts{};
    TimestampUs local_ts{};    // receipt time: when a live consumer could first have seen the event
    std::uint64_t sequence{};  // position in the source stream; breaks timestamp ties
    Price price{};
    Qty qty{};  // new absolute level size for book events (0 deletes); traded size for trades
    std::uint32_t session{};
    std::uint16_t instrument{};
    std::uint8_t exchange{};
    EventType type{EventType::Update};
    Side side{Side::Bid};
};

}  // namespace marketshift
