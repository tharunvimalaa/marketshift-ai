#pragma once
// Streaming reader for gzip-compressed Tardis CSV files (incremental_book_L2 and trades).
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "marketshift/market_event.hpp"

struct gzFile_s;

namespace marketshift {

/// Parses a non-negative decimal into atoms exactly (digits past 1e-8 are rounded half-up).
/// Accepts exponent notation through a slower path. Returns false on malformed input or overflow.
[[nodiscard]] bool parse_atoms(std::string_view s, std::int64_t& out) noexcept;

class TardisCsvReader {
public:
    enum class Kind { Book, Trades };
    TardisCsvReader(const std::string& path, Kind kind);

    /// Appends up to `max` events; returns false at end of file.
    bool read(std::vector<MarketEvent>& out, std::size_t max);
    [[nodiscard]] std::uint64_t rejected() const noexcept { return rejected_; }

private:
    struct Closer {
        void operator()(gzFile_s* f) const noexcept;
    };
    bool fill();
    bool parse_line(std::string_view line, MarketEvent& e) const noexcept;
    /// Single-pass parser for the common row shape. Returns the start of the next line, or nullptr to defer to
    /// parse_line(); it never decides that a row is invalid.
    const char* parse_fast(const char* p, const char* end, MarketEvent& e) const noexcept;

    std::unique_ptr<gzFile_s, Closer> file_;
    Kind kind_;
    std::string prefix_;  // "exchange,symbol," learned from the first valid row
    std::vector<char> buf_;
    std::size_t pos_{0}, end_{0};
    bool eof_{false};
    std::uint64_t seq_{0}, rejected_{0};
};

}  // namespace marketshift
