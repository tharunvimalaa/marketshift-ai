#include "marketshift/csv_reader.hpp"

#include <zlib.h>

#include <array>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace marketshift {

bool parse_atoms(std::string_view s, std::int64_t& out) noexcept {
    std::int64_t v = 0;
    std::size_t i = 0;
    const std::size_t n = s.size();
    bool digits = false;
    constexpr std::int64_t kMaxInt = std::numeric_limits<std::int64_t>::max() / kScale - 1;
    for (; i < n && s[i] >= '0' && s[i] <= '9'; ++i) {
        v = v * 10 + (s[i] - '0');
        if (v > kMaxInt) return false;
        digits = true;
    }
    v *= kScale;
    if (i < n && s[i] == '.') {
        std::int64_t place = kScale / 10;
        for (++i; i < n && s[i] >= '0' && s[i] <= '9'; ++i) {
            if (place > 0) v += (s[i] - '0') * place;
            else if (place == 0) {
                v += s[i] >= '5';
                place = -1;
            }
            place = place > 0 ? place / 10 : -1;
            digits = true;
        }
    }
    if (i == n && digits) {
        out = v;
        return true;
    }
    if (!digits || (s[i] != 'e' && s[i] != 'E')) return false;
    // Rare exponent form. Apple's libc++ has no floating-point from_chars, so go through strtod.
    std::array<char, 64> tmp{};
    if (n >= tmp.size()) return false;
    std::memcpy(tmp.data(), s.data(), n);
    char* stop = nullptr;
    const double d = std::strtod(tmp.data(), &stop);
    if (stop != tmp.data() + n || !(d >= 0) || d > static_cast<double>(kMaxInt)) return false;
    out = to_atoms(d);
    return true;
}

void TardisCsvReader::Closer::operator()(gzFile_s* f) const noexcept { gzclose(f); }

TardisCsvReader::TardisCsvReader(const std::string& path, Kind kind)
    : file_(gzopen(path.c_str(), "rb")), kind_(kind), buf_((std::size_t{1} << 22) + 1) {
    if (!file_) throw std::runtime_error("cannot open " + path);
    gzbuffer(file_.get(), 1u << 20);
    if (!fill()) throw std::runtime_error("empty file " + path);
    const auto* nl = static_cast<const char*>(std::memchr(buf_.data(), '\n', end_));
    const std::string_view want = kind == Kind::Book ? "exchange,symbol,timestamp,local_timestamp,is_snapshot,side,price,amount"
                                                     : "exchange,symbol,timestamp,local_timestamp,id,side,price,amount";
    if (!nl) throw std::runtime_error("no header in " + path);
    std::string_view header(buf_.data(), static_cast<std::size_t>(nl - buf_.data()));
    if (!header.empty() && header.back() == '\r') header.remove_suffix(1);
    if (header != want) throw std::runtime_error("schema drift in " + path + ": " + std::string(header));
    pos_ = static_cast<std::size_t>(nl - buf_.data()) + 1;
}

bool TardisCsvReader::fill() {
    if (eof_) return false;
    std::memmove(buf_.data(), buf_.data() + pos_, end_ - pos_);
    end_ -= pos_;
    pos_ = 0;
    if (end_ == buf_.size() - 1) throw std::runtime_error("line longer than read buffer");
    const int n = gzread(file_.get(), buf_.data() + end_, static_cast<unsigned>(buf_.size() - 1 - end_));
    int err = Z_OK;
    const char* msg = gzerror(file_.get(), &err);
    if (n < 0 || (err != Z_OK && err != Z_STREAM_END)) throw std::runtime_error(std::string("gzip read failed: ") + msg);
    if (n == 0) {
        eof_ = true;
        return false;
    }
    end_ += static_cast<std::size_t>(n);
    buf_[end_] = '\n';  // sentinel: the fast parser can scan digits without bounds checks
    return true;
}

bool TardisCsvReader::parse_line(std::string_view line, MarketEvent& e) const noexcept {
    std::array<std::string_view, 8> f;
    std::size_t start = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        const std::size_t c = i < 7 ? line.find(',', start) : line.size();
        if (c == std::string_view::npos) return false;
        f[i] = line.substr(start, c - start);
        start = c + 1;
    }
    const auto ts = [](std::string_view s, std::int64_t& v) {
        const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
        return ec == std::errc{} && p == s.data() + s.size();
    };
    if (!ts(f[2], e.exchange_ts) || !ts(f[3], e.local_ts)) return false;
    if (!parse_atoms(f[6], e.price) || !parse_atoms(f[7], e.qty) || e.price <= 0) return false;
    if (kind_ == Kind::Book) {
        if (f[4] != "true" && f[4] != "false") return false;
        e.type = f[4] == "true" ? EventType::Snapshot : EventType::Update;
        if (f[5] == "bid") e.side = Side::Bid;
        else if (f[5] == "ask") e.side = Side::Ask;
        else return false;
    } else {
        e.type = EventType::Trade;
        if (f[5] == "buy") e.side = Side::Bid;
        else if (f[5] == "sell") e.side = Side::Ask;
        else return false;
    }
    return true;
}

const char* TardisCsvReader::parse_fast(const char* p, const char* end, MarketEvent& e) const noexcept {
    if (prefix_.empty() || static_cast<std::size_t>(end - p) < prefix_.size() + 8 ||
        std::memcmp(p, prefix_.data(), prefix_.size()) != 0)
        return nullptr;
    p += prefix_.size();
    // Every loop below stops at a non-digit, and buf_[end_] is always a newline.
    const auto integer = [&p](std::int64_t& v, std::ptrdiff_t max_digits) {
        const char* s0 = p;
        std::uint64_t x = 0;
        for (unsigned d; (d = static_cast<unsigned>(*p) - '0') < 10; ++p) x = x * 10 + d;
        v = static_cast<std::int64_t>(x);
        return p != s0 && p - s0 <= max_digits;
    };
    const auto atoms = [&](std::int64_t& v) {
        static constexpr std::array<std::int64_t, 9> kPow{100'000'000, 10'000'000, 1'000'000, 100'000, 10'000,
                                                          1'000,       100,        10,        1};
        if (!integer(v, 10)) return false;
        v *= kScale;
        if (*p != '.') return true;
        const char* s0 = ++p;
        std::int64_t f = 0;
        if (!integer(f, 8)) return false;
        v += f * kPow[static_cast<std::size_t>(p - s0)];
        return true;
    };
    const auto literal = [&p, end](std::string_view w) {
        if (static_cast<std::size_t>(end - p) < w.size() || std::memcmp(p, w.data(), w.size()) != 0) return false;
        p += w.size();
        return true;
    };
    if (!integer(e.exchange_ts, 18) || *p++ != ',' || !integer(e.local_ts, 18) || *p++ != ',') return nullptr;
    if (kind_ == Kind::Book) {
        if (literal("false,")) e.type = EventType::Update;
        else if (literal("true,")) e.type = EventType::Snapshot;
        else return nullptr;
        if (literal("bid,")) e.side = Side::Bid;
        else if (literal("ask,")) e.side = Side::Ask;
        else return nullptr;
    } else {
        while (*p != ',' && *p != '\n') ++p;
        if (*p++ != ',') return nullptr;
        e.type = EventType::Trade;
        if (literal("buy,")) e.side = Side::Bid;
        else if (literal("sell,")) e.side = Side::Ask;
        else return nullptr;
    }
    if (!atoms(e.price) || *p++ != ',' || !atoms(e.qty) || *p != '\n' || p >= end || e.price <= 0) return nullptr;
    return p + 1;
}

bool TardisCsvReader::read(std::vector<MarketEvent>& out, std::size_t max) {
    std::size_t n = 0;
    while (n < max) {
        MarketEvent e;
        if (const char* next = parse_fast(buf_.data() + pos_, buf_.data() + end_, e)) {
            pos_ = static_cast<std::size_t>(next - buf_.data());
            e.sequence = ++seq_;
            out.push_back(e);
            ++n;
            continue;
        }
        // Anything unusual (chunk boundary, exponents, CRLF, malformed input) goes through the strict parser.
        const auto* nl = static_cast<const char*>(std::memchr(buf_.data() + pos_, '\n', end_ - pos_));
        std::string_view line;
        if (nl) {
            line = {buf_.data() + pos_, static_cast<std::size_t>(nl - (buf_.data() + pos_))};
        } else {
            if (fill()) continue;
            if (pos_ == end_) return n > 0;
            line = {buf_.data() + pos_, end_ - pos_};  // final line without newline
        }
        pos_ = nl ? pos_ + line.size() + 1 : end_;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        e = {};
        ++seq_;
        if (parse_line(line, e)) {
            if (prefix_.empty()) prefix_ = line.substr(0, line.find(',', line.find(',') + 1) + 1);
            e.sequence = seq_;
            out.push_back(e);
            ++n;
        } else ++rejected_;
    }
    return true;
}

}  // namespace marketshift
