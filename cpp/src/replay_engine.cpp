#include "marketshift/replay_engine.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <thread>

#include "marketshift/bounded_queue.hpp"

namespace marketshift {

const MarketEvent* MergedReader::Stream::peek() {
    if (pos == buf.size()) {
        if (done) return nullptr;
        buf.clear();
        pos = 0;
        done = !reader.read(buf, 1 << 14);
        if (buf.empty()) return nullptr;
    }
    key = std::max(key, buf[pos].local_ts);
    return &buf[pos];
}

MergedReader::MergedReader(const std::string& book_path, const std::string& trades_path)
    : book_{.reader = TardisCsvReader(book_path, TardisCsvReader::Kind::Book)} {
    if (!trades_path.empty()) trades_.emplace(Stream{.reader = TardisCsvReader(trades_path, TardisCsvReader::Kind::Trades)});
}

bool MergedReader::read(std::vector<MarketEvent>& out, std::size_t max) {
    for (std::size_t n = 0; n < max; ++n) {
        const MarketEvent* b = book_.peek();
        const MarketEvent* t = trades_ ? trades_->peek() : nullptr;
        if (!b && !t) return n > 0;
        if (b && (!t || book_.key <= trades_->key)) {
            out.push_back(*b);
            ++book_.pos;
        } else {
            out.push_back(*t);
            ++trades_->pos;
        }
    }
    return true;
}

std::uint64_t MergedReader::rejected() const noexcept {
    return book_.reader.rejected() + (trades_ ? trades_->reader.rejected() : 0);
}

namespace {

/// Sleeps so that recorded time advances at `speed` times wall-clock time.
class Pacer {
    double speed_;
    TimestampUs first_{0};
    std::chrono::steady_clock::time_point start_{};

public:
    explicit Pacer(double speed) : speed_(speed) {}
    void wait(TimestampUs t) {
        if (speed_ <= 0) return;
        if (first_ == 0) {
            first_ = t;
            start_ = std::chrono::steady_clock::now();
            return;
        }
        const auto due = std::chrono::duration<double, std::micro>(static_cast<double>(t - first_) / speed_);
        std::this_thread::sleep_until(start_ + std::chrono::duration_cast<std::chrono::steady_clock::duration>(due));
    }
};

}  // namespace

std::uint64_t replay(const std::string& book_path, const std::string& trades_path, const ReplayOptions& opt,
                     const BatchFn& fn) {
    MergedReader reader(book_path, trades_path);
    Pacer pacer(opt.speed);
    std::uint64_t left = opt.max_events ? opt.max_events : std::numeric_limits<std::uint64_t>::max();
    const std::size_t batch = std::max<std::size_t>(1, opt.batch);
    const auto next = [&](std::vector<MarketEvent>& v) {
        v.clear();
        const auto want = static_cast<std::size_t>(std::min<std::uint64_t>(batch, left));
        if (want == 0 || !reader.read(v, want)) return false;
        left -= v.size();
        return true;
    };

    if (!opt.threaded) {
        std::vector<MarketEvent> v;
        v.reserve(batch);
        while (next(v)) {
            pacer.wait(v.front().local_ts);
            fn(v);
        }
        return reader.rejected();
    }

    using Batch = std::vector<MarketEvent>;
    BoundedQueue<Batch> full(opt.queue_batches), spare(opt.queue_batches + 2);
    std::exception_ptr producer_error;
    std::thread producer([&] {
        try {
            for (std::size_t made = 0;; ++made) {
                // Reuse drained buffers once the pool is primed, so steady state does not allocate.
                Batch v;
                if (made >= opt.queue_batches + 2) {
                    auto s = spare.pop();
                    if (!s) break;
                    v = std::move(*s);
                } else {
                    v.reserve(batch);
                }
                if (!next(v) || !full.push(std::move(v))) break;
            }
        } catch (...) { producer_error = std::current_exception(); }
        full.close();
    });
    struct Join {
        BoundedQueue<Batch>&a, &b;
        std::thread& t;
        ~Join() {
            a.close();
            b.close();
            if (t.joinable()) t.join();
        }
    };
    {
        Join guard{full, spare, producer};
        while (auto v = full.pop()) {
            pacer.wait(v->front().local_ts);
            fn(*v);
            spare.push(std::move(*v));
        }
    }
    if (producer_error) std::rethrow_exception(producer_error);
    return reader.rejected();
}

SessionResult process_session(const std::string& book_path, const std::string& trades_path, const EngineConfig& cfg,
                              const ReplayOptions& opt) {
    FeatureEngine engine(cfg);
    TimestampUs last = 0;
    const std::uint64_t rejected = replay(book_path, trades_path, opt, [&](std::span<const MarketEvent> events) {
        for (const MarketEvent& e : events) engine.on_event(e);
        last = std::max(last, events.back().local_ts);
    });
    engine.advance_to(last);
    return {std::move(engine.table()), engine.stats(), rejected, engine.feature_names()};
}

}  // namespace marketshift
