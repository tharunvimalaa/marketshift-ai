#pragma once
// Fixed-capacity rolling statistics with O(1) amortised updates and bounded floating-point drift.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace marketshift {

template <class T>
class RingBuffer {
    std::vector<T> buf_;
    std::size_t head_{0}, size_{0};  // head_ = next write slot

public:
    explicit RingBuffer(std::size_t cap) : buf_(cap) {}
    void push(T x) noexcept {
        buf_[head_] = x;
        head_ = head_ + 1 == buf_.size() ? 0 : head_ + 1;
        if (size_ < buf_.size()) ++size_;
    }
    void clear() noexcept { head_ = size_ = 0; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return buf_.size(); }
    [[nodiscard]] bool full() const noexcept { return size_ == buf_.size(); }
    /// ago = 0 is the newest element.
    [[nodiscard]] const T& back(std::size_t ago = 0) const noexcept {
        const std::size_t i = head_ + buf_.size() - 1 - ago;
        return buf_[i >= buf_.size() ? i - buf_.size() : i];
    }
};

/// Rolling mean and variance (sliding-window Welford). The state is recomputed from the window once per full
/// turn of the ring, so rounding error cannot accumulate beyond one window's worth of updates.
class RollingStats {
    RingBuffer<double> buf_;
    double mean_{0}, m2_{0};
    std::size_t since_refresh_{0};

    void refresh() noexcept {
        mean_ = m2_ = 0;
        for (std::size_t i = buf_.size(); i-- > 0;) {
            const double x = buf_.back(i), n = static_cast<double>(buf_.size() - i), d = x - mean_;
            mean_ += d / n;
            m2_ += d * (x - mean_);
        }
        since_refresh_ = 0;
    }

public:
    explicit RollingStats(std::size_t window) : buf_(window) {}
    void push(double x) noexcept {
        if (buf_.full()) {
            const double old = buf_.back(buf_.size() - 1), prev = mean_;
            buf_.push(x);
            mean_ += (x - old) / static_cast<double>(buf_.size());
            m2_ += (x - old) * (x - mean_ + old - prev);
            if (++since_refresh_ >= buf_.capacity()) refresh();
        } else {
            buf_.push(x);
            const double d = x - mean_;
            mean_ += d / static_cast<double>(buf_.size());
            m2_ += d * (x - mean_);
        }
    }
    void clear() noexcept {
        buf_.clear();
        mean_ = m2_ = 0;
        since_refresh_ = 0;
    }
    [[nodiscard]] std::size_t size() const noexcept { return buf_.size(); }
    [[nodiscard]] double mean() const noexcept { return buf_.size() ? mean_ : 0.0; }
    [[nodiscard]] double sum() const noexcept { return mean() * static_cast<double>(buf_.size()); }
    /// Population variance.
    [[nodiscard]] double variance() const noexcept {
        return buf_.size() > 1 ? std::max(0.0, m2_) / static_cast<double>(buf_.size()) : 0.0;
    }
    [[nodiscard]] double stddev() const noexcept { return std::sqrt(variance()); }
};

}  // namespace marketshift
