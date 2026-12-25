// Batch-level Python bindings. Results are moved into NumPy arrays that own the C++ buffer (no copy), and the
// GIL is released while native code runs.
#include <pybind11/numpy.h>

#include <stdexcept>
#include <utility>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "marketshift/execution_engine.hpp"
#include "marketshift/replay_engine.hpp"

namespace py = pybind11;
using namespace marketshift;

namespace {

template <class T>
py::array_t<T> own(std::vector<T>&& v, std::vector<py::ssize_t> shape) {
    auto* heap = new std::vector<T>(std::move(v));
    py::capsule owner(heap, [](void* p) { delete static_cast<std::vector<T>*>(p); });
    return py::array_t<T>(std::move(shape), heap->data(), owner);
}

template <class T>
using In = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <class T>
std::vector<T> vec(const In<T>& a) {
    return {a.data(), a.data() + a.size()};
}

py::dict table_dict(SampleTable&& t, const EngineConfig& c, std::size_t nf) {
    const auto n = static_cast<py::ssize_t>(t.rows());
    const auto q = static_cast<py::ssize_t>(c.notionals.size()), h = static_cast<py::ssize_t>(c.horizons.size());
    const auto k = static_cast<py::ssize_t>(c.top_k);
    py::dict d;
    d["ts"] = own(std::move(t.ts), {n});
    d["valid"] = own(std::move(t.valid), {n});
    d["features"] = own(std::move(t.features), {n, static_cast<py::ssize_t>(nf)});
    d["mid"] = own(std::move(t.mid), {n});
    d["cost"] = own(std::move(t.cost), {n, q, 2});
    d["matured"] = own(std::move(t.matured), {n, h, q, 2});
    d["book_px"] = own(std::move(t.book_px), {n, 2, k});
    d["book_qty"] = own(std::move(t.book_qty), {n, 2, k});
    return d;
}

py::dict stats_dict(const EngineStats& s) {
    py::dict d;
#define MS_STAT(x) d[#x] = s.x
    MS_STAT(events);
    MS_STAT(book_events);
    MS_STAT(trades);
    MS_STAT(dropped);
    MS_STAT(snapshots);
    MS_STAT(crossed_events);
    MS_STAT(timestamp_regressions);
    MS_STAT(samples);
    MS_STAT(invalid_samples);
    MS_STAT(stale_samples);
    MS_STAT(crossed_samples);
    MS_STAT(window_resets);
#undef MS_STAT
    return d;
}

EngineConfig make_config(std::int64_t sample_us, std::vector<double> notionals, std::vector<int> horizons, std::size_t top_k) {
    EngineConfig c;
    c.sample_us = sample_us;
    c.notionals = std::move(notionals);
    c.horizons = std::move(horizons);
    c.top_k = top_k;
    return c;
}

/// Pushes column arrays of events into an engine or book. type: 0 update, 1 snapshot, 2 trade; side: 0 bid/buy.
template <class F>
void for_events(const In<std::int64_t>& ts, const In<std::uint8_t>& type, const In<std::uint8_t>& side, const In<double>& price,
                const In<double>& qty, F&& f) {
    const auto n = ts.size();
    if (type.size() != n || side.size() != n || price.size() != n || qty.size() != n)
        throw std::invalid_argument("event columns differ in length");
    const auto* t = ts.data();
    const auto *k = type.data(), *s = side.data();
    const auto *p = price.data(), *q = qty.data();
    for (py::ssize_t i = 0; i < n; ++i) {
        if (k[i] > 2 || s[i] > 1) throw std::invalid_argument("bad event type or side");
        MarketEvent e;
        e.exchange_ts = e.local_ts = t[i];
        e.sequence = static_cast<std::uint64_t>(i);
        e.type = static_cast<EventType>(k[i]);
        e.side = static_cast<Side>(s[i]);
        e.price = to_atoms(p[i]);
        e.qty = to_atoms(q[i]);
        f(e);
    }
}

}  // namespace

PYBIND11_MODULE(marketshift_native, m) {
    m.attr("FEATURE_SCHEMA_VERSION") = kFeatureSchemaVersion;

    m.def(
        "process_session",
        [](const std::string& book, const std::string& trades, std::int64_t sample_us, std::vector<double> notionals,
           std::vector<int> horizons, std::size_t top_k, std::uint64_t max_events, bool threaded) {
            const EngineConfig c = make_config(sample_us, std::move(notionals), std::move(horizons), top_k);
            SessionResult r;
            {
                py::gil_scoped_release nogil;
                r = process_session(book, trades, c, {.threaded = threaded, .max_events = max_events});
            }
            py::dict d = table_dict(std::move(r.table), c, r.feature_names.size());
            d["feature_names"] = r.feature_names;
            d["stats"] = stats_dict(r.stats);
            d["rejected_lines"] = r.rejected_lines;
            return d;
        },
        py::arg("book_path"), py::arg("trades_path"), py::arg("sample_us") = 1'000'000,
        py::arg("notionals") = std::vector<double>{10'000, 100'000, 500'000}, py::arg("horizons") = std::vector<int>{5, 30, 60},
        py::arg("top_k") = 25, py::arg("max_events") = 0, py::arg("threaded") = true);

    py::class_<FeatureEngine>(m, "StreamingEngine")
        .def(py::init([](std::int64_t sample_us, std::vector<double> notionals, std::vector<int> horizons, std::size_t top_k) {
                 return FeatureEngine(make_config(sample_us, std::move(notionals), std::move(horizons), top_k));
             }),
             py::arg("sample_us") = 1'000'000, py::arg("notionals") = std::vector<double>{10'000, 100'000, 500'000},
             py::arg("horizons") = std::vector<int>{5, 30, 60}, py::arg("top_k") = 25)
        .def(
            "on_events",
            [](FeatureEngine& e, const In<std::int64_t>& ts, const In<std::uint8_t>& type, const In<std::uint8_t>& side,
               const In<double>& price, const In<double>& qty) {
                py::gil_scoped_release nogil;
                for_events(ts, type, side, price, qty, [&](const MarketEvent& ev) { e.on_event(ev); });
            },
            py::arg("ts"), py::arg("type"), py::arg("side"), py::arg("price"), py::arg("qty"))
        .def("end_snapshot", &FeatureEngine::end_snapshot)
        .def("advance_to", &FeatureEngine::advance_to)
        .def("invalidate", &FeatureEngine::invalidate)
        .def("take",
             [](FeatureEngine& e) {  // moves out all rows emitted since the last call
                 SampleTable t = std::move(e.table());
                 e.table() = {};
                 return table_dict(std::move(t), e.config(), e.feature_count());
             })
        .def("depth",
             [](const FeatureEngine& e, std::size_t k) {
                 std::vector<Level> lv(k);
                 py::list out;
                 for (Side s : {Side::Bid, Side::Ask}) {
                     py::list side;
                     const std::size_t n = e.book().top_k(s, lv);
                     for (std::size_t i = 0; i < n; ++i)
                         side.append(py::make_tuple(from_atoms(lv[i].price), from_atoms(lv[i].qty)));
                     out.append(side);
                 }
                 return out;
             })
        .def("cost",
             [](const FeatureEngine& e, int side, double notional) {
                 if (!e.book().valid() || side < 0 || side > 1 || !(notional > 0)) return kNaN;
                 return liquidity_cost_bps(e.book(), static_cast<Side>(side), to_atoms(notional / e.book().mid()));
             })
        .def_property_readonly("valid", [](const FeatureEngine& e) { return e.book().valid(); })
        .def_property_readonly("stats", [](const FeatureEngine& e) { return stats_dict(e.stats()); })
        .def_property_readonly("feature_names", &FeatureEngine::feature_names);

    m.def(
        "simulate",
        [](const std::string& book, const py::list& parents, const py::list& policies, const py::list& forecasts,
           std::int64_t latency_us, double fee_bps, bool detail, std::uint64_t max_events) {
            std::vector<ParentOrder> po;
            for (const auto& h : parents) {
                const auto d = h.cast<py::dict>();
                ParentOrder o;
                o.id = d["id"].cast<std::int64_t>();
                o.side = static_cast<Side>(d["side"].cast<int>());
                o.notional = d["notional"].cast<double>();
                o.arrival = d["arrival"].cast<std::int64_t>();
                o.deadline = d["deadline"].cast<std::int64_t>();
                o.slots = d["slots"].cast<int>();
                if (d.contains("max_child_fraction")) o.max_child_fraction = d["max_child_fraction"].cast<double>();
                if (d.contains("participation")) o.participation = d["participation"].cast<double>();
                po.push_back(o);
            }
            std::vector<PolicySpec> ps;
            for (const auto& h : policies) {
                const auto d = h.cast<py::dict>();
                ps.push_back({d["name"].cast<std::string>(), static_cast<PolicyKind>(d["kind"].cast<int>()),
                              d.contains("forecast") ? d["forecast"].cast<int>() : -1,
                              d.contains("kappa") ? d["kappa"].cast<double>() : 1.0});
            }
            std::vector<ForecastSeries> fs;
            for (const auto& h : forecasts) {
                const auto d = h.cast<py::dict>();
                ForecastSeries f;
                f.ts = vec<std::int64_t>(d["ts"].cast<In<std::int64_t>>());
                const char* sides[] = {"buy", "sell"};
                for (int s = 0; s < 2; ++s) {  // each side: n x 3 (lower, median, upper)
                    const auto a = d[sides[s]].cast<In<double>>();
                    if (a.ndim() != 2 || a.shape(1) != 3) throw std::invalid_argument("forecast must be n x 3");
                    const auto v = a.unchecked<2>();
                    for (py::ssize_t i = 0; i < a.shape(0); ++i) {
                        f.lo[s].push_back(v(i, 0));
                        f.mid[s].push_back(v(i, 1));
                        f.hi[s].push_back(v(i, 2));
                    }
                }
                f.abstain = vec<std::uint8_t>(d["abstain"].cast<In<std::uint8_t>>());
                fs.push_back(std::move(f));
            }
            ExecutionSimulator sim({.latency = latency_us, .fee_bps = fee_bps, .record_detail = detail}, std::move(po),
                                   std::move(ps), std::move(fs));
            {
                py::gil_scoped_release nogil;
                simulate_session(book, sim, max_events);
            }
            py::list res, dec, fil;
            for (const auto& r : sim.results())
                res.append(py::dict(py::arg("parent") = r.parent, py::arg("policy") = r.policy, py::arg("started") = r.started,
                                    py::arg("qty") = from_atoms(r.qty), py::arg("filled") = from_atoms(r.filled),
                                    py::arg("completion") = r.completion(), py::arg("arrival_mid") = r.arrival_mid,
                                    py::arg("shortfall_bps") = r.shortfall_bps, py::arg("liquidity_bps") = r.liquidity_bps,
                                    py::arg("timing_bps") = r.timing_bps, py::arg("fee_bps") = r.fee_bps,
                                    py::arg("vwap") = r.vwap, py::arg("worst_child_bps") = r.worst_child_bps,
                                    py::arg("mean_delay_s") = r.mean_delay_s, py::arg("children") = r.children));
            static constexpr const char* reasons[] = {"immediate",   "scheduled",  "cheap_now", "expensive_now", "abstained",
                                                      "no_forecast", "final_slot", "sweep",     "book_invalid"};
            for (const auto& x : sim.decisions())
                dec.append(py::dict(py::arg("parent") = x.parent, py::arg("policy") = x.policy, py::arg("ts") = x.ts,
                                    py::arg("qty") = from_atoms(x.qty), py::arg("remaining") = from_atoms(x.remaining),
                                    py::arg("cost_now") = x.cost_now, py::arg("forecast") = x.forecast,
                                    py::arg("reason") = reasons[static_cast<int>(x.reason)]));
            for (const auto& x : sim.fills())
                fil.append(py::dict(py::arg("parent") = x.parent, py::arg("policy") = x.policy, py::arg("decided") = x.decided,
                                    py::arg("executed") = x.executed, py::arg("qty") = from_atoms(x.qty),
                                    py::arg("vwap") = x.vwap, py::arg("mid") = x.mid, py::arg("cost_bps") = x.cost_bps,
                                    py::arg("decision_mid") = x.decision_mid));
            return py::dict(py::arg("results") = res, py::arg("decisions") = dec, py::arg("fills") = fil);
        },
        py::arg("book_path"), py::arg("parents"), py::arg("policies"), py::arg("forecasts") = py::list(),
        py::arg("latency_us") = 0, py::arg("fee_bps") = 0.0, py::arg("detail") = false, py::arg("max_events") = 0);
}
