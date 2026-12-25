# Native engine

| Header | Responsibility |
|---|---|
| `market_event.hpp` | 64-bit fixed-point event type |
| `order_book.hpp` | book over three interchangeable side containers |
| `liquidity_cost.hpp` | exact book walk |
| `rolling.hpp` | ring buffer, sliding Welford statistics |
| `feature_engine.hpp` | sampling grid, 56 features, matured labels |
| `csv_reader.hpp`, `replay_engine.hpp` | gzip decode, two-stream merge, optional producer thread |
| `execution_engine.hpp` | parent orders, policies, latency, accounting |
| `inference_engine.hpp` | ONNX Runtime session with schema checks |

## Book containers
`ordered_map` is the reference. `sorted_vector` keeps prices and sizes in separate arrays with the best level last, so
activity near the touch moves little memory. `tick_array` indexes a 65,536-tick window directly, tracks occupancy in a
bitmap, finds the next level with count-zero instructions, and sends far or off-grid prices to a map; it re-centres when
the touch leaves the window. Real books here hold about 27,000 levels, mostly far from the touch.

A differential test applies random streams (deep levels, deletes, jumps, resets) to all three and compares state after
every event. `tick_array` is the default because it was fastest on recorded events: see the [performance report](performance_report.md).

## Event semantics
- A run of snapshot rows replaces the book. The book is unusable until the run ends. Updates before the first
  snapshot are dropped.
- Zero size deletes a level; deleting an unknown level is a no-op.
- Two streams merge by receipt time; file order is preserved within each; books precede trades on ties.
- A row at grid time `t` is emitted when the first event after `t` arrives, so it contains exactly the events up to `t`.
- A sample is invalid if the book is crossed, one-sided, mid-snapshot, or has had no update for 10 s. Ten invalid
  samples in a row clear the rolling windows.

## Ownership and threads
Containers own their storage. Files and ONNX sessions are held by `unique_ptr`. Tables move from engine to Python
without copying. Replay is single-threaded by default in design; the optional producer thread decodes batches into a bounded
queue and recycles buffers through a second queue, so memory is bounded and steady state does not allocate. Errors on
either side propagate to the caller. Output is bit-identical with and without the thread, and is checked under TSan.

## Simulator
Actions (arrive, decide, execute) sit in a time-ordered heap. An action at time `t` runs after all events with time <= `t` and
before any later one, the same rule the features use. Latency is the gap between a decision and its execution. Unfilled quantity
remains an obligation: after the last slot it is swept each second until the deadline and then reported.
Replay does not consume liquidity for later events, so repeated child orders may hit the same resting size.
