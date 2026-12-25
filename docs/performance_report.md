# Performance report

The tables come from `artifacts/benchmarks/` through `make report`. `make benchmark` repeats the measurements in about three minutes.

## What was built
A gzip decoder and strict CSV parser feed a book indexed directly by price tick. A feature engine updates 56 features and the matured labels once per second of market time, and ONNX Runtime
produces the uncalibrated forecast in the same process. Calibration runs in Python. With two threads, decoding runs separately from the engine through a bounded queue; the results are byte-identical. Design: [cpp_engine.md](cpp_engine.md).

## How it was measured
- Release build, median of repeated runs. Compared versions alternate, so a change in machine load affects both.
- Every container must return the same checksum and every replay the same feature hash, otherwise the benchmark stops.
- Power source and load average are stored with the results, because laptop speed depends on both.
- Profiling used the macOS sampling profiler. It put `memchr`, integer parsing and row parsing first, then zlib.

## Measurements
<!-- perf:start -->
Apple M3, 8 cores, 24 GB; macOS-15.6-arm64-arm-64bit; Apple clang version 16.0.0 (clang-1600.0.26.6); `-O3 -DNDEBUG -std=c++20`. Power: AC Power, Low Power Mode off. Load average 2.7 before and 2.7 after. Input: BTC-USD 2024-01-01 Tardis incremental L2 + trades. Measured 2026-12-25.

### Book containers

| container | million events/s (median) | repetitions |
|---|---:|---:|
| ordered_map | 11.5 | 7 |
| sorted_vector | 25.9 | 7 |
| tick_array | 70.6 | 7 |

| operation (20,000 levels) | ordered map | sorted vector | tick array |
|---|---:|---:|---:|
| load a snapshot | 2,672,077 ns | 105,652,000 ns | 208,289 ns |
| update near the best price | 18 ns | 14 ns | 9 ns |
| update anywhere in the book | 68 ns | 29 ns | 15 ns |
| read the top 25 levels | 37 ns | 9 ns | 38 ns |

### Features

| measurement | value |
|---|---:|
| full feature engine, decoded events in memory | 30.6 million events/s |
| cost of a $10k / $500k order | 12 / 40 ns |
| 300-sample rolling variance: incremental / recomputed | 5.6 / 488 ns |
| Python binding: one event per call / batched | 754 / 38 ns per event |

### Replay, gzip file to features

| threads | seconds (median) | range | million events/s | peak memory (MB) |
|---|---:|---:|---:|---:|
| 1 | 5.97 | 5.91 to 5.98 | 5.9 | 112 |
| 2 | 4.78 | 4.74 to 4.79 | 7.4 | 152 |

### Python references

| same work | Python (s) | C++ (s) | ratio | fair comparison? |
|---|---:|---:|---:|---:|
| Book replay with best quotes after every event | 0.105 | 0.0046 | 22.6x | yes |
| Full features and labels vs the naive Python reference | 42.812 | 0.0095 | 4,494.5x | no |

### Inference, one row

| model | runtime | threads | p50 (µs) | p95 | p99 | rows/s in batches |
|---|---|---:|---:|---:|---:|---:|
| lightgbm | ONNX Runtime from C++ | 1 | 186 | 200 | 207 | 9,892 |
| lightgbm | ONNX Runtime from C++ | 4 | 66 | 72 | 78 | 33,465 |
| lightgbm | LightGBM library | 1 | 469 | 506 | 520 |  |
| lightgbm | ONNX Runtime from Python | 1 | 195 | 208 | 214 |  |
| transformer-s1 | ONNX Runtime from C++ | 1 | 801 | 818 | 832 | 1,185 |
| transformer-s1 | ONNX Runtime from C++ | 4 | 323 | 342 | 390 | 3,568 |
| transformer-s1 | PyTorch | 1 | 311 | 318 | 325 |  |
| transformer-s1 | ONNX Runtime from Python | 1 | 802 | 813 | 829 |  |
| lstm-s1 | ONNX Runtime from C++ | 1 | 173 | 177 | 183 | 11,158 |
| lstm-s1 | ONNX Runtime from C++ | 4 | 170 | 172 | 179 | 32,536 |
| lstm-s1 | PyTorch (oneDNN off) | 1 | 458 | 467 | 476 |  |
| lstm-s1 | ONNX Runtime from Python | 1 | 173 | 176 | 181 |  |
| tcn-s0 | ONNX Runtime from C++ | 1 | 359 | 367 | 374 | 2,894 |
| tcn-s0 | ONNX Runtime from C++ | 4 | 262 | 275 | 340 | 4,993 |
| tcn-s0 | PyTorch | 1 | 421 | 427 | 433 |  |
| tcn-s0 | ONNX Runtime from Python | 1 | 362 | 368 | 376 |  |

### Optimization history

| change | measured on | before | after | output check |
|---|---|---:|---:|---|
| Tick-indexed book replaces sorted vectors | feature engine, 10M events (busy machine) | 11.9M events/s | 17.4M events/s | feature hash 58b7dd51e705d9cc unchanged; container differential tests pass |
| Tick-indexed book replaces sorted vectors | book only, 10M events | 25.9M events/s | 70.6M events/s | identical checksums |
| Rewritten CSV parser: no measurable gain | serial replay, 5 paired runs | 5.94 s | 5.91 s | feature hash 9748447abef0b4ef unchanged; buffer-boundary test added |
| Rewritten CSV parser: no measurable gain | threaded replay, 5 paired runs | 4.78 s | 4.75 s | feature hash 9748447abef0b4ef unchanged |

<!-- perf:end -->

## Reading the numbers
- **The book container mattered most, for book updates alone.** Indexing by price is 2.7 times faster than a sorted vector on recorded events and 6.1 times faster than an ordered map. From file to features the change made no measurable difference, because reading text dominates. A sorted vector is better only at reading many
  levels in order, which happens once per second.
- **The fair comparison with Python is 23 times**, for the same book work against sorted lists with `bisect`. The ratio of several thousand comes from a reference written to check correctness, which
  rescans the book on every event. It says nothing about C++ against Python and should not be quoted.
- **Crossing from Python to C++ is the cost to avoid.** One event per call takes about 20 times as long per event as a batch.
- **C++ does not speed up inference.** Both languages call the same runtime and take the same time. The benefit is one process from raw file to forecast.
- **ONNX Runtime is not always fastest.** It beats PyTorch on the LSTM and TCN but is 2.6 times slower on the transformer.

## What did not help
- **The rewritten CSV parser.** An earlier version of the log claimed 18%. That was measured while models were training. On an idle machine the difference is about 0.5%, inside the spread of the runs, and the claim is withdrawn.
- **A second thread** cuts replay time by only about a fifth, because the work is unevenly split between the two.
- **Four inference threads** hardly change the LSTM's single-row latency. They help LightGBM and the transformer.

## Memory
Peak memory for a whole 35-million-event session is in the replay table; it does not grow with file size, since events pass through fixed-size reused buffers. Allocations were not counted individually.

## Accuracy against speed
![Accuracy and latency](figures/accuracy_latency.png)

The LSTM is the fastest of the four models and within 0.2% of the best validation loss. See section 16 of the [research report](research_report.md).

## Correctness
| Check | Result |
|---|---|
| C++ engine against an independent Python engine, event by event | equal within tolerance (`tests/parity`) |
| Three book containers under random updates | identical after every event |
| Serial against threaded replay | same feature hash |
| ONNX output against the training framework | relative error at most 1e-3 required; measured values in [results.md](results.md) |
| Raw file to uncalibrated forecast in C++ against the Python pipeline (both use ONNX Runtime) | relative error 5e-9 on the LSTM |

## Remaining bottlenecks
Unpacking the gzip file alone takes about 1.6 s (one separate timing, not in the benchmark files) of the 5.9 s serial replay. The rest is parsing text and updating the engine; the engine handles the same number of decoded events in about 1.2 s at the rate above, so text parsing
is the largest part. Storing decoded events in a binary format would remove most of it. It has not been built.
