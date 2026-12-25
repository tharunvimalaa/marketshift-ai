# Architecture

```mermaid
flowchart LR
  subgraph sources[Public data]
    T[Tardis L2 + trades]
    Z[Zenodo hourly top-20]
    C[Coinbase websocket]
  end
  T --> D[C++ decoder] --> E
  Z --> P0[Python snapshot adapter] --> E
  C --> P1[Python connector\nsequence checks] --> E
  E[C++ book + feature engine\nmatured labels] --> F[(features)] & Y[(targets)] & B[(books)]
  F & Y --> TR[Python training\nstatistical / LightGBM / TCN / transformer]
  TR --> O[ONNX with scaling inside] --> CI[C++ ONNX Runtime]
  O --> CAL[Conformal calibration\ndelayed feedback]
  CAL --> SIM[C++ execution simulator\nevent replay]
  T --> SIM
  F & B & CAL & SIM --> API[FastAPI] --> UI[React terminal]
  E --> API
```

| Concern | Where | Why there |
|---|---|---|
| Decode, book, features, labels, simulation | `cpp/` | tens of millions of events per session; one implementation for training and live |
| Reference engine | `src/marketshift/reference` | written separately from the formulas; parity-tested |
| Split and window rules | `datasets/panel.py` | the only place decisions are enumerated, so leakage rules live in one function |
| Scaling, missing values, cost anchor | inside each model | the ONNX graph takes raw engine features; there is no preprocessing to keep in sync |
| Results | `artifacts/`, read-only through the API | the UI has no numbers of its own |

## Boundaries
- **Python/C++**: whole sessions or batches of events cross as contiguous arrays; results are moved out without a
  copy and the GIL is released. No per-event calls.
- **Train/serve**: live and research share the engine. A test shows batch and chunked streaming give identical bytes.
- **Real/synthetic**: separate artifact and feature trees. The API takes an explicit `mode`.
- **OpenMP**: LightGBM and PyTorch ship different OpenMP runtimes, which can crash one process on macOS. Scripts that
  need both run them in separate processes (`--family`). The API uses ONNX Runtime only.

## Live path
Websocket message -> sequence check -> native engine -> each second: matured outcomes update the calibrators, then a
new forecast is issued. A gap, timeout or error invalidates every book and reconnects with jittered backoff; the
exchange resends full snapshots. Slow UI clients lose their oldest messages; they never stall the feed.
