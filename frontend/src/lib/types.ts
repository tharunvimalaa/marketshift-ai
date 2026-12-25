export type Mode = 'live' | 'historical' | 'synthetic'
export type Side = 'buy' | 'sell'
export type N = number | null

export interface Session { date: string; split: string | null; has_forecast: boolean }
export interface Asset { id: string; exchange: string; reserved: boolean; sessions: Session[] }
export interface Assets { mode: Mode; assets: Asset[]; notionals: number[]; horizon_s: number; horizons_s: number[] }

export interface Snapshot {
  instrument: string; exchange: string; observation_ts: number; valid: boolean; freshness_s: N; mid: N
  spread_bps: N; imbalance: N; ofi: N; rv_bps: N; costs: Record<string, N>; regime: Record<string, string>
}
export interface History {
  step_s: number; ts: number[]; open: N[]; high: N[]; low: N[]; close: N[]
  spread_bps: N[]; imbalance: N[]; ofi: N[]; rv_bps: N[]; cost: Record<string, N[]>
}
export interface Book { ts: number; bids: [number, number][]; asks: [number, number][] }
export interface Trade { ts: number; side: string; price: number; qty: number }
export interface Heatmap { ts: number[]; bps: number[]; usd: number[][]; levels_per_side: number }
export interface Prediction {
  instrument: string; observation_ts: number; available_ts: number; freshness_s: N; model_version: string; horizon_s: number
  side: Side; notional: number; quantity: N; cost_now_bps: N; median_bps: number; lower_bps: number; upper_bps: number
  nominal_coverage: number; calibration: string; regime: Record<string, string>; abstain: boolean; abstain_reasons: string[]; note?: string | null; experimental?: boolean
}
export interface Series {
  ts: number[]; lower: N[]; median: N[]; upper: N[]; cost_now: N[]; abstain: boolean[]; reasons?: string[][]
  horizon_s: number; retrospective: boolean; actual?: N[]
}
export interface StreamRow {
  product: string; ts: number; valid: boolean; mid: N; spread_bps?: N; imbalance?: N; ofi?: N; rv_bps?: N; cost?: N[]
  forecast?: { side: Side; notional: number; median: number; lower: number; upper: number; abstain: boolean; reasons: string[] }[] | null
}

export interface EpochRow { epoch: number; train_loss: N; val_pinball: N; seconds: number }
export interface Parity { rows: number; max_rel_err_python_ort: number; max_rel_err_cpp: number; max_abs_err_cpp_bps: number; tolerance_rel: number; passed: boolean }
export interface Candidate { name: string; val_pinball: number; size_bytes: number; threads: number; iters: number; load_ms: number; first_us: number; p50_us: number; p95_us: number; p99_us: number; batched_rows_per_s: number; peak_rss_mb: number }
export interface Model extends Candidate {
  parity: Parity | null; arch: string | null; params: N; hp: Record<string, unknown> | null; train_config: Record<string, unknown> | null
  train_seconds: N; history: EpochRow[] | null; created: string | null; code: string | null; config_hash: string | null
  importance: { feature: string; gain: number }[] | null; context: N; horizon: N
}
export interface Models { deployed: string; rule: string; best_statistical: string; frozen_at: string; models: Model[] }

export interface ValMetrics { pinball: N; mae: N; rmse: N; corr: N; coverage: N; width: N }
export interface Experiment {
  id: string; kind: string; dataset: string | null; model: string | null; family: string | null; created: string; code: string | null
  config_hash: string | null; synthetic: boolean; train_seconds: N; params: N; seed: N; n_train: N; checkpoint: string | null; val: ValMetrics | null
}
export interface PretrainRow { objective: string; mode: string; fraction: number; n_labels: number; seed: number; model: string; val_pinball: number; val_mae: number; seconds: number }
export interface ExperimentDetail extends Experiment {
  config: Record<string, unknown>; history?: EpochRow[]; tuning?: { number: number; value: number; params: Record<string, unknown> }[] | Record<string, number>
  hp?: Record<string, unknown>; train_config?: Record<string, unknown>; importance?: { feature: string; gain: number }[]
  hardware?: string; versions?: Record<string, string>; rows?: PretrainRow[]; dropped_groups?: string[]; chosen?: unknown
  context?: number; horizon?: number; n_val?: number; arch?: string; device?: string; data_manifest_hash?: string
}

export interface Boot { a: number; b: number; diff: number; diff_lo: number; diff_hi: number; rel: number; rel_lo: number; rel_hi: number; blocks: number }
export interface Cell { n: number; pinball?: N; mae?: N; rmse?: N; corr?: N; coverage?: N; width?: N; bias?: N }
export interface BoardRow extends ValMetrics {
  model: string; family: string; n: number; missing_targets: number; cells: Record<string, Cell>
  vs_persistence?: Boot; vs_best_statistical?: Boot; by_day?: Record<string, N>
}
export interface SplitEval {
  n: number; days: string[]; leaderboard: BoardRow[]; families: Record<string, { mean: number; sd: number; seeds: number }>
  pairs: Record<string, Boot>; unfillable: Record<string, number>
}
export interface CovWidth { n: number; coverage?: N; width_bps?: N; log_width?: N; pinball?: N }
export interface Calib extends CovWidth {
  by_target: Record<string, CovWidth>; by_asset: Record<string, CovWidth>; by_regime: Record<string, CovWidth>
  local_coverage_mae: N; rolling: { ts: number; key: string; coverage: number }[]
}
export interface RiskPoint { retained: number; error: N }
export interface Selective {
  error_unit: string; width: RiskPoint[]; drift: RiskPoint[]; random: RiskPoint[]
  abstention_rate: number; wide: number; unusual_state: number; error_kept: N; error_abstained: N
}
export interface Evaluation {
  dataset: string; deployed: string; best_statistical: string; targets: string[]; splits: Record<string, SplitEval>
  calibration: Record<string, Record<string, Calib>>; regimes: Record<string, Record<string, Record<string, N>>>
  selective: Record<string, Selective>
  drift: { features: Record<string, Record<string, N>>; threshold: number; score?: Record<string, { p50: number; p95: number; above_threshold: number }> }
  scatter?: Record<string, { y: number; p: number; asset: string; target: string }[]>
  residuals?: Record<string, { edges: number[]; counts: number[]; unit: string }>
}

export interface Paired { mean: N; lo: N; hi: N; parents: number; blocks: number }
export interface PolicyStats {
  parents: number; not_started: number; liquidity_mean: N; liquidity_median: N; liquidity_p95: N; shortfall_mean: N; shortfall_sd: N; shortfall_p95: N
  cvar95_shortfall: N; worst_child: N; completion_mean: N; incomplete: number; mean_delay_s: N
  liquidity_vs_time_sliced: Paired | null; shortfall_vs_time_sliced: Paired | null
}
export interface SimConfig { notional: number; slots: number; duration: number; every: number; latency_ms: number[] }
export interface SimSummary {
  config: SimConfig; deployed: string; best_statistical: string; policies: string[]; slice_notional: number; forecast_notional: number
  limitations: string; scenarios: Record<string, Record<string, PolicyStats>>; fee_scenarios_bps: { hypothetical: boolean; values: number[] }
}
export interface Parent { parent: number; side: number; arrival: number; arrival_mid: N; qty: N; started: boolean }
export interface Decision { policy: number; ts: number; qty: number; remaining: number; cost_now: N; forecast: N; reason: string }
export interface Fill { policy: number; decided: number; executed: number; qty: number; vwap: number; mid: number; cost_bps: number; decision_mid: number }
export interface SimResult {
  latency_ms: number; policy: number; started: boolean; qty: N; filled: N; completion: N; arrival_mid: N; shortfall_bps: N; liquidity_bps: N
  timing_bps: N; vwap: N; worst_child_bps: N; mean_delay_s: N; children: number; side: number; arrival: number
}
export interface Simulation { id: string; policies: string[]; config: SimConfig; results: SimResult[]; decisions: Decision[]; fills: Fill[] }

export interface BenchMeta { [k: string]: unknown }
export interface Engine {
  meta: BenchMeta
  containers: { container: string; events: number; reps: number; median_s: number; min_s: number; events_per_s: number; final_levels: number }[]
  features: { events: number; rows: number; reps: number; median_s: number; min_s: number; events_per_s: number }
  replay: { events: number; samples: number; seconds: number; events_per_s: number; threads: number; peak_rss_mb: number; min_s: number; max_s: number; reps: number }[]
  python_vs_native: { task: string; events: number; python_s: number; native_s: number; note: string; speedup: number }[]
  binding: { single_event_call_us: number; batched_per_event_us: number }
  micro: { name: string; unit: string; median: number; items_per_second?: N; cv?: number }[]
  optimizations: { name: string; metric: string; unit: string; before: number; after: number; correctness: string; kept: boolean }[]
}
export interface InferRow {
  name: string; runtime: string; threads: number; p50_us: number; p95_us: number; p99_us: number; load_ms?: number; first_us?: number
  batched_rows_per_s?: number; peak_rss_mb?: number; size_bytes: number; val_pinball: number; max_rel_err: number; deployed: boolean
}
export interface Benchmarks { engine?: Engine; inference?: { meta: BenchMeta; rows: InferRow[] }; candidates?: Candidate[] }

/** `missing` rows are configured sessions that are not on disk; they carry no other fields. */
export interface QualityRow { session: string; missing?: boolean; samples?: number; valid?: number; rejected_samples?: number; rejected_lines?: number; engine?: Record<string, number>; split?: string; [k: string]: unknown }
export interface Quality { reports: Record<string, QualityRow[]>; splits: Record<string, Record<string, string[]>> }
export interface Manifest {
  file: string; source_url: string; sha256: string; bytes: number; downloaded_at: string; dataset: string; venue?: string; instrument?: string
  kind?: string; date?: string; partition?: string; license?: string; docs?: string
}
export interface Dist { column: string; counts: number[]; edges: number[]; n: number; mean: number; sd: number; p5: number; p50: number; p95: number }
export interface Columns { features: string[]; costs: string[]; labels: string[] }

export interface Job { id: string; template: string; status: string; started: number; finished: N; returncode: N; log_tail: string[] }
export interface Jobs { templates: { id: string; title: string; minutes: number }[]; jobs: Job[] }
export interface SystemMetrics {
  api: { uptime_s: number; requests: Record<string, number>; latency_ms: { p50: number; p95: number; p99: number } }
  process: { rss_mb: number; cpu_percent: number; threads: number }
  host: { cpu_percent: number; memory_percent: number; memory_total_gb: number; disk_free_gb: number }
  live: {
    running: boolean; connected: boolean; messages: number; reconnects: number; sequence_gaps: number; last_error: string | null; last_message_age_s: N
    history: { ts: number; event: string; detail: string }[]; dropped_messages: number; events: Record<string, number>; model_error: string | null; model_note: string | null
    instruments: Record<string, { model: string | null; engine: Record<string, number>; book_valid: boolean; context: number; matured: number; interval_hit_rate: N; last_event_age_s: N }>
  }
  logs: { ts: number; level: string; logger: string; message: string }[]
}
export interface Ready { modes: Record<string, Record<string, boolean>> }

export interface LiveModel { experimental: boolean; note: string | null; candidate: { version: string; assets: string[]; available: boolean; caution: string } | null }
