/** Plain-language text for every code the API can emit. Unknown codes are shown as they are, never hidden. */
const ABSTAIN: Record<string, string> = {
  interval_too_wide: 'The prediction interval is wider than 95% of intervals seen on calibration data.',
  unusual_market_state: 'Spread, volatility, depth or trading activity is far from the training data.',
  stale_data: 'No market event has arrived for more than 10 seconds.',
  few_matured_outcomes: 'Fewer than 50 forecast times have been checked against outcomes (about five minutes), so live calibration is not established.',
}
const ABSTAIN_SHORT: Record<string, string> = {
  interval_too_wide: 'Interval too wide', unusual_market_state: 'Unusual market state', stale_data: 'Stale data', few_matured_outcomes: 'Too few matured outcomes',
}
export const abstainText = (code: string): string => ABSTAIN[code] ?? code.replaceAll('_', ' ')
export const abstainShort = (code: string): string => ABSTAIN_SHORT[code] ?? code.replaceAll('_', ' ')

export type Action = 'execute' | 'more' | 'less' | 'none'
const DECISION: Record<string, { label: string; text: string; symbol: string }> = {
  immediate: { label: 'Immediate', text: 'Policy submits the whole remaining quantity at arrival.', symbol: 'circle' },
  scheduled: { label: 'Scheduled slice', text: 'Even slice. No forecast adjustment was applied.', symbol: 'circle' },
  cheap_now: { label: 'Cheaper now', text: 'Forecast cost is above the current cost, so the slice was enlarged.', symbol: 'triangle-up' },
  expensive_now: { label: 'Deferred', text: 'Forecast cost is below the current cost, so part of the slice was deferred.', symbol: 'triangle-down' },
  abstained: { label: 'Model abstained', text: 'The model abstained, so the policy fell back to an even slice.', symbol: 'x' },
  no_forecast: { label: 'No forecast', text: 'No recent forecast was available, so the policy used an even slice.', symbol: 'circle-open' },
  final_slot: { label: 'Final slot', text: 'Last slot of the schedule. All remaining quantity was submitted.', symbol: 'square' },
  sweep: { label: 'Sweep', text: 'Visible depth ran out earlier. The unfilled remainder was retried.', symbol: 'diamond' },
  book_invalid: { label: 'Book invalid', text: 'The recorded book was unusable, so nothing was submitted.', symbol: 'cross' },
}
export const decisionInfo = (code: string) => DECISION[code] ?? { label: code.replaceAll('_', ' '), text: code.replaceAll('_', ' '), symbol: 'circle' }

/** Which script produces a missing artifact. The API names the file; this adds the step. */
export function producer(detail: string, mode: string): string | null {
  const real: [RegExp, string][] = [
    [/selection|calibration|model unavailable|stored forecasts/, 'scripts/select_model.py, then scripts/predict.py and scripts/evaluate.py'],
    [/metrics\//, 'scripts/evaluate.py'],
    [/simulat/, 'scripts/simulate.py'],
    [/data.quality/, 'scripts/prepare_data.py'],
    [/benchmark/, 'scripts/benchmark.py'],
  ]
  const hit = real.find(([re]) => re.test(detail))
  if (!hit) return null
  return mode === 'synthetic' && !/benchmark/.test(detail) ? 'scripts/smoke.py' : hit[1]
}
