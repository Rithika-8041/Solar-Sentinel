/** Turns a comparison into plain words. */

export type Level = "none" | "dark" | "good" | "watch" | "low" | "high"

/**
 * How far below the estimate still counts as fine, and when it becomes clearly low.
 * These are rules of thumb. At the independent plant we tested, healthy output was about 15%
 * below the unadjusted estimate, so a new plant gets more room until it has been adjusted.
 */
function room(fromWeather: boolean, adjusted: boolean) {
  if (fromWeather) return adjusted ? [0.2, 0.4] : [0.3, 0.5]
  return adjusted ? [0.1, 0.25] : [0.2, 0.35]
}

export function judge(expected: number, measured: number | null, irradiance: number,
  fromWeather: boolean, adjusted: boolean): Level {
  if (irradiance < 200) return "dark"
  if (measured === null) return "none"
  const loss = 1 - measured / expected
  const [fine, low] = room(fromWeather, adjusted)
  if (loss < -0.3) return "high"
  if (loss <= fine) return "good"
  return loss <= low ? "watch" : "low"
}
