/** The trained SolarSentinel models, run in the browser. Weights come from export_web.py. */

interface Matrix { shape: number[]; values: number[] }

export interface Model {
  network: { kind: string; weights: Matrix[] }
  scaler: { mean: number[]; scale: number[] }
  formula: { coef: number[]; intercept: number }
  limits: { levels: number[]; values: number[] }
  checks: { x: number[]; y: number }[]
}

export interface Step { irradiance: number; airTemp: number; panelTemp: number; sunHeight: number }

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x))

/** One row times a matrix, plus an optional bias. */
function times(row: number[], m: Matrix, bias?: ArrayLike<number>) {
  const [rows, columns] = m.shape
  const out = new Array<number>(columns).fill(0)
  for (let r = 0; r < rows; r++) {
    const value = row[r]
    for (let c = 0; c < columns; c++) out[c] += value * m.values[r * columns + c]
  }
  if (bias) for (let c = 0; c < columns; c++) out[c] += bias[c]
  return out
}

function lstm(steps: number[][], kernel: Matrix, recurrent: Matrix, bias: Matrix) {
  const units = recurrent.shape[0]
  let h = new Array<number>(units).fill(0)
  let memory = new Array<number>(units).fill(0)
  for (const step of steps) {
    const a = times(step, kernel, bias.values)
    const b = times(h, recurrent)
    const z = a.map((v, i) => v + b[i])
    memory = memory.map((m, i) => sigmoid(z[units + i]) * m + sigmoid(z[i]) * Math.tanh(z[2 * units + i]))
    h = memory.map((m, i) => sigmoid(z[3 * units + i]) * Math.tanh(m))
  }
  return h
}

function gru(steps: number[][], kernel: Matrix, recurrent: Matrix, bias: Matrix) {
  const units = recurrent.shape[0]
  const first = bias.values.slice(0, 3 * units)
  const second = bias.values.slice(3 * units)
  let h = new Array<number>(units).fill(0)
  for (const step of steps) {
    const a = times(step, kernel, first)
    const b = times(h, recurrent, second)
    h = h.map((old, i) => {
      const keep = sigmoid(a[i] + b[i])
      const reset = sigmoid(a[units + i] + b[units + i])
      const fresh = Math.tanh(a[2 * units + i] + reset * b[2 * units + i])
      return keep * old + (1 - keep) * fresh
    })
  }
  return h
}

function runNetwork(model: Model, steps: number[][]) {
  const [kernel, recurrent, bias, w1, b1, w2, b2] = model.network.weights
  const h = (model.network.kind === "lstm" ? lstm : gru)(steps, kernel, recurrent, bias)
  return times(times(h, w1, b1.values).map((v) => Math.max(v, 0)), w2, b2.values)[0]
}

/** Share of rated power from the neural network, given the past hour in 12 steps. */
export function networkShare(model: Model, hour: Step[]) {
  const { mean, scale } = model.scaler
  const steps = hour.map((s) =>
    [s.irradiance, s.airTemp, s.panelTemp, s.sunHeight].map((v, i) => (v - mean[i]) / scale[i]))
  return Math.max(runNetwork(model, steps), 0)
}

/** Share of rated power from the simple sunlight formula. */
export function formulaShare(model: Model, irradiance: number, panelTemp: number) {
  const sun = irradiance / 1000
  const { coef, intercept } = model.formula
  return Math.max(intercept + coef[0] * sun + coef[1] * sun * panelTemp + coef[2] * sun * sun, 0)
}

/** Panels run hotter than the air. This is the usual estimate for panels with air behind them. */
export const estimatePanelTemp = (airTemp: number, irradiance: number) => airTemp + 0.031 * irradiance

async function get<T>(file: string): Promise<T> {
  const response = await fetch(`${import.meta.env.BASE_URL}${file}`)
  if (!response.ok || !response.headers.get("content-type")?.includes("json")) {
    throw new Error(`${file} is missing. In the main project folder, run: python src/export_web.py`)
  }
  return response.json()
}

export async function loadModel() {
  const model = await get<Model>("model.json")
  for (const { x, y } of model.checks) {
    const steps = Array.from({ length: 12 }, (_, i) => x.slice(i * 4, i * 4 + 4))
    if (Math.abs(runNetwork(model, steps) - y) > 1e-3) {
      throw new Error("The neural network does not match the trained one. Run python src/export_web.py again.")
    }
  }
  return model
}

export interface StoryDay { date: string; loss: number; alarm: string | null; points: [number, number, number | null][] }
export interface Story {
  days: StoryDay[]
  trust: { home_error: number; shaded_days: number; shaded_days_caught: number; other_days: number; other_days_with_alarm: number }
}
export const loadStory = () => get<Story>("story.json")
