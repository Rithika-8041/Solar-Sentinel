import { useState } from "react"

import type { Story as StoryData, StoryDay } from "@/lib/model"
import { cn } from "@/lib/utils"

const longDate = (date: string) =>
  new Date(`${date}T12:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "long", timeZone: "UTC" })

function DayChart({ day }: { day: StoryDay }) {
  const W = 540, H = 260, left = 40, bottom = 30, top = 12
  const start = 6, end = 19, max = 260
  const x = (h: number) => left + ((h - start) / (end - start)) * (W - left - 8)
  const y = (kw: number) => top + (1 - kw / max) * (H - top - bottom)
  const points = day.points.filter(([h]) => h >= start && h <= end)
  const both = points.filter((p): p is [number, number, number] => p[2] !== null)
  const expected = points.map(([h, e], i) => `${i ? "L" : "M"}${x(h).toFixed(1)} ${y(e).toFixed(1)}`).join("")
  const real = both.map(([h, , m], i) => `${i ? "L" : "M"}${x(h).toFixed(1)} ${y(m).toFixed(1)}`).join("")
  const gap = both.length ? both.map(([h, e], i) => `${i ? "L" : "M"}${x(h).toFixed(1)} ${y(e).toFixed(1)}`).join("")
    + [...both].reverse().map(([h, , m]) => `L${x(h).toFixed(1)} ${y(m).toFixed(1)}`).join("") + "Z" : ""
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img"
      aria-label={`${longDate(day.date)}: real power was ${Math.max(Math.round(day.loss), 0)}% below what it should have been`}>
      {[0, 100, 200].map((kw) => (
        <g key={kw}>
          <line x1={left} x2={W - 8} y1={y(kw)} y2={y(kw)} stroke="#d5dfea" />
          <text x={left - 8} y={y(kw) + 4} textAnchor="end" fontSize="14" fill="#51637c">{kw}</text>
        </g>
      ))}
      {[6, 9, 12, 15, 18].map((h) => (
        <text key={h} x={x(h)} y={H - 8} textAnchor="middle" fontSize="14" fill="#51637c">{h % 12 || 12} {h < 12 ? "am" : "pm"}</text>
      ))}
      <path d={gap} fill="#bf2f2f" opacity=".16" />
      <path d={expected} fill="none" stroke="#1d4e9e" strokeWidth="2.5" strokeLinejoin="round" />
      <path d={real} fill="none" stroke="#e0662a" strokeWidth="2.5" strokeLinejoin="round" />
    </svg>
  )
}

export function Story({ story }: { story: StoryData }) {
  const firstAlarm = story.days.find((d) => d.alarm)
  const worst = story.days.reduce((a, b) => (b.loss > a.loss ? b : a))
  const [date, setDate] = useState(firstAlarm?.date ?? worst.date)
  const day = story.days.find((d) => d.date === date) ?? worst
  const early = firstAlarm ? Math.round((Date.parse(worst.date) - Date.parse(firstAlarm.date)) / 86_400_000) : 0
  const loss = Math.max(Math.round(day.loss), 0)

  return (
    <section className="mx-auto max-w-5xl px-5 py-16 sm:py-24">
      <h2 className="max-w-2xl text-3xl sm:text-4xl">
        {early > 0 ? `A real problem, spotted ${early} days before it got bad` : "A real problem at a real plant"}
      </h2>
      <p className="mt-3 max-w-2xl text-lg text-soft">
        This is a 271 kW solar plant in the USA in April 2016. Tap a day to see how much power went missing.
      </p>

      <div className="mt-8 grid grid-cols-9 items-end gap-1 sm:gap-2">
        {story.days.map((d) => (
          <button type="button" key={d.date} aria-pressed={d.date === day.date} onClick={() => setDate(d.date)}
            aria-label={`${longDate(d.date)}, ${Math.max(Math.round(d.loss), 0)}% missing${d.alarm ? ", warning given" : ""}`}
            className={cn("flex h-44 flex-col justify-end rounded-xl px-1 pb-2 sm:px-2", d.date === day.date ? "bg-mist" : "hover:bg-mist/60")}>
            <span className="text-xs tabular-nums text-soft sm:text-sm">{Math.max(Math.round(d.loss), 0)}%</span>
            <span className={cn("mt-1 w-full rounded-t-md", d.alarm ? "bg-[#e0662a]" : "bg-line")}
              style={{ height: `${Math.max((Math.max(d.loss, 0) / Math.max(worst.loss, 1)) * 96, 4)}px` }} />
            <span className={cn("mt-2 text-sm", d.date === day.date && "font-bold")}>{Number(d.date.slice(8))}</span>
          </button>
        ))}
      </div>
      <p className="mt-2 flex items-center gap-2 text-sm text-soft">
        <span className="size-3 rounded-sm bg-[#e0662a]" />SolarSentinel gave a warning on this day
      </p>

      <div className="mt-8 grid gap-6 lg:grid-cols-[1fr_17rem] lg:items-center">
        <DayChart day={day} />
        <div>
          <h3 className="text-2xl">{longDate(day.date)}</h3>
          <p className="mt-2 text-lg">
            {loss < 3 ? "Healthy. The two lines nearly match." : `About ${loss}% of the power was missing.`}
            {day.alarm && ` The first warning came at ${day.alarm}.`}
          </p>
          <ul className="mt-4 space-y-1.5 text-soft">
            <li className="flex items-center gap-2.5"><span className="h-1 w-5 rounded bg-cell" />What it should make, kW</li>
            <li className="flex items-center gap-2.5"><span className="h-1 w-5 rounded bg-[#e0662a]" />What it really made, kW</li>
          </ul>
        </div>
      </div>
    </section>
  )
}

export function Trust({ trust }: { trust: StoryData["trust"] }) {
  const missed = Math.round((trust.other_days_with_alarm / trust.other_days) * 100)
  return (
    <section className="bg-mist">
      <div className="mx-auto max-w-5xl px-5 py-14 sm:py-20">
        <h2 className="text-3xl sm:text-4xl">How far can you trust it?</h2>
        <ul className="mt-6 max-w-2xl space-y-4 text-lg">
          <li><strong>It is close at the plant it learned from.</strong> On a year it had never seen, it was off by {trust.home_error.toFixed(1)}% of full power on average.</li>
          <li><strong>It gives false alarms at new places.</strong> At a second plant it caught all {trust.shaded_days_caught === trust.shaded_days ? "" : `${trust.shaded_days_caught} of `}{trust.shaded_days} shaded days, but also warned on {missed}% of days with no recorded shade.</li>
          <li><strong>It finds missing power, not the reason.</strong> Dust, shade and a faulty inverter can look the same.</li>
        </ul>
      </div>
    </section>
  )
}
