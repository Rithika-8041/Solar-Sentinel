import { cn, kw } from "@/lib/utils"
import type { Hour } from "@/lib/weather"

export interface HourPower extends Hour { power: number }

const clock = (hour: number) => `${hour % 12 || 12} ${hour < 12 ? "am" : "pm"}`
const short = (value: number) => value.toFixed(value >= 10 ? 0 : 1)

/** Expected power for each daylight hour. After sunset it shows tomorrow instead. */
export function LaterToday({ place, today, tomorrow, nowHour, capacity }: {
  place: string; today: HourPower[]; tomorrow: HourPower[]; nowHour: number; capacity: number
}) {
  const left = today.filter((h) => h.hour > nowHour)
  const isToday = left.length > 0
  const hours = isToday ? today : tomorrow
  const ahead = isToday ? left : tomorrow
  if (!ahead.length) return null

  const best = ahead.reduce((a, b) => (b.power > a.power ? b : a))
  const energy = ahead.reduce((sum, h) => sum + h.power, 0)     // one value per hour, so kW adds up to kWh
  const top = Math.max(...hours.map((h) => h.power), capacity / 2)
  const passed = isToday && left.length < today.length

  return (
    <section id="later" className="mx-auto max-w-5xl scroll-mt-4 px-5 py-14 sm:py-20">
      <h2 className="text-3xl sm:text-4xl">{isToday ? "Later today" : "Tomorrow"} in {place}</h2>
      <p className="mt-3 max-w-2xl text-lg">
        Your panels should make about <strong>{energy.toFixed(energy >= 10 ? 0 : 1)} kWh</strong>{isToday ? " more before sunset" : ""}.
        The best hour is <strong className="whitespace-nowrap">{clock(best.hour)}</strong>, at about <strong className="whitespace-nowrap">{kw(best.power)}</strong>.
      </p>

      <ol className="mt-8 flex items-end gap-1 sm:gap-2" aria-label="Expected power for each hour, in kilowatts">
        {hours.map((h) => {
          const over = isToday && h.hour <= nowHour
          const now = isToday && h.hour === nowHour
          return (
            <li key={h.hour} className="flex min-w-0 flex-1 flex-col items-center">
              <span className={cn("text-xs tabular-nums sm:text-base", over ? "text-soft" : "font-semibold")}>{short(h.power)}</span>
              <span className={cn("mt-1 w-full max-w-14 rounded-t-md", over ? "bg-line" : "bg-cell")}
                style={{ height: `${Math.max((h.power / top) * 180, 3)}px` }} />
              <span className={cn("mt-2 text-center text-xs leading-tight sm:text-sm", now ? "font-bold" : "text-soft")}>
                {h.hour % 12 || 12}<br />{now ? "now" : h.hour < 12 ? "am" : "pm"}
              </span>
            </li>
          )
        })}
      </ol>

      <ul className="mt-5 flex flex-wrap gap-x-6 gap-y-1.5 text-soft">
        <li className="flex items-center gap-2"><span className="size-3 rounded-sm bg-cell" />Expected power, kW</li>
        {passed && <li className="flex items-center gap-2"><span className="size-3 rounded-sm bg-line" />Already passed</li>}
      </ul>
      <p className="mt-4 max-w-2xl text-soft">This uses the weather forecast, so it will change if the clouds do.</p>
    </section>
  )
}
