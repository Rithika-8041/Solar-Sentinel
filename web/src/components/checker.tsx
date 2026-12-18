import { LocateFixed, LoaderCircle, Search } from "lucide-react"
import { type ReactNode, useEffect, useId, useMemo, useState } from "react"

import { type HourPower, LaterToday } from "@/components/later-today"
import { Card } from "@/components/ui/card"
import { SolarScene } from "@/components/ui/solar-scene"
import { SplineScene } from "@/components/ui/splite"
import { estimatePanelTemp, formulaShare, type Model, networkShare, type Step } from "@/lib/model"
import { cn, kw } from "@/lib/utils"
import { judge, type Level } from "@/lib/verdict"
import { findPlaces, getToday, type Hour, type Place, PLACES, type Today } from "@/lib/weather"

/** To use a scene of your own made in Spline, paste its .splinecode link here. */
const SPLINE_SCENE_URL = ""

const VERDICT: Record<Level, { title: string; text: string; color: string }> = {
  none: { title: "", text: "", color: "" },
  dark: { title: "Too dark to judge", text: "Try again when the sun is stronger.", color: "text-soft" },
  good: { title: "Looks fine", text: "Your panels are making about what they should.", color: "text-good" },
  watch: { title: "A bit low", text: "Check again in an hour. If it stays low, look for dust or new shade.", color: "text-watch" },
  low: { title: "Much too low", text: "Check the inverter for a warning, then look for shade, dirt or damage. Leave wiring to an electrician.", color: "text-low" },
  high: { title: "More than expected", text: "Check the system size and the numbers you typed.", color: "text-watch" },
}

const skyWord = (w: number) => w < 200 ? "Dull" : w < 450 ? "Cloudy" : w < 700 ? "Hazy sun" : w < 950 ? "Sunny" : "Very strong sun"
const clock = (hour: number) => `${hour % 12 || 12} ${hour < 12 ? "am" : "pm"}`

function readNumber(text: string) {
  const value = Number(text.replace(",", "."))
  return text.trim() === "" || !Number.isFinite(value) || value < 0 ? null : value
}

function Field({ label, aside, hint, children }: {
  label: string; aside?: ReactNode; hint?: ReactNode; children: (id: string) => ReactNode
}) {
  const id = useId()
  return (
    <div>
      <div className="flex flex-wrap items-baseline justify-between gap-x-3">
        <label htmlFor={id} className="font-semibold">{label}</label>
        {aside && <span className="text-soft">{aside}</span>}
      </div>
      {children(id)}
      {hint && <p className="mt-1.5 text-sm text-soft">{hint}</p>}
    </div>
  )
}

const box = "h-12 w-full rounded-xl border border-line bg-white px-3.5 text-lg tabular-nums placeholder:text-soft/70"

function KwInput({ id, value, onChange, placeholder }: {
  id: string; value: string; onChange: (value: string) => void; placeholder?: string
}) {
  return (
    <div className="relative mt-1.5">
      <input id={id} inputMode="decimal" autoComplete="off" className={cn(box, "pr-12")} value={value}
        placeholder={placeholder} onChange={(e) => onChange(e.target.value)} />
      <span className="pointer-events-none absolute inset-y-0 right-3.5 grid place-items-center text-soft">kW</span>
    </div>
  )
}

function Slider({ id, value, min, max, step = 1, onChange, text }: {
  id?: string; value: number; min: number; max: number; step?: number; onChange: (value: number) => void; text: string
}) {
  const fill = `${((value - min) / Math.max(max - min, 1)) * 100}%`
  return (
    <input id={id} type="range" className="slider" style={{ "--fill": fill } as React.CSSProperties}
      min={min} max={max} step={step} value={value} aria-valuetext={text} onChange={(e) => onChange(Number(e.target.value))} />
  )
}

function PlacePicker({ place, onPick }: { place: Place; onPick: (place: Place) => void }) {
  const id = useId()
  const [text, setText] = useState("")
  const [found, setFound] = useState<Place[] | null>(null)
  const [note, setNote] = useState("")

  useEffect(() => {
    if (text.trim().length < 2) {
      setFound(null)
      return
    }
    const stop = new AbortController()
    const timer = setTimeout(() => {
      findPlaces(text.trim(), stop.signal)
        .then((list) => { setFound(list); setNote(list.length ? "" : "No place found. Check the spelling.") })
        .catch(() => { if (!stop.signal.aborted) setNote("The search did not work. Check your internet connection.") })
    }, 300)
    return () => { clearTimeout(timer); stop.abort() }
  }, [text])

  const pick = (next: Place) => { onPick(next); setText(""); setFound(null); setNote("") }
  const locate = () => {
    setNote("")
    if (!navigator.geolocation) return setNote("Your browser cannot share its location. Search for your town instead.")
    navigator.geolocation.getCurrentPosition(
      ({ coords }) => pick({ name: "Your location", region: "", latitude: coords.latitude, longitude: coords.longitude }),
      () => setNote("Location was not shared. Search for your town instead."),
    )
  }

  return (
    <div>
      <label htmlFor={id} className="block font-semibold">Where are the panels?</label>
      <div className="mt-1.5 flex gap-2">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3.5 top-3.5 size-5 text-soft" aria-hidden />
          <input id={id} className={cn(box, "pl-11 placeholder:text-ink")} value={text} autoComplete="off"
            placeholder={[place.name, place.region].filter(Boolean).join(", ")} onChange={(e) => setText(e.target.value)} />
          {!!found?.length && (
            <ul className="absolute inset-x-0 top-full z-20 mt-1.5 overflow-hidden rounded-xl border border-line bg-white shadow-xl">
              {found.map((p) => (
                <li key={`${p.latitude},${p.longitude}`}>
                  <button type="button" className="w-full px-4 py-2.5 text-left hover:bg-mist focus-visible:bg-mist" onClick={() => pick(p)}>
                    <span className="font-semibold">{p.name}</span> <span className="text-soft">{p.region}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
        <button type="button" onClick={locate} aria-label="Use my location" title="Use my location"
          className="grid size-12 place-items-center rounded-xl border border-line hover:bg-mist">
          <LocateFixed className="size-5" aria-hidden />
        </button>
      </div>
      <div className="mt-2 flex flex-wrap gap-1.5">
        {PLACES.map((p) => (
          <button type="button" key={p.name} onClick={() => pick(p)} aria-pressed={p.name === place.name}
            className={cn("rounded-full px-3 py-1.5 text-sm font-medium",
              p.name === place.name ? "bg-ink text-white" : "bg-mist hover:bg-line")}>
            {p.name}
          </button>
        ))}
      </div>
      <p role="status" className="text-sm text-low empty:hidden">{note}</p>
    </div>
  )
}

/** The past hour in 12 steps. Weather is hourly, so the steps between are filled in evenly. */
function pastHour(today: Today, index: number): Step[] {
  const now = today.hours[index]
  const before = today.hours[Math.max(index - 1, 0)]
  return Array.from({ length: 12 }, (_, i) => {
    const t = (i + 1) / 12
    const mix = (a: number, b: number) => a + (b - a) * t
    const irradiance = mix(before.irradiance, now.irradiance)
    const airTemp = mix(before.airTemp, now.airTemp)
    return { irradiance, airTemp, panelTemp: estimatePanelTemp(airTemp, irradiance), sunHeight: mix(before.sunHeight, now.sunHeight) }
  })
}

function useStored(key: string) {
  const [value, setValue] = useState<number | null>(() => {
    try { return Number(localStorage.getItem(key)) || null } catch { return null }
  })
  const save = (next: number | null) => {
    setValue(next)
    try {
      if (next === null) localStorage.removeItem(key)
      else localStorage.setItem(key, String(next))
    } catch { /* Private windows may refuse storage. The value still works until the page closes. */ }
  }
  return [value, save] as const
}

export function Checker({ model }: { model: Model }) {
  const [source, setSource] = useState<"place" | "own">("place")
  const [place, setPlace] = useState(PLACES[0])
  const [today, setToday] = useState<Today | null>(null)
  const [problem, setProblem] = useState("")
  const [attempt, setAttempt] = useState(0)
  const [hour, setHour] = useState(12)
  const [ownSun, setOwnSun] = useState(800)
  const [ownTemp, setOwnTemp] = useState(30)
  const [size, setSize] = useState("5")
  const [making, setMaking] = useState("")
  const [normal, setNormal] = useStored("solarsentinel-normal")

  useEffect(() => {
    const stop = new AbortController()
    setToday(null)
    setProblem("")
    getToday(place, stop.signal)
      .then((data) => {
        const bright = data.hours.filter((h) => h.irradiance > 0).map((h) => h.hour)
        setToday(data)
        setHour(Math.min(Math.max(data.nowHour, bright[0] ?? 12), bright.at(-1) ?? 12))
      })
      .catch(() => { if (!stop.signal.aborted) setProblem("Today's sunlight could not be loaded.") })
    return () => stop.abort()
  }, [place, attempt])

  const bright = useMemo(() => today?.hours.filter((h) => h.irradiance > 0) ?? [], [today])
  const reading = source === "place" ? today?.hours.find((h) => h.hour === hour) : undefined
  const irradiance = source === "place" ? reading?.irradiance : ownSun
  const airTemp = source === "place" ? reading?.airTemp : ownTemp

  const capacity = readNumber(size)
  const measured = readNumber(making)
  const sizeOk = capacity !== null && capacity > 0
  const tooMuch = sizeOk && measured !== null && measured > capacity * 1.5
  const ready = irradiance !== undefined && airTemp !== undefined && sizeOk
  const share = ready ? formulaShare(model, irradiance, estimatePanelTemp(airTemp, irradiance)) : 0
  const plain = share * (capacity ?? 0)
  const expected = plain * (normal ?? 1)
  const level = ready && !tooMuch ? judge(expected, measured, irradiance, source === "place", normal !== null) : "none"
  const ratio = measured !== null && expected > 0 && !tooMuch ? measured / expected : null
  const working = ratio === null || level === "dark" ? 8 : Math.round(Math.min(ratio, 1) * 8)
  const network = source === "place" && today && reading
    ? networkShare(model, pastHour(today, today.hours.indexOf(reading))) * (capacity ?? 0) : null

  const powerFor = (hours: Hour[]): HourPower[] => hours.filter((h) => h.irradiance > 0).map((h) => ({
    ...h, power: formulaShare(model, h.irradiance, estimatePanelTemp(h.airTemp, h.irradiance)) * (capacity ?? 0) * (normal ?? 1),
  }))
  const later = source === "place" && today && sizeOk
  const moreToday = bright.some((h) => h.hour > (today?.nowHour ?? 24))

  const first = bright[0]?.hour ?? 6
  const last = bright.at(-1)?.hour ?? 18
  const height = source === "place" ? (reading?.sunHeight ?? 0.6) : 0.75
  const travel = source === "place" ? ((hour - first) / Math.max(last - first, 1)) * 2 - 1 : -0.35
  const clear = 1050 * Math.max(height, 0.05) ** 0.8
  const cloud = irradiance === undefined ? 0 : Math.min(Math.max(1 - irradiance / clear, 0), 1)
  const tone = height < 0.12 ? "from-[#2b3f6b] to-[#f2a26a]" : cloud > 0.45 ? "from-[#587896] to-[#dfe8ef]" : "from-[#2c7fcb] to-[#d3ecff]"

  return (
    <>
    <section className={cn("relative overflow-hidden bg-linear-to-b transition-colors lg:min-h-svh", tone)}>
      <div className="relative h-[42svh] min-h-72 pt-10 lg:absolute lg:inset-x-0 lg:top-0 lg:h-svh lg:pt-0">
        {SPLINE_SCENE_URL
          ? <SplineScene scene={SPLINE_SCENE_URL} className="size-full" />
          : <SolarScene className="size-full" sunHeight={height} sunTravel={travel} cloud={cloud}
              output={ratio === null ? share : share * Math.min(ratio, 1)} working={working} />}
      </div>

      <header className="pointer-events-none absolute inset-x-0 top-0 px-5 pt-3 lg:px-8 lg:pt-6">
        <h1 aria-label="SolarSentinel"
          className="font-display text-[3.35rem] leading-none font-extrabold tracking-[-0.045em] text-white drop-shadow-[0_3px_14px_rgba(16,35,63,.35)] lg:text-[4.95rem]">
          <span aria-hidden>
            S<span className="mx-[0.03em] inline-block size-[0.56em] rounded-full bg-sun shadow-[0_0_0.35em_rgba(255,197,51,.9)]" />larSentinel
          </span>
        </h1>
      </header>

      <div className="pointer-events-none relative px-3 pb-3 lg:w-[35rem] lg:px-8 lg:pt-36 lg:pb-10">
        <Card className="pointer-events-auto p-5 shadow-2xl shadow-ink/20 sm:p-7">
          <h2 className="text-2xl leading-tight sm:text-[1.7rem]">Are your solar panels OK?</h2>

          <div className="mt-5 grid grid-cols-2 gap-1 rounded-2xl bg-mist p-1" role="group" aria-label="Where the sunlight reading comes from">
            {([["place", "Pick a place"], ["own", "Type my readings"]] as const).map(([key, label]) => (
              <button type="button" key={key} aria-pressed={source === key} onClick={() => setSource(key)}
                className={cn("h-11 rounded-xl font-semibold", source === key ? "bg-white shadow-sm" : "text-soft hover:text-ink")}>
                {label}
              </button>
            ))}
          </div>

          <div className="mt-5 space-y-4">
            {source === "place" ? (
              <>
                <PlacePicker place={place} onPick={setPlace} />
                {problem ? (
                  <p role="alert" className="rounded-xl bg-mist p-3.5">
                    {problem} Check your internet connection, or type your own readings.{" "}
                    <button type="button" className="font-semibold text-cell underline" onClick={() => setAttempt((n) => n + 1)}>Try again</button>
                  </p>
                ) : reading ? (
                  <Field label={`Time today: ${clock(hour)}${today?.nowHour === hour ? " (now)" : ""}`}
                    aside={<>{skyWord(reading.irradiance)}, {Math.round(reading.airTemp)} °C{today && hour > today.nowHour ? " forecast" : ""}</>}>
                    {(id) => <Slider id={id} value={hour} min={first} max={last} onChange={setHour} text={clock(hour)} />}
                  </Field>
                ) : today ? (
                  <p className="text-soft">There is no daylight here today.</p>
                ) : (
                  <p role="status" className="flex items-center gap-2 text-soft"><LoaderCircle className="size-5 animate-spin" aria-hidden />Loading today's sunlight</p>
                )}
              </>
            ) : (
              <>
                <Field label={`Sunlight on the panels: ${ownSun} W/m²`} aside={skyWord(ownSun)}>
                  {(id) => <Slider id={id} value={ownSun} min={0} max={1200} step={10} onChange={setOwnSun} text={`${ownSun} watts per square metre`} />}
                </Field>
                <Field label={`Air temperature: ${ownTemp} °C`}>
                  {(id) => <Slider id={id} value={ownTemp} min={-10} max={50} onChange={setOwnTemp} text={`${ownTemp} degrees`} />}
                </Field>
              </>
            )}
            <div className="grid grid-cols-2 gap-3">
              <Field label="System size" hint={sizeOk ? `About ${Math.max(Math.round(capacity / 0.4), 1)} panels` : "Type a number above 0"}>
                {(id) => <KwInput id={id} value={size} onChange={setSize} />}
              </Field>
              <Field label="Making right now" hint="From your inverter or app">
                {(id) => <KwInput id={id} value={making} onChange={setMaking} placeholder="Optional" />}
              </Field>
            </div>
          </div>

          <div className="mt-5 border-t border-line pt-4" aria-live="polite">
            {tooMuch ? (
              <p className="text-lg">That is more than a {size} kW system can make. If your app shows watts, divide by 1,000.</p>
            ) : ready ? (
              <>
                {level !== "none" && <p className={cn("font-display text-4xl font-bold tracking-tight", VERDICT[level].color)}>{VERDICT[level].title}</p>}
                <p className={cn("text-lg", level !== "none" && "mt-1.5")}>
                  In this sunlight, it should make about <strong className="whitespace-nowrap">{kw(expected)}</strong>
                  {measured === null ? "." : <>. You have <strong className="whitespace-nowrap">{kw(measured)}</strong>.</>}
                </p>
                {level !== "none" && <p className="mt-1 text-soft">{VERDICT[level].text}</p>}
                {(level === "watch" || level === "low") && (
                  <p className="mt-1 text-sm text-soft">{working} of 8 panels are lit to show your power, not which one is faulty.</p>
                )}
                {normal !== null ? (
                  <p className="mt-3 text-sm text-soft">Adjusted to your system. <button type="button" className="font-semibold text-cell underline" onClick={() => setNormal(null)}>Undo</button></p>
                ) : ratio !== null && ratio > 0.5 && ratio < 1.3 && level !== "dark" && (
                  <button type="button" className="mt-3 text-left text-sm font-semibold text-cell underline" onClick={() => setNormal(ratio)}>
                    My panels are healthy right now. Use this as their normal.
                  </button>
                )}
                {later && <a href="#later" className="mt-3 block w-fit font-semibold text-cell underline">See {moreToday ? "later today" : "tomorrow"}</a>}
                <details className="mt-4 text-sm text-soft">
                  <summary className="font-semibold text-ink">How was this worked out?</summary>
                  <div className="mt-2 space-y-2">
                    <p>We take sunlight ({Math.round(irradiance)} W/m²) and an estimated panel temperature ({Math.round(estimatePanelTemp(airTemp, irradiance))} °C), then use a formula learned from two years of real solar data.</p>
                    {network !== null && <p>Our neural network, which looks at the past hour, says {kw(network)}. We show the formula because it gave fewer false alarms at a plant it had never seen.</p>}
                    <p>{source === "place"
                      ? "Sunlight comes from a weather service, not a sensor on your roof, so a nearby cloud can be missed. It assumes the panels face the equator."
                      : "The sunlight reading must be taken at the same angle as the panels."}</p>
                  </div>
                </details>
              </>
            ) : <p className="text-soft">{sizeOk ? "Waiting for a sunlight reading." : "Enter your system size to see what it should make."}</p>}
          </div>
        </Card>
      </div>
    </section>
    {later && <LaterToday place={place.name === "Your location" ? "your area" : place.name} today={powerFor(today.hours)}
      tomorrow={powerFor(today.tomorrow)} nowHour={today.nowHour} capacity={capacity} />}
    </>
  )
}
