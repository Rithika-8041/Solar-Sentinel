/** Places, and sunlight for today and tomorrow, from the free Open-Meteo service. No key is needed. */

export interface Place { name: string; region: string; latitude: number; longitude: number }

export interface Hour { hour: number; irradiance: number; airTemp: number; sunHeight: number }

export interface Today { hours: Hour[]; tomorrow: Hour[]; nowHour: number; utcOffset: number }

export const PLACES: Place[] = [
  { name: "Chennai", region: "India", latitude: 13.08, longitude: 80.27 },
  { name: "Delhi", region: "India", latitude: 28.61, longitude: 77.21 },
  { name: "Jaipur", region: "India", latitude: 26.91, longitude: 75.79 },
  { name: "Dubai", region: "United Arab Emirates", latitude: 25.2, longitude: 55.27 },
  { name: "London", region: "United Kingdom", latitude: 51.51, longitude: -0.13 },
  { name: "Sydney", region: "Australia", latitude: -33.87, longitude: 151.21 },
]

/** Same formula as sun_height() in preprocessing.py: 1 is overhead, 0 is the horizon. */
export function sunHeight(time: Date, latitude: number, longitude: number) {
  const start = Date.UTC(time.getUTCFullYear(), 0, 1)
  const day = Math.floor((time.getTime() - start) / 86_400_000)
  const hour = time.getUTCHours() + time.getUTCMinutes() / 60 + time.getUTCSeconds() / 3600
  const g = ((2 * Math.PI) / 365) * (day + (hour - 12) / 24)
  const equation = 229.18 * (0.000075 + 0.001868 * Math.cos(g) - 0.032077 * Math.sin(g)
    - 0.014615 * Math.cos(2 * g) - 0.040849 * Math.sin(2 * g))
  const declination = 0.006918 - 0.399912 * Math.cos(g) + 0.070257 * Math.sin(g) - 0.006758 * Math.cos(2 * g)
    + 0.000907 * Math.sin(2 * g) - 0.002697 * Math.cos(3 * g) + 0.00148 * Math.sin(3 * g)
  const angle = ((hour * 60 + equation + 4 * longitude) / 4 - 180) * (Math.PI / 180)
  const lat = latitude * (Math.PI / 180)
  return Math.sin(lat) * Math.sin(declination) + Math.cos(lat) * Math.cos(declination) * Math.cos(angle)
}

export async function findPlaces(text: string, signal: AbortSignal): Promise<Place[]> {
  const query = new URLSearchParams({ name: text, count: "5", language: "en" })
  const response = await fetch(`https://geocoding-api.open-meteo.com/v1/search?${query}`, { signal })
  if (!response.ok) throw new Error("search failed")
  const data: { results?: { name: string; admin1?: string; country?: string; latitude: number; longitude: number }[] } =
    await response.json()
  return (data.results ?? []).map((r) => ({
    name: r.name,
    region: [r.admin1, r.country].filter(Boolean).join(", "),
    latitude: r.latitude,
    longitude: r.longitude,
  }))
}

/** Sunlight on panels tilted toward the equator, which is how most are installed. */
export async function getToday(place: Place, signal: AbortSignal): Promise<Today> {
  const query = new URLSearchParams({
    latitude: String(place.latitude),
    longitude: String(place.longitude),
    hourly: "global_tilted_irradiance_instant,temperature_2m",
    tilt: String(Math.round(Math.min(Math.max(Math.abs(place.latitude), 10), 40))),
    azimuth: place.latitude >= 0 ? "0" : "180",
    timezone: "auto",
    forecast_days: "2",
  })
  const response = await fetch(`https://api.open-meteo.com/v1/forecast?${query}`, { signal })
  if (!response.ok) throw new Error("weather failed")
  const data = await response.json()
  const offset: number = data.utc_offset_seconds
  const hours: Hour[] = data.hourly.time.map((text: string, i: number) => {
    const utc = new Date(Date.parse(`${text}:00Z`) - offset * 1000)
    return {
      hour: Number(text.slice(11, 13)),
      irradiance: Math.max(data.hourly.global_tilted_irradiance_instant[i] ?? 0, 0),
      airTemp: data.hourly.temperature_2m[i],
      sunHeight: sunHeight(utc, place.latitude, place.longitude),
    }
  })
  const local = new Date(Date.now() + offset * 1000)
  return { hours: hours.slice(0, 24), tomorrow: hours.slice(24), nowHour: local.getUTCHours(), utcOffset: offset / 3600 }
}
