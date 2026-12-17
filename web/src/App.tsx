import { useEffect, useState } from "react"

import { Checker } from "@/components/checker"
import { Story, Trust } from "@/components/story"
import { loadModel, loadStory, type Model, type Story as StoryData } from "@/lib/model"

export default function App() {
  const [model, setModel] = useState<Model | null>(null)
  const [story, setStory] = useState<StoryData | null>(null)
  const [problem, setProblem] = useState("")

  useEffect(() => {
    Promise.all([loadModel(), loadStory()])
      .then(([m, s]) => { setModel(m); setStory(s) })
      .catch((error: Error) => setProblem(error.message))
  }, [])

  if (problem) {
    return (
      <main className="mx-auto max-w-xl p-8">
        <h1 className="text-3xl">The models could not be loaded</h1>
        <p className="mt-3 text-lg">{problem}</p>
      </main>
    )
  }
  if (!model || !story) {
    return <main className="grid min-h-svh place-items-center bg-[#3f9be6]"><span className="loader" role="status" aria-label="Loading" /></main>
  }
  return (
    <>
      <main>
        <Checker model={model} />
        <Story story={story} />
        <Trust trust={story.trust} />
      </main>
      <footer className="mx-auto max-w-5xl px-5 py-8 text-sm text-soft">
        SolarSentinel is a student project. Weather from <a className="underline" href="https://open-meteo.com/">Open-Meteo</a>.
        Example data from the <a className="underline" href="https://doi.org/10.18434/M3S67G">National Institute of Standards and Technology</a>, averaged to 5 minutes.
      </footer>
    </>
  )
}
