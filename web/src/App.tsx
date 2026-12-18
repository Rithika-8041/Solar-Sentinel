import { useEffect, useState } from "react"

import { Checker } from "@/components/checker"
import { loadModel, type Model } from "@/lib/model"

export default function App() {
  const [model, setModel] = useState<Model | null>(null)
  const [problem, setProblem] = useState("")

  useEffect(() => {
    loadModel().then(setModel).catch((error: Error) => setProblem(error.message))
  }, [])

  if (problem) {
    return (
      <main className="mx-auto max-w-xl p-8">
        <h1 className="text-3xl">The models could not be loaded</h1>
        <p className="mt-3 text-lg">{problem}</p>
      </main>
    )
  }
  if (!model) {
    return <main className="grid min-h-svh place-items-center bg-[#3f9be6]"><span className="loader" role="status" aria-label="Loading" /></main>
  }
  return (
    <>
      <main><Checker model={model} /></main>
      <footer className="mx-auto max-w-5xl px-5 py-8 text-sm text-soft">
        Student project. Weather from <a className="underline" href="https://open-meteo.com/">Open-Meteo</a>.
        Trained on data from <a className="underline" href="https://doi.org/10.18434/M3S67G">NIST</a>.
      </footer>
    </>
  )
}
