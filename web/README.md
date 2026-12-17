# SolarSentinel web app

A simple page that answers one question: are these solar panels making the power they should?
The trained models run in the browser, so there is no server to look after.

## Run it

Needs Node.js 22 or newer. From the main SolarSentinel folder:

```bash
python src/export_models.py   # once, after training
python src/export_web.py      # writes web/public/model.json and story.json
cd web
npm install
npm run dev
```

## Structure

This is a shadcn-style project: TypeScript, Tailwind CSS and the `@/` shortcut for `src/`.

```text
src/
├── App.tsx
├── index.css                      colours, fonts and the slider
├── components/
│   ├── checker.tsx                the form, the answer and the 3D picture
│   ├── story.tsx                  the April 2016 example and the limits
│   └── ui/                        reusable pieces; shadcn adds new ones here
│       ├── card.tsx
│       ├── solar-scene.tsx        the 3D house, sun, clouds and panels
│       └── splite.tsx             loads a scene made in Spline
└── lib/
    ├── model.ts                   the sunlight formula, LSTM and GRU
    ├── verdict.ts                 turns numbers into plain words
    └── weather.ts                 places and sunlight from Open-Meteo
```

## Use your own Spline scene

Open `src/components/checker.tsx` and paste your `.splinecode` link into `SPLINE_SCENE_URL`.
It then replaces the built-in house. A Spline scene will not react to the numbers on the page.

## Publish

On Vercel, import the GitHub repository and set **Root Directory** to `web`. Commit
`public/model.json` and `public/story.json` first. Open-Meteo is free for non-commercial use.
