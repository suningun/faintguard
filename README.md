# FaintGuard

FaintGuard is a browser-based simulator for a wearable band. Explore activity and faint-risk scenarios while viewing simulated heart-rate and PPG readings, prediction output, perfusion, and a before/after comparison.

The app runs locally in the browser and does not require a backend. It is a demonstration, not a medical device or a substitute for professional advice.

## Features

- Switch between standing, walking, and running, or run a faint scenario through its warning and collapse stages.
- View the simulation from third-person and first-person camera panels, alongside a live watch display.
- Explore a warm city-sidewalk scene with moving street scenery and a 2D canvas fallback when WebGL or the 3D character model is unavailable.
- Review heart-rate, PPG, prediction, perfusion, and before/after readings.

## Get started

Requirements: Node.js and npm.

```sh
npm ci
npm run dev
```

Open the local URL printed by Vite.

## Project commands

| Command | Description |
| --- | --- |
| `npm run dev` | Start the Vite development server. |
| `npm run build` | Type-check the project and create a production build in `dist/`. |
| `npm run lint` | Run Oxlint. |
| `npm run preview` | Preview the production build locally. |

## Scene assets

The 3D character is loaded from `public/models/character.glb`. It should contain a body mesh and the animation clips `Idle`, `Walk`, `Run`, `DizzyIdle`, and `Fall`. If WebGL is unavailable or the character cannot be loaded, the camera panels use the 2D scene fallback.

City textures, the street HDRI, and the street-lamp model are in [public/env/street/](./public/env/street/). Their sources and licenses are listed in [public/env/CREDITS.md](./public/env/CREDITS.md).

## Frontend architecture

### Stack

- **React 19 and TypeScript** provide the component UI and typed simulation data.
- **Vite** runs the development server and production build; **Oxlint** checks the source.
- **React Router** uses hash routing, with `/` redirecting to `#/simulator`.
- **Tailwind CSS** styles the interface; **Zustand** holds the live simulator state.
- **Recharts** renders the before/after graph, while **Three.js**, React Three Fiber, and Drei power the 3D camera scenes.
- **Lucide React** supplies the interface icons.

### Data flow

1. [src/views/Simulator.tsx](./src/views/Simulator.tsx) provides scenario controls and composes the watch, vital-sign, prediction, perfusion, and chart cards.
2. [src/hooks/useBandSimulation.ts](./src/hooks/useBandSimulation.ts) generates a reading each second using [src/sim/bandSimulator.ts](./src/sim/bandSimulator.ts), then sends the reading window to [src/model/predict.ts](./src/model/predict.ts).
3. The prediction result and readings update [src/store/useSimulatorStore.ts](./src/store/useSimulatorStore.ts). The store keeps a rolling 60-second model input window and three-minute chart history; UI components subscribe to the state they need.
4. `predict()` currently delegates to the rule-based [src/model/fallback.ts](./src/model/fallback.ts). It is the single integration point for future LiteRT inference.
5. Each camera panel lazy-loads the 3D scene. The scene uses the character model and moving city world; it falls back to the 2D canvas when WebGL or the character asset is unavailable.

### Source map

- [src/main.tsx](./src/main.tsx) — mounts the React application and global styles.
- [src/App.tsx](./src/App.tsx) — defines the hash routes and simulator redirect.
- [src/lib/](./src/lib/) — shared types, vital calculations, advice, and utilities.
- [src/store/](./src/store/) — Zustand state and safe browser-storage helpers.
- [src/components/](./src/components/) — reusable simulator cards, watch display, chart, and 2D camera fallback.
- [src/components/scene/](./src/components/scene/) — 3D character, camera rig, city world, and scene wrapper.
# faintguard
