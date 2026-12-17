# FaintGuard

FaintGuard is a browser-based wearable demo that replays recorded heartbeats alongside a character animation, watch display, and rolling heart-rate chart.

The app runs locally in the browser and does not require a backend. It uses bundled recordings and scripted alert timing; it does not load or execute the Python Isolation Forest in the repository root. It is a demonstration, not a medical device or a substitute for professional advice.

## Features

- **Faint** replays two candidate events from the tilt-test recordings. Choose **Standing up quickly** to see the wearer get dizzy and lower themself to a rug after the watch warning, or **Walking up stairs alone** to see them stop, grab the rail, and sit on a step. Each clip contains 15 seconds of lead-in, the flagged interval, and 15 seconds of recovery.
- **No faint** pairs a sunset shore, park trail, and running track with three looping [WildPPG](https://siplab.org/projects/WildPPG) excerpts. The clips were selected using accelerometer intensity and cadence. The activity labels describe the demo poses.
- Both camera views, the band display, and heart rate fit on one screen in fullscreen. Press Esc to exit.
- The ECG-derived heart rate and schematic pulse follow the same timeline as the animation. The rolling chart shades flagged intervals as they play.

## Get started

Requirements: Node.js 22.22 or newer compatible with Vite, and npm. From the repository root:

```sh
cd web
npm ci
npm run dev
```

Open the local URL printed by Vite.

## Replay data

The small `src/sim/recordings.json` asset ships with the demo. Its source metadata identifies the recorded windows. A four-second bridge eases the pulse cadence between clips and at loop boundaries. The tilt flags mark sustained changes detected in the recordings. The demo places the band warning five seconds before each flag to show how the wearer can respond. The WildPPG clips were screened using chest ECG and the same sustained heart-rate rule.

To rebuild the asset, run `python scripts/build_replays.py` from `web` with NumPy and SciPy installed. The script reads the original tilt CSVs in the sibling project `../../faint_alert/data/tilt-data` and the WildPPG MAT files in `../data/WildPPG/data`. These original recordings and legacy ECG processing helpers are optional external inputs, not included in this checkout; running the app uses the already bundled replay asset. It converts the selected WildPPG ECG and baseline excerpts to temporary timestamped CSVs before screening them.

## Project commands

| Command | Description |
| --- | --- |
| `npm run dev` | Start the Vite development server. |
| `npm run build` | Type-check the project and create a production build in `dist/`. |
| `npm run lint` | Run Oxlint. |
| `npm run preview` | Preview the production build locally. |

## Frontend architecture

### Stack

- **React 19 and TypeScript** provide the component UI and typed simulation data.
- **Vite** runs the development server and production build; **Oxlint** checks the source.
- **React Router** uses hash routing, with `/` redirecting to `#/simulator`.
- **Tailwind CSS** styles the interface; **Zustand** holds the live simulator state.
- **Recharts** renders the rolling graph. **Three.js** and React Three Fiber power the 3D camera scenes.
- **Lucide React** supplies the interface icons.

### Data flow

1. [src/views/Simulator.tsx](./src/views/Simulator.tsx) selects a replay track and composes the watch, vital-sign, status, and chart cards.
2. [src/sim/replay.ts](./src/sim/replay.ts) derives rate and pulse timing from recorded ECG beats. It also maps the event windows onto the wearable status and scene animation.
3. [src/store/useSimulatorStore.ts](./src/store/useSimulatorStore.ts) owns the replay clock. The graph and cards read published samples, and both camera scenes and the pulse animation sample the same clock per frame.
4. Each camera lazy-loads the 3D scene and uses the 2D canvas view if WebGL is unavailable. The scenery and outfits are built from procedural geometry. Both renderers use the movement and pose timing in [src/sim/sceneMotion.ts](./src/sim/sceneMotion.ts).

### Source map

- [src/main.tsx](./src/main.tsx) — mounts the React application and global styles.
- [src/App.tsx](./src/App.tsx) — defines the hash routes and simulator redirect.
- [src/lib/](./src/lib/) — shared types, vital calculations, advice, and utilities.
- [src/store/](./src/store/) — Zustand state and safe browser-storage helpers.
- [src/components/](./src/components/) — reusable simulator cards, watch display, chart, and 2D camera fallback.
- [src/components/scene/](./src/components/scene/) — 3D character, camera rig, environments, and scene wrapper.
# faintguard

Replay source attribution and data terms are recorded in [the data-source notes](../docs/data_sources.md). Environment asset credits are in [public/env/CREDITS.md](public/env/CREDITS.md).
