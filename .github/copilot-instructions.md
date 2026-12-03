# FaintGuard web — rules for AI agents

## Project
Frontend-only demo for fainting early warning. No backend.
View: #/simulator is the single-page band simulator.

## Stack
Vite, React 19, TypeScript, Tailwind v4 + shadcn/ui, React Router (hash), Zustand, Recharts, lucide-react.
Model: faintguard_int8.tflite via LiteRT.js later; until then src/model/fallback.ts.

## Structure (do not move files)
src/lib types + helpers · src/sim signal generator · src/model prediction · src/store state + storage
src/components UI pieces · src/hooks · src/views one file per route

## Rules
- Every reading/prediction uses the types in src/lib/types.ts. Change types there first.
- Predictions only go through src/model/predict.ts.
- Wrap localStorage and model loading in try/catch with a fallback.
- No secrets, no new dependencies without asking.
- Use theme tokens (bg-card, text-muted-foreground, success/warning/danger, chart-1..3). No hardcoded colors in components.
- Medical numbers (thresholds, advice text) change only when a human asks.

## Done means
npx tsc -b && npm run lint && npm run build all pass.