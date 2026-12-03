import {
  Component,
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useState,
  type JSX,
  type ReactNode,
} from "react"
import { Activity, Footprints, HeartPulse, Moon, PersonStanding, Sun } from "lucide-react"
import type { Camera, Scenario, Stage } from "@/lib/types"
import { estimatePerfusion } from "@/lib/vitals"
import { useBandSimulation } from "@/hooks/useBandSimulation"
import { useSimulatorStore } from "@/store/useSimulatorStore"
import { loadJson, saveJson } from "@/store/storage"
import { cn } from "@/lib/utils"
import { SegmentedControl } from "@/components/SegmentedControl"
import { SceneCanvas } from "@/components/SceneCanvas"
import { HeartRateCard } from "@/components/HeartRateCard"
import { PredictionCard } from "@/components/PredictionCard"
import { PerfusionGauge } from "@/components/PerfusionGauge"
import { BeforeAfterChart } from "@/components/BeforeAfterChart"
import { WatchFace } from "@/components/WatchFace"
import { FAINT_COLLAPSE_AT } from "@/sim/bandSimulator"

const LazyScene3D = lazy(() =>
  import("@/components/scene/Scene3D").then(({ Scene3D }) => ({ default: Scene3D })),
)
type Mode = "faint" | "nofaint"
type NoFaintActivity = Exclude<Scenario, "faint">
type ThemeMode = "light" | "dark"
const HEART_RATE_LOOKBACK_INDEX = -11
const HEART_RATE_RISING_THRESHOLD = 10
const HIGH_HEART_RATE_THRESHOLD = 120
const ELEVATED_HEART_RATE_THRESHOLD = 90
const THEME_STORAGE_KEY = "faintguard.theme"
const DEFAULT_THEME_MODE: ThemeMode = "light"
const FAINT_COLLAPSE_DELAY_MS = FAINT_COLLAPSE_AT * 1000
const SCENARIO_OPTIONS = [
  { value: "faint", label: "Faint" },
  { value: "nofaint", label: "No faint" },
] as const satisfies readonly { readonly value: Mode; readonly label: string }[]
const ACTIVITY_OPTIONS = [
  { value: "stand", label: "Standing", icon: <PersonStanding className="size-4" /> },
  { value: "walk", label: "Walking", icon: <Footprints className="size-4" /> },
  { value: "run", label: "Running", icon: <Activity className="size-4" /> },
] as const satisfies readonly {
  readonly value: NoFaintActivity
  readonly label: string
  readonly icon: JSX.Element
}[]
const SCENE_LABELS = {
  stand: "Standing",
  walk: "Walking",
  run: "Running",
} as const satisfies Record<NoFaintActivity, string>

type CameraCardProps = {
  readonly camera: Camera
  readonly cameraLabel: string
  readonly scenario: Scenario
  readonly scenarioStartedAt: number
}

type SceneLoadBoundaryProps = {
  readonly children: ReactNode
  readonly fallback: ReactNode
}

type SceneLoadBoundaryState = {
  readonly failed: boolean
}

const STAGE_STATUS = {
  normal: {
    label: "Normal",
    badge: "bg-success/10 text-success",
    dot: "bg-success",
  },
  warning: {
    label: "Faint risk",
    badge: "bg-warning/20 text-warning-foreground",
    dot: "bg-warning",
  },
  collapse: {
    label: "Collapse",
    badge: "bg-danger/10 text-danger",
    dot: "bg-danger",
  },
} as const satisfies Record<Stage, { readonly label: string; readonly badge: string; readonly dot: string }>

class SceneLoadBoundary extends Component<SceneLoadBoundaryProps, SceneLoadBoundaryState> {
  state: SceneLoadBoundaryState = { failed: false }

  static getDerivedStateFromError(): SceneLoadBoundaryState {
    return { failed: true }
  }

  componentDidCatch(error: Error): void {
    console.error("Unable to load the 3D scene; using the 2D camera view.", error)
  }

  render(): ReactNode {
    return this.state.failed ? this.props.fallback : this.props.children
  }
}

function isThemeMode(value: unknown): value is ThemeMode {
  return value === "light" || value === "dark"
}

function heartRateTrend(
  current: number,
  tenSecondsAgo: number | undefined,
  stage: Stage | undefined,
): string {
  if (stage === "collapse") return "Dropped after collapse"
  if (tenSecondsAgo === undefined) return "Measuring…"
  const change = current - tenSecondsAgo
  if (change > HEART_RATE_RISING_THRESHOLD) return `Rising fast (+${change} in 10 s)`
  if (change < -HEART_RATE_RISING_THRESHOLD) return `Falling (${change} in 10 s)`
  if (current > HIGH_HEART_RATE_THRESHOLD) return "High: exercise"
  if (current > ELEVATED_HEART_RATE_THRESHOLD) return "Slightly raised"
  return "Resting"
}

function CameraCard({
  camera,
  cameraLabel,
  scenario,
  scenarioStartedAt,
}: CameraCardProps): JSX.Element {
  const [collapsedAt, setCollapsedAt] = useState<number | null>(null)
  const collapseAt = scenarioStartedAt + FAINT_COLLAPSE_DELAY_MS

  useEffect(() => {
    if (scenario !== "faint") {
      setCollapsedAt(null)
      return
    }

    const remainingMs = collapseAt - Date.now()
    if (remainingMs <= 0) {
      setCollapsedAt(collapseAt)
      return
    }

    setCollapsedAt(null)
    const timeoutId = window.setTimeout(() => setCollapsedAt(collapseAt), remainingMs)
    return () => window.clearTimeout(timeoutId)
  }, [collapseAt, scenario])

  const isCollapsed =
    scenario === "faint" &&
    (Date.now() >= collapseAt || collapsedAt === collapseAt)
  const sceneLabel =
    scenario === "faint"
      ? isCollapsed
        ? "Collapse"
        : "Pre-faint"
      : SCENE_LABELS[scenario]
  const dotClass =
    isCollapsed ? "bg-danger" : scenario === "faint" ? "bg-warning" : "bg-success"

  return (
    <div className="h-full rounded-2xl border bg-card p-4 md:p-6">
      <div className="relative aspect-video w-full overflow-hidden rounded-xl border border-border">
        <span className="absolute left-2 top-2 z-10 rounded-full border border-border/70 bg-background/85 px-2 py-1 text-xs font-medium text-foreground shadow-sm backdrop-blur">
          {cameraLabel}
        </span>
        <span className="absolute right-2 top-2 z-10 inline-flex items-center gap-2 rounded-full border border-border/70 bg-background/85 px-2 py-1 text-xs font-medium text-foreground shadow-sm backdrop-blur">
          <span className={cn("size-2 rounded-full", dotClass)} aria-hidden="true" />
          {sceneLabel}
        </span>
        <SceneLoadBoundary
          fallback={
            <SceneCanvas
              camera={camera}
              scenario={scenario}
              scenarioStartedAt={scenarioStartedAt}
            />
          }
        >
          <Suspense
            fallback={
              <div
                className="absolute inset-0 animate-pulse bg-muted"
                aria-label="Loading 3D scene"
              />
            }
          >
            <LazyScene3D camera={camera} />
          </Suspense>
        </SceneLoadBoundary>
      </div>
    </div>
  )
}

/** Runs the wearable simulation and presents its readings, model output and scenario controls. */
export default function Simulator(): JSX.Element {
  useBandSimulation()
  const scenario = useSimulatorStore((state) => state.scenario)
  const scenarioStartedAt = useSimulatorStore((state) => state.scenarioStartedAt)
  const readings = useSimulatorStore((state) => state.readings)
  const history = useSimulatorStore((state) => state.history)
  const prediction = useSimulatorStore((state) => state.prediction)
  const lastChange = useSimulatorStore((state) => state.lastChange)
  const setScenario = useSimulatorStore((state) => state.setScenario)
  const deviceId = useSimulatorStore((state) => state.deviceId)
  const stage = useSimulatorStore((state) => state.prediction?.stage ?? "normal")
  const [themeMode, setThemeMode] = useState<ThemeMode>(() =>
    loadJson(THEME_STORAGE_KEY, DEFAULT_THEME_MODE, isThemeMode),
  )
  const [activity, setActivity] = useState<NoFaintActivity>("stand")
  const handleModeChange = useCallback(
    (nextMode: Mode): void => setScenario(nextMode === "faint" ? "faint" : activity),
    [activity, setScenario],
  )
  const handleActivityChange = useCallback(
    (nextActivity: NoFaintActivity): void => {
      setActivity(nextActivity)
      setScenario(nextActivity)
    },
    [setScenario],
  )

  const mode: Mode = scenario === "faint" ? "faint" : "nofaint"
  const latest = readings.at(-1)
  const stageStatus = STAGE_STATUS[stage]

  useEffect(() => {
    document.documentElement.classList.toggle("dark", themeMode === "dark")
    saveJson(THEME_STORAGE_KEY, themeMode)
  }, [themeMode])

  return (
    <main className="mx-auto max-w-6xl space-y-8 px-4 py-6 md:px-8 md:py-8">
      <header className="sticky top-0 z-30 -mx-4 -mt-6 border-b border-border bg-background/95 px-4 py-4 backdrop-blur md:-mx-8 md:-mt-8 md:px-8">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="grid size-10 place-items-center rounded-xl bg-primary/10 text-primary">
              <HeartPulse className="size-5" aria-hidden="true" />
            </span>
            <div>
              <h1 className="text-lg font-semibold leading-tight">FaintGuard</h1>
              <p className="text-xs text-muted-foreground">Band simulator</p>
            </div>
          </div>
          <div className="flex flex-wrap items-center justify-end gap-2">
            <span className={cn("inline-flex items-center gap-2 rounded-full px-2 py-1 text-xs font-medium", stageStatus.badge)}>
              <span
                className={cn(
                  "size-2 rounded-full",
                  stageStatus.dot,
                  stage !== "normal" && "animate-pulse motion-reduce:animate-none",
                )}
                aria-hidden="true"
              />
              {stageStatus.label}
            </span>
            <span className="inline-flex items-center gap-2 rounded-full border border-border px-2 py-1 text-xs text-muted-foreground">
              <span className="size-2 animate-pulse rounded-full bg-success motion-reduce:animate-none" aria-hidden="true" />
              <span className="font-medium text-foreground">Live</span>
              <span aria-hidden="true">·</span>
              <span>{deviceId}</span>
            </span>
            <button
              type="button"
              aria-label={themeMode === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              aria-pressed={themeMode === "dark"}
              onClick={() => setThemeMode((current) => (current === "dark" ? "light" : "dark"))}
              className="grid size-10 place-items-center rounded-lg border border-border bg-card text-foreground transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
            >
              {themeMode === "dark" ? (
                <Sun className="size-4" aria-hidden="true" />
              ) : (
                <Moon className="size-4" aria-hidden="true" />
              )}
            </button>
          </div>
        </div>
      </header>

      <div className="flex flex-wrap gap-4 rounded-2xl border bg-card p-4 md:gap-6 md:p-6">
        <SegmentedControl<Mode>
          label="Scenario"
          value={mode}
          onChange={handleModeChange}
          options={SCENARIO_OPTIONS}
        />
        <SegmentedControl<NoFaintActivity>
          label="Activity (no faint)"
          value={activity}
          dimmed={mode === "faint"}
          onChange={handleActivityChange}
          options={ACTIVITY_OPTIONS}
        />
      </div>

      <section className="grid grid-cols-1 items-stretch gap-4 md:grid-cols-2 md:gap-6">
        <CameraCard
          camera="third"
          cameraLabel="Third-person"
          scenario={scenario}
          scenarioStartedAt={scenarioStartedAt}
        />
        <CameraCard
          camera="first"
          cameraLabel="First-person"
          scenario={scenario}
          scenarioStartedAt={scenarioStartedAt}
        />
      </section>

      <section className="grid grid-cols-1 items-stretch gap-4 md:grid-cols-[minmax(328px,auto)_minmax(0,1fr)] md:gap-6">
        <div className="flex h-full flex-col rounded-2xl border bg-card p-4 md:p-6">
          <div className="mb-4 flex items-center gap-2">
            <HeartPulse className="size-4 text-primary" aria-hidden="true" />
            <h2 className="text-sm font-medium">Band display</h2>
          </div>
          <div className="flex flex-1 items-center justify-center py-6">
            <WatchFace />
          </div>
        </div>
        <HeartRateCard
          hr={latest?.hr ?? 0}
          ppgAmplitude={latest?.ppgAmplitude ?? 1}
          stage={prediction?.stage ?? "normal"}
          trend={heartRateTrend(
            latest?.hr ?? 0,
            readings.at(HEART_RATE_LOOKBACK_INDEX)?.hr,
            prediction?.stage,
          )}
        />
      </section>

      <section className="grid grid-cols-1 items-stretch gap-4 md:grid-cols-[1.3fr_1fr] md:gap-6">
        <PredictionCard prediction={prediction} />
        <PerfusionGauge perfusion={latest ? estimatePerfusion(latest) : null} />
      </section>

      <BeforeAfterChart history={history} change={lastChange} />
    </main>
  )
}
