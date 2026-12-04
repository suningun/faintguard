import {
  Component,
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useRef,
  useState,
  type JSX,
  type ReactNode,
} from "react"
import { Activity, Footprints, HeartPulse, Maximize, Minimize, Moon, PersonStanding, Sun } from "lucide-react"
import type { Camera, Scenario, Stage } from "@/lib/types"
import { useBandSimulation } from "@/hooks/useBandSimulation"
import { useSimulatorStore } from "@/store/useSimulatorStore"
import { loadJson, saveJson } from "@/store/storage"
import { cn } from "@/lib/utils"
import { SegmentedControl } from "@/components/SegmentedControl"
import { SceneCanvas } from "@/components/SceneCanvas"
import { HeartRateCard } from "@/components/HeartRateCard"
import { PredictionCard } from "@/components/PredictionCard"
import { FirstPersonBand } from "@/components/scene/FirstPersonBand"
import { SCENES, type FaintScene } from "@/sim/sceneMotion"
import { BeforeAfterChart } from "@/components/BeforeAfterChart"
import { WatchFace } from "@/components/WatchFace"
import "./presentation.css"

const LazyScene3D = lazy(() =>
  import("@/components/scene/Scene3D").then(({ Scene3D }) => ({ default: Scene3D })),
)
type Mode = "faint" | "nofaint"
type NoFaintActivity = Exclude<Scenario, "faint">
type ThemeMode = "light" | "dark"
const HEART_RATE_RISING_THRESHOLD = 10
const HIGH_HEART_RATE_THRESHOLD = 120
const ELEVATED_HEART_RATE_THRESHOLD = 90
const THEME_STORAGE_KEY = "faintguard.theme"
const DEFAULT_THEME_MODE: ThemeMode = "light"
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
const FAINT_OPTIONS = [
  { value: "stand-up", label: "Standing up quickly" },
  { value: "stairs", label: "Walking up stairs alone" },
] as const

type CameraCardProps = {
  readonly camera: Camera
  readonly cameraLabel: string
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
): string {
  if (tenSecondsAgo === undefined) return "Measuring…"
  const change = current - tenSecondsAgo
  if (change > HEART_RATE_RISING_THRESHOLD) return `Rising fast (+${change} in 10 s)`
  if (change < -HEART_RATE_RISING_THRESHOLD) return `Falling (${change} in 10 s)`
  if (current > HIGH_HEART_RATE_THRESHOLD) return "High heart rate"
  if (current > ELEVATED_HEART_RATE_THRESHOLD) return "Slightly raised"
  return "Resting"
}

function CameraCard({ camera, cameraLabel }: CameraCardProps): JSX.Element {
  const stage = useSimulatorStore((state) => state.frame.stage)
  const { label, setting } = useSimulatorStore((state) => state.frame.motion)
  return (
    <div className="camera-card min-h-0 rounded-2xl border bg-card p-3 md:p-4">
      <div className="camera-stage relative aspect-video w-full overflow-hidden rounded-xl border border-border bg-muted">
        <div className="pointer-events-none absolute inset-x-2 top-2 z-10 flex flex-wrap items-start justify-between gap-1">
          <span className="rounded-full border border-white/20 bg-slate-950/70 px-2.5 py-1 text-xs font-medium text-white shadow-sm backdrop-blur">
            {cameraLabel}
          </span>
          <span className="inline-flex items-center gap-2 rounded-full border border-white/20 bg-slate-950/70 px-2.5 py-1 text-xs font-medium text-white shadow-sm backdrop-blur">
            <span className={cn("size-2 rounded-full", STAGE_STATUS[stage].dot)} aria-hidden="true" />
            {label}
          </span>
        </div>
        <SceneLoadBoundary fallback={<SceneCanvas camera={camera} />}>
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
        {camera === "first" && <FirstPersonBand />}
        <span className="pointer-events-none absolute bottom-2 left-2 z-10 rounded-full bg-slate-950/65 px-2.5 py-1 text-xs text-white">
          {SCENES[setting].name}
        </span>
      </div>
    </div>
  )
}

/** Runs the wearable simulation and presents its readings, model output and scenario controls. */
export default function Simulator(): JSX.Element {
  useBandSimulation()
  const scenario = useSimulatorStore((state) => state.scenario)
  const frame = useSimulatorStore((state) => state.frame)
  const history = useSimulatorStore((state) => state.history)
  const setScenario = useSimulatorStore((state) => state.setScenario)
  const faintScene = useSimulatorStore((state) => state.faintScene)
  const setFaintScene = useSimulatorStore((state) => state.setFaintScene)
  const panelRef = useRef<HTMLElement>(null)
  const [nativeFullscreen, setNativeFullscreen] = useState(false)
  const [localFullscreen, setLocalFullscreen] = useState(false)
  const fullscreen = nativeFullscreen || localFullscreen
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
  const { stage } = frame
  const heartRate = Math.round(frame.hr)
  const stageStatus = STAGE_STATUS[stage]

  useEffect(() => {
    document.documentElement.classList.toggle("dark", themeMode === "dark")
    saveJson(THEME_STORAGE_KEY, themeMode)
  }, [themeMode])

  useEffect(() => {
    const update = () => setNativeFullscreen(document.fullscreenElement === panelRef.current)
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setLocalFullscreen(false)
    }
    document.addEventListener("fullscreenchange", update)
    window.addEventListener("keydown", escape)
    return () => {
      document.removeEventListener("fullscreenchange", update)
      window.removeEventListener("keydown", escape)
    }
  }, [])

  async function toggleFullscreen() {
    if (nativeFullscreen) {
      await document.exitFullscreen()
    } else if (localFullscreen) {
      setLocalFullscreen(false)
    } else if (panelRef.current?.requestFullscreen) {
      try {
        await panelRef.current.requestFullscreen()
      } catch {
        setLocalFullscreen(true)
      }
    } else {
      setLocalFullscreen(true)
    }
  }

  return (
    <main ref={panelRef} className={cn("simulator-dashboard mx-auto max-w-6xl px-4 py-6 md:px-8 md:py-8", fullscreen && "presentation-mode")}>
      <header className="dashboard-header sticky top-0 z-30 -mx-4 -mt-6 border-b border-border bg-background/95 px-4 py-4 backdrop-blur md:-mx-8 md:-mt-8 md:px-8">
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
            <button
              type="button"
              aria-label={fullscreen ? "Exit fullscreen" : "Enter fullscreen"}
              title={fullscreen ? "Exit fullscreen (Esc)" : "Enter fullscreen"}
              aria-pressed={fullscreen}
              onClick={() => void toggleFullscreen()}
              className="grid size-10 place-items-center rounded-lg border border-border bg-card text-foreground transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {fullscreen ? <Minimize className="size-4" aria-hidden="true" /> : <Maximize className="size-4" aria-hidden="true" />}
            </button>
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

      <div className="dashboard-controls flex flex-wrap gap-x-5 gap-y-2 rounded-2xl border bg-card p-4">
        <SegmentedControl<Mode>
          label="Scenario"
          value={mode}
          onChange={handleModeChange}
          options={SCENARIO_OPTIONS}
        />
        {mode === "nofaint" ? (
          <SegmentedControl<NoFaintActivity>
            label="Activity"
            value={activity}
            onChange={handleActivityChange}
            options={ACTIVITY_OPTIONS}
          />
        ) : (
          <SegmentedControl<FaintScene>
            label="Environment"
            value={faintScene}
            onChange={setFaintScene}
            options={FAINT_OPTIONS}
          />
        )}
      </div>

      <section className="dashboard-cameras grid grid-cols-1 items-stretch gap-4 md:grid-cols-2">
        <CameraCard
          camera="third"
          cameraLabel="Third-person"
        />
        <CameraCard
          camera="first"
          cameraLabel="First-person"
        />
      </section>

      <section className="dashboard-vitals grid grid-cols-1 items-stretch gap-4 md:grid-cols-[minmax(328px,auto)_minmax(0,1fr)]">
        <div className="dashboard-band flex h-full flex-col rounded-2xl border bg-card p-4 md:p-6">
          <div className="mb-4 flex items-center gap-2">
            <HeartPulse className="size-4 text-primary" aria-hidden="true" />
            <h2 className="text-sm font-medium">Band display</h2>
          </div>
          <div className="dashboard-watch flex flex-1 items-center justify-center py-6">
            <WatchFace />
          </div>
        </div>
        <HeartRateCard
          hr={heartRate}
          stage={stage}
          trend={heartRateTrend(heartRate, history.findLast((point) => point.t <= frame.elapsed - 10)?.hr)}
        />
      </section>

      <section className="dashboard-status">
        <PredictionCard stage={stage} activity={frame.motion.activity} setting={frame.motion.setting} eventActive={frame.eventActive} />
      </section>
      <section className="dashboard-history">
        <BeforeAfterChart history={history} scenario={scenario} />
      </section>
    </main>
  )
}
