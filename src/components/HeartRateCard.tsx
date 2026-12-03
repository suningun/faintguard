import { useEffect, useLayoutEffect, useRef, useState, type JSX } from "react"
import { ArrowDownRight, ArrowUpRight, HeartPulse, Minus } from "lucide-react"
import type { Stage } from "@/lib/types"
import { cn } from "@/lib/utils"

type HeartRateCardProps = {
  readonly hr: number
  readonly ppgAmplitude: number
  readonly stage: Stage
  readonly trend: string
}

const WIDTH = 300
const HEIGHT = 110
const SAMPLES = 150 // 1.5 s of waveform at 100 samples/s
const SAMPLE_RATE = 100
const MAX_FRAME_DELTA_SECONDS = 0.1
const BEAT_FLASH_DURATION_MS = 120
const SECONDS_PER_MINUTE = 60
const WAVEFORM_BASELINE = 95
const WAVEFORM_AMPLITUDE = 80
const GRID_SPACING = 30
const MINIMUM_SAMPLE_STEPS = 1
const GRID_OPACITY = 0.45
const GRID_LINE_WIDTH = 1
const WAVEFORM_LINE_WIDTH = 2
const OPAQUE_ALPHA = 1
const MAIN_PEAK_PHASE = 0.15
const MAIN_PEAK_WIDTH = 0.06
const SECONDARY_PEAK_WEIGHT = 0.35
const SECONDARY_PEAK_PHASE = 0.42
const SECONDARY_PEAK_WIDTH = 0.08

type TrendKind = "rising" | "falling" | "steady"

/** One heartbeat of a PPG wave: main peak plus the smaller second (dicrotic) bump. */
function pulseShape(phase: number): number {
  const normalizedPhase = phase % 1
  return (
    Math.exp(-(((normalizedPhase - MAIN_PEAK_PHASE) / MAIN_PEAK_WIDTH) ** 2)) +
    SECONDARY_PEAK_WEIGHT *
      Math.exp(-(((normalizedPhase - SECONDARY_PEAK_PHASE) / SECONDARY_PEAK_WIDTH) ** 2))
  )
}

/** Live heart rate with a beating icon and a scrolling PPG waveform. */
export function HeartRateCard({ hr, ppgAmplitude, stage, trend }: HeartRateCardProps): JSX.Element {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const latest = useRef({ hr, ppgAmplitude, stage })
  const [beat, setBeat] = useState(false)
  const trendKind: TrendKind = trend.startsWith("Rising")
    ? "rising"
    : trend.startsWith("Falling") || trend.startsWith("Dropped")
      ? "falling"
      : "steady"
  const trendStyle =
    stage === "collapse"
      ? "bg-danger/10 text-danger"
      : stage === "warning" || trendKind === "rising"
        ? "bg-warning/20 text-warning-foreground"
        : trendKind === "falling"
          ? "bg-success/10 text-success"
          : "bg-muted text-muted-foreground"

  useLayoutEffect(() => {
    latest.current = { hr, ppgAmplitude, stage }
  })

  useEffect(() => {
    const ctx = canvasRef.current?.getContext("2d")
    if (!ctx) return
    const readThemeColors = () => {
      const style = getComputedStyle(document.documentElement)
      return {
        border: style.getPropertyValue("--border").trim(),
        primary: style.getPropertyValue("--primary").trim(),
        warning: style.getPropertyValue("--warning").trim(),
        danger: style.getPropertyValue("--danger").trim(),
      }
    }
    let themeColors = readThemeColors()
    const themeObserver = new MutationObserver(() => {
      themeColors = readThemeColors()
    })
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class"],
    })
    const buffer = Array.from({ length: SAMPLES }, () => 0)
    let phase = 0
    let lastTime = performance.now()
    let frameId = 0
    let beatTimer: ReturnType<typeof setTimeout> | undefined

    const render = (now: number) => {
      const { hr, ppgAmplitude, stage } = latest.current
      const dt = Math.min(MAX_FRAME_DELTA_SECONDS, (now - lastTime) / 1000)
      lastTime = now
      const steps = Math.max(MINIMUM_SAMPLE_STEPS, Math.round(dt * SAMPLE_RATE))
      for (let sampleIndex = 0; sampleIndex < steps; sampleIndex++) {
        const previous = phase
        phase += hr / SECONDS_PER_MINUTE / SAMPLE_RATE
        if (Math.floor(phase) !== Math.floor(previous)) {
          setBeat(true)
          clearTimeout(beatTimer)
          beatTimer = setTimeout(() => setBeat(false), BEAT_FLASH_DURATION_MS)
        }
        buffer.shift()
        buffer.push(pulseShape(phase) * ppgAmplitude)
      }

      ctx.clearRect(0, 0, WIDTH, HEIGHT)
      ctx.globalAlpha = GRID_OPACITY
      ctx.strokeStyle = themeColors.border
      ctx.lineWidth = GRID_LINE_WIDTH
      ctx.beginPath()
      for (let xPosition = 0; xPosition <= WIDTH; xPosition += GRID_SPACING) {
        ctx.moveTo(xPosition, 0)
        ctx.lineTo(xPosition, HEIGHT)
      }
      for (let yPosition = 0; yPosition <= HEIGHT; yPosition += GRID_SPACING) {
        ctx.moveTo(0, yPosition)
        ctx.lineTo(WIDTH, yPosition)
      }
      ctx.stroke()
      ctx.globalAlpha = OPAQUE_ALPHA
      ctx.strokeStyle =
        stage === "collapse"
          ? themeColors.danger
          : stage === "warning"
            ? themeColors.warning
            : themeColors.primary
      ctx.lineWidth = WAVEFORM_LINE_WIDTH
      ctx.beginPath()
      buffer.forEach((value, sampleIndex) => {
        const xPosition = sampleIndex * (WIDTH / SAMPLES)
        const yPosition = WAVEFORM_BASELINE - value * WAVEFORM_AMPLITUDE
        if (sampleIndex === 0) ctx.moveTo(xPosition, yPosition)
        else ctx.lineTo(xPosition, yPosition)
      })
      ctx.stroke()
      frameId = requestAnimationFrame(render)
    }
    frameId = requestAnimationFrame(render)
    return () => {
      cancelAnimationFrame(frameId)
      clearTimeout(beatTimer)
      themeObserver.disconnect()
    }
  }, [])

  return (
    <div className="flex h-full min-w-0 flex-col rounded-2xl border bg-card p-4 md:p-6">
      <div className="mb-4 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <HeartPulse className="size-4 text-primary" aria-hidden="true" />
          <h2 className="text-sm font-medium">Heart rate</h2>
        </div>
        <span
          className={cn(
            "inline-flex items-center gap-1 rounded-full px-2 py-1 text-xs font-medium",
            trendStyle,
          )}
        >
          {trendKind === "rising" ? (
            <ArrowUpRight className="size-3.5" aria-hidden="true" />
          ) : trendKind === "falling" ? (
            <ArrowDownRight className="size-3.5" aria-hidden="true" />
          ) : (
            <Minus className="size-3.5" aria-hidden="true" />
          )}
          {trendKind === "rising" ? "Rising" : trendKind === "falling" ? "Falling" : "Steady"}
        </span>
      </div>
      <div className="flex items-end gap-3">
        <div className="flex items-baseline gap-1">
          <HeartPulse
            aria-hidden="true"
            className={cn(
              "size-5 text-primary transition-transform duration-100 motion-reduce:transition-none",
              beat && "scale-125",
            )}
          />
          <span className="text-4xl font-semibold tabular-nums">{hr || "--"}</span>
          <span className="text-xs text-muted-foreground">bpm</span>
        </div>
      </div>
      <p className="mb-3 mt-3 text-xs text-muted-foreground">{trend}</p>
      <p className="mb-2 text-xs uppercase tracking-wide text-muted-foreground">PPG (pulse waveform)</p>
      <canvas
        ref={canvasRef}
        width={WIDTH}
        height={HEIGHT}
        className="mt-auto block w-full rounded-lg"
        role="img"
        aria-label={`PPG waveform, ${hr} beats per minute`}
      />
    </div>
  )
}
