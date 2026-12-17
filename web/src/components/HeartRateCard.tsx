import { useEffect, useRef, type JSX } from "react"
import { ArrowDownRight, ArrowUpRight, HeartPulse, Minus } from "lucide-react"
import type { Stage } from "@/lib/types"
import { cn } from "@/lib/utils"
import { useReplayHeartbeat } from "@/hooks/useReplayHeartbeat"
import { samplePulse } from "@/sim/replay"
import { useSimulatorStore } from "@/store/useSimulatorStore"

type HeartRateCardProps = {
  readonly hr: number
  readonly stage: Stage
  readonly trend: string
}

const WIDTH = 300
const HEIGHT = 110
const SAMPLES = 150 // 1.5 s of waveform at 100 samples/s
const WINDOW_SECONDS = 1.5
const WAVEFORM_BASELINE = 95
const WAVEFORM_AMPLITUDE = 75
const GRID_SPACING = 30

type TrendKind = "rising" | "falling" | "steady"

/** Draws a schematic pulse at each ECG beat in the replay. */
function pulseShape(secondsSinceBeat: number): number {
  return Math.exp(-(((secondsSinceBeat - 0.07) / 0.027) ** 2)) +
    0.3 * Math.exp(-(((secondsSinceBeat - 0.22) / 0.045) ** 2))
}

export function HeartRateCard({ hr, stage, trend }: HeartRateCardProps): JSX.Element {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const heartRef = useReplayHeartbeat<SVGSVGElement>()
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
    let frameId = 0

    const render = (now: number) => {
      const { scenario, replayStartedAt, frame } = useSimulatorStore.getState()
      const elapsed = Math.max(0, (now - replayStartedAt) / 1000)
      ctx.clearRect(0, 0, WIDTH, HEIGHT)
      ctx.globalAlpha = 0.45
      ctx.strokeStyle = themeColors.border
      ctx.lineWidth = 1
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
      ctx.globalAlpha = 1
      ctx.strokeStyle = frame.stage === "collapse" ? themeColors.danger
        : frame.stage === "warning" ? themeColors.warning : themeColors.primary
      ctx.lineWidth = 2
      ctx.beginPath()
      for (let index = 0; index < SAMPLES; index++) {
        const fraction = index / (SAMPLES - 1)
        const time = elapsed - WINDOW_SECONDS * (1 - fraction)
        const pulse = time >= 0 ? samplePulse(scenario, time) : null
        const value = pulse ? pulseShape(pulse.secondsSinceBeat) : 0
        const x = fraction * WIDTH
        const y = WAVEFORM_BASELINE - value * WAVEFORM_AMPLITUDE
        if (index === 0) ctx.moveTo(x, y)
        else ctx.lineTo(x, y)
      }
      ctx.stroke()
      frameId = requestAnimationFrame(render)
    }
    frameId = requestAnimationFrame(render)
    return () => {
      cancelAnimationFrame(frameId)
      themeObserver.disconnect()
    }
  }, [])

  return (
    <div className="heart-rate-card flex h-full min-w-0 flex-col rounded-2xl border bg-card p-4 md:p-6">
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
          <HeartPulse ref={heartRef} aria-hidden="true" className="size-5 text-primary" />
          <span className="text-4xl font-semibold tabular-nums">{hr || "--"}</span>
          <span className="text-xs text-muted-foreground">bpm</span>
        </div>
      </div>
      <p className="heart-rate-trend mb-3 mt-3 text-xs text-muted-foreground">{trend}</p>
      <p className="mb-2 text-xs uppercase tracking-wide text-muted-foreground">Pulse from ECG</p>
      <canvas
        ref={canvasRef}
        width={WIDTH}
        height={HEIGHT}
        className="heart-rate-waveform mt-auto block w-full rounded-lg"
        role="img"
        aria-label={`Pulse replay, ${hr} beats per minute`}
      />
    </div>
  )
}
