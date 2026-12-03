import { Activity, AlertTriangle, CheckCircle2 } from "lucide-react"
import type { JSX } from "react"
import { cn } from "@/lib/utils"

const LOW_PERFUSION_THRESHOLD = 70
const AMBER_ZONE_THRESHOLD = 85
const RAISED_PERFUSION_THRESHOLD = 105
const MAX_GAUGE_VALUE = 100
const GAUGE_CENTER_X = 100
const GAUGE_CENTER_Y = 100
const GAUGE_NEEDLE_LENGTH = 64
const GAUGE_MAX_ANGLE = Math.PI
const GAUGE_VIEWBOX = "0 0 200 120"
const LOW_ZONE_ARC = "M20 100 A80 80 0 0 1 147 35"
const WARNING_ZONE_ARC = "M147 35 A80 80 0 0 1 171 64"
const NORMAL_ZONE_ARC = "M171 64 A80 80 0 0 1 180 100"
const GAUGE_ARC_STROKE_WIDTH = 12
const NEEDLE_STROKE_WIDTH = 3
const NEEDLE_HUB_RADIUS = 6
const NEEDLE_TIP_RADIUS = 3

type PerfusionGaugeProps = { readonly perfusion: number | null }

/** Estimates wrist perfusion from PPG so the wearer can track pulse strength. */
export function PerfusionGauge({ perfusion }: PerfusionGaugeProps): JSX.Element {
  const value = perfusion ?? 100
  const gaugeValue = Math.min(MAX_GAUGE_VALUE, Math.max(0, value))
  const needleAngle = GAUGE_MAX_ANGLE * (1 - gaugeValue / MAX_GAUGE_VALUE)
  const needleX = GAUGE_CENTER_X + GAUGE_NEEDLE_LENGTH * Math.cos(needleAngle)
  const needleY = GAUGE_CENTER_Y - GAUGE_NEEDLE_LENGTH * Math.sin(needleAngle)
  const low = value < LOW_PERFUSION_THRESHOLD
  const note =
    perfusion === null
      ? "Waiting for readings"
      : low
        ? "Too low: weak pulse at the wrist"
        : value > RAISED_PERFUSION_THRESHOLD
          ? "Raised during exercise, normal"
          : "Normal"
  const needleColor =
    perfusion === null
      ? "var(--muted-foreground)"
      : gaugeValue < LOW_PERFUSION_THRESHOLD
        ? "var(--danger)"
        : gaugeValue <= AMBER_ZONE_THRESHOLD
          ? "var(--warning)"
          : "var(--success)"
  const StatusIcon =
    perfusion === null ? Activity : low ? AlertTriangle : CheckCircle2
  const statusIconClass = cn(
    "size-4",
    perfusion === null && "text-muted-foreground",
    perfusion !== null && low && "text-danger",
    perfusion !== null && !low && "text-success",
  )

  return (
    <div className="h-full rounded-2xl border bg-card p-4 md:p-6">
      <div className="mb-4 flex items-center gap-2">
        <Activity className="size-4 text-primary" aria-hidden="true" />
        <h2 className="text-sm font-medium">Estimated perfusion (from PPG)</h2>
      </div>
      <div
        className="mx-auto max-w-xs space-y-3"
        role="meter"
        aria-label="Estimated perfusion"
        aria-valuemin={0}
        aria-valuemax={MAX_GAUGE_VALUE}
        aria-valuenow={gaugeValue}
        aria-valuetext={`${perfusion ?? "--"}% of normal. ${note}`}
      >
        <svg viewBox={GAUGE_VIEWBOX} className="mx-auto block w-full" aria-hidden="true">
          <path
            d={LOW_ZONE_ARC}
            fill="none"
            stroke="var(--danger)"
            strokeLinecap="round"
            strokeWidth={GAUGE_ARC_STROKE_WIDTH}
          />
          <path
            d={WARNING_ZONE_ARC}
            fill="none"
            stroke="var(--warning)"
            strokeLinecap="round"
            strokeWidth={GAUGE_ARC_STROKE_WIDTH}
          />
          <path
            d={NORMAL_ZONE_ARC}
            fill="none"
            stroke="var(--success)"
            strokeLinecap="round"
            strokeWidth={GAUGE_ARC_STROKE_WIDTH}
          />
          <line
            x1={GAUGE_CENTER_X}
            y1={GAUGE_CENTER_Y}
            x2={needleX}
            y2={needleY}
            stroke="var(--foreground)"
            strokeLinecap="round"
            strokeWidth={NEEDLE_STROKE_WIDTH}
          />
          <circle
            cx={GAUGE_CENTER_X}
            cy={GAUGE_CENTER_Y}
            r={NEEDLE_HUB_RADIUS}
            fill="var(--foreground)"
          />
          <circle
            cx={GAUGE_CENTER_X}
            cy={GAUGE_CENTER_Y}
            r={NEEDLE_TIP_RADIUS}
            fill={needleColor}
          />
        </svg>
        <div className="flex items-baseline justify-center gap-1 text-center">
          <span className="text-3xl font-semibold tabular-nums">{perfusion ?? "--"}%</span>
          <span className="text-xs text-muted-foreground">of normal</span>
        </div>
      </div>
      <div className="mt-3 flex flex-wrap justify-center gap-x-3 gap-y-2 text-[11px] text-muted-foreground">
        <span className="inline-flex items-center gap-1">
          <span className="size-2 rounded-full bg-danger" aria-hidden="true" />
          Low &lt;70
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="size-2 rounded-full bg-warning" aria-hidden="true" />
          70–85
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="size-2 rounded-full bg-success" aria-hidden="true" />
          Normal &gt;85
        </span>
      </div>
      <p className="mt-3 flex items-center gap-2 text-xs text-muted-foreground">
        <StatusIcon className={statusIconClass} aria-hidden="true" />
        {note}
      </p>
    </div>
  )
}
