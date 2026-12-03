import type { JSX } from "react"
import { Activity, ArrowRight } from "lucide-react"
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"
import type { Scenario, ScenarioChange, VitalPoint } from "@/lib/types"

const NAMES = { stand: "standing", walk: "walking", run: "running", faint: "faint" } as const satisfies Record<
  Scenario,
  string
>
const HALF_WINDOW = 30 // seconds before and after the change
const HEART_RATE_DOMAIN = [40, 160] as const
const PERFUSION_DOMAIN = [0, 150] as const
const CHART_MARGIN = { top: 16, right: 8, bottom: 0, left: -12 } as const
const AXIS_TICK_FONT_SIZE = 11
const TOOLTIP_FONT_SIZE = 12
const BEFORE_AREA_OPACITY = 0.55
const CHANGE_LINE_DASH = "4 4"
const SERIES_STROKE_WIDTH = 2

type BeforeAfterChartProps = {
  readonly history: readonly VitalPoint[]
  readonly change: ScenarioChange | null
}

/** Heart rate and estimated perfusion, 30 s before and 30 s after the last scenario change. */
export function BeforeAfterChart({ history, change }: BeforeAfterChartProps): JSX.Element {
  const data = change
    ? history.filter(
        (point) =>
          point.t >= change.at - HALF_WINDOW && point.t <= change.at + HALF_WINDOW,
      )
    : history.slice(-HALF_WINDOW * 2)

  return (
    <div className="h-full rounded-2xl border bg-card p-4 md:p-6">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Activity className="size-4 text-primary" aria-hidden="true" />
          <h2 className="text-sm font-medium">Before and after</h2>
        </div>
        {change ? (
          <div className="flex items-center gap-2" aria-label="Scenario change">
            <span className="rounded-full bg-muted px-2 py-1 text-xs font-medium text-foreground">
              {NAMES[change.from]}
            </span>
            <ArrowRight className="size-3.5 text-muted-foreground" aria-hidden="true" />
            <span className="rounded-full bg-primary/10 px-2 py-1 text-xs font-medium text-primary">
              {NAMES[change.to]}
            </span>
          </div>
        ) : (
          <p className="text-xs text-muted-foreground">
            Last 60 s (choose another scenario to see before and after)
          </p>
        )}
      </div>
      <div className="mb-3 flex flex-wrap gap-2 text-xs text-muted-foreground">
        <span className="inline-flex items-center gap-1 rounded-full border border-border px-2 py-1">
          <span className="h-0.5 w-3 rounded-full bg-chart-2" aria-hidden="true" />
          Heart rate (bpm)
        </span>
        <span className="inline-flex items-center gap-1 rounded-full border border-border px-2 py-1">
          <span className="h-0.5 w-3 rounded-full bg-chart-1" aria-hidden="true" />
          Perfusion (%)
        </span>
      </div>
      <div className="h-[220px] md:h-[260px]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={CHART_MARGIN}>
            <CartesianGrid stroke="var(--border)" vertical={false} />
            <XAxis
              dataKey="t"
              type="number"
              domain={change ? [change.at - HALF_WINDOW, change.at + HALF_WINDOW] : ["dataMin", "dataMax"]}
              tickFormatter={(tickSeconds: number) =>
                change ? `${tickSeconds - change.at}s` : `${tickSeconds}s`
              }
              tick={{ fontSize: AXIS_TICK_FONT_SIZE, fill: "var(--muted-foreground)", style: { fontVariantNumeric: "tabular-nums" } }}
              stroke="var(--border)"
            />
            <YAxis
              yAxisId="hr"
              domain={HEART_RATE_DOMAIN}
              tick={{ fontSize: AXIS_TICK_FONT_SIZE, fill: "var(--chart-2)", style: { fontVariantNumeric: "tabular-nums" } }}
              stroke="var(--border)"
            />
            <YAxis
              yAxisId="perfusion"
              orientation="right"
              domain={PERFUSION_DOMAIN}
              tickFormatter={(perfusionValue: number) => `${perfusionValue}%`}
              tick={{ fontSize: AXIS_TICK_FONT_SIZE, fill: "var(--chart-1)", style: { fontVariantNumeric: "tabular-nums" } }}
              stroke="var(--border)"
            />
            <Tooltip
              labelFormatter={(t) => (change ? `${Number(t) - change.at}s from change` : `${t}s`)}
              contentStyle={{
                background: "var(--popover)",
                color: "var(--popover-foreground)",
                border: "1px solid var(--border)",
                borderRadius: "var(--radius-lg)",
                fontSize: TOOLTIP_FONT_SIZE,
                fontVariantNumeric: "tabular-nums",
              }}
            />
            {change && (
              <ReferenceArea
                yAxisId="hr"
                x1={change.at - HALF_WINDOW}
                x2={change.at}
                y1={HEART_RATE_DOMAIN[0]}
                y2={HEART_RATE_DOMAIN[1]}
                fill="var(--muted)"
                fillOpacity={BEFORE_AREA_OPACITY}
                ifOverflow="hidden"
              />
            )}
            {change && (
              <ReferenceLine
                yAxisId="hr"
                x={change.at}
                stroke="var(--muted-foreground)"
                strokeDasharray={CHANGE_LINE_DASH}
                label={{ value: "change", position: "top", fontSize: AXIS_TICK_FONT_SIZE, fill: "var(--muted-foreground)" }}
              />
            )}
            <Line yAxisId="hr" type="monotone" dataKey="hr" name="Heart rate" stroke="var(--chart-2)" strokeWidth={SERIES_STROKE_WIDTH} dot={false} isAnimationActive={false} />
            <Line yAxisId="perfusion" type="monotone" dataKey="perfusion" name="Perfusion" stroke="var(--chart-1)" strokeWidth={SERIES_STROKE_WIDTH} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}
