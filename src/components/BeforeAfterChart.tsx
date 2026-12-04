import type { JSX } from "react"
import { Activity } from "lucide-react"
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
import type { Scenario, VitalPoint } from "@/lib/types"
import { replayEvents } from "@/sim/replay"

const WINDOW_SECONDS = 60
const HEART_RATE_DOMAIN = [30, 160] as const
const CHART_MARGIN = { top: 16, right: 8, bottom: 0, left: -12 } as const
const AXIS_TICK_FONT_SIZE = 11
const TOOLTIP_FONT_SIZE = 12
const CHANGE_LINE_DASH = "4 4"
const SERIES_STROKE_WIDTH = 2

type BeforeAfterChartProps = {
  readonly history: readonly VitalPoint[]
  readonly scenario: Scenario
}

/** Rolling replay history, with the faint windows marked as they play. */
export function BeforeAfterChart({ history, scenario }: BeforeAfterChartProps): JSX.Element {
  const latest = history.at(-1)?.t ?? 0
  const start = Math.max(0, latest - WINDOW_SECONDS)
  const end = Math.max(WINDOW_SECONDS, latest)
  const events = replayEvents(scenario, start, latest)

  return (
    <div className="history-card h-full rounded-2xl border bg-card p-4 md:p-6">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Activity className="size-4 text-primary" aria-hidden="true" />
          <h2 className="text-sm font-medium">Heart-rate history</h2>
        </div>
        <p className="text-xs text-muted-foreground">Last 60 s</p>
      </div>
      <div className="mb-3 flex flex-wrap gap-2 text-xs text-muted-foreground">
        <span className="inline-flex items-center gap-1 rounded-full border border-border px-2 py-1">
          <span className="h-0.5 w-3 rounded-full bg-chart-2" aria-hidden="true" />
          Heart rate (bpm)
        </span>
      </div>
      <div className="history-plot h-[220px] min-h-0 md:h-[260px]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={history} margin={CHART_MARGIN}>
            <CartesianGrid stroke="var(--border)" vertical={false} />
            <XAxis
              dataKey="t"
              type="number"
              domain={[start, end]}
              allowDataOverflow
              tickFormatter={(seconds: number) => `${Math.round(seconds)}s`}
              tick={{ fontSize: AXIS_TICK_FONT_SIZE, fill: "var(--muted-foreground)", style: { fontVariantNumeric: "tabular-nums" } }}
              stroke="var(--border)"
            />
            <YAxis
              yAxisId="hr"
              domain={HEART_RATE_DOMAIN}
              tick={{ fontSize: AXIS_TICK_FONT_SIZE, fill: "var(--chart-2)", style: { fontVariantNumeric: "tabular-nums" } }}
              stroke="var(--border)"
            />
            <Tooltip
              labelFormatter={(t) => `${Number(t).toFixed(1)}s`}
              contentStyle={{
                background: "var(--popover)",
                color: "var(--popover-foreground)",
                border: "1px solid var(--border)",
                borderRadius: "var(--radius-lg)",
                fontSize: TOOLTIP_FONT_SIZE,
                fontVariantNumeric: "tabular-nums",
              }}
            />
            {events.map((event) => (
              <ReferenceArea
                key={event.start}
                yAxisId="hr"
                x1={Math.max(start, event.start)}
                x2={Math.min(latest, event.end)}
                fill="var(--danger)"
                fillOpacity={0.12}
                ifOverflow="hidden"
              />
            ))}
            {events.filter((event) => event.start >= start).map((event) => (
              <ReferenceLine
                key={event.start}
                yAxisId="hr"
                x={event.start}
                stroke="var(--danger)"
                strokeDasharray={CHANGE_LINE_DASH}
                label={{ value: "Flagged", position: "insideTopRight", fontSize: AXIS_TICK_FONT_SIZE, fill: "var(--danger)" }}
              />
            ))}
            <Line yAxisId="hr" type="monotone" dataKey="hr" name="Heart rate" stroke="var(--chart-2)" strokeWidth={SERIES_STROKE_WIDTH} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}
