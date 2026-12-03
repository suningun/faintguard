import type { JSX } from "react"
import { Activity, AlertTriangle, Check, CheckCircle2 } from "lucide-react"
import type { Prediction } from "@/lib/types"
import { recommendedActions } from "@/lib/advice"
import { cn } from "@/lib/utils"

const STAGE_TEXT = { normal: "No faint", warning: "Faint risk", collapse: "Faint" } as const satisfies Record<
  Prediction["stage"],
  string
>
const STAGE_STYLE = {
  normal: "bg-success/10 text-success",
  warning: "bg-warning/15 text-warning-foreground",
  collapse: "bg-danger/10 text-danger",
} as const satisfies Record<Prediction["stage"], string>
const RISK_BAR_STYLE = {
  normal: "bg-success",
  warning: "bg-warning",
  collapse: "bg-danger",
} as const satisfies Record<Prediction["stage"], string>
const MAX_RISK = 1

type PredictionCardProps = { readonly prediction: Prediction | null }

/** Presents model output and next steps so the wearer can respond to risk. */
export function PredictionCard({ prediction }: PredictionCardProps): JSX.Element {
  if (!prediction) {
    return (
      <div className="h-full rounded-2xl border bg-card p-4 text-sm text-muted-foreground md:p-6">
        <div className="mb-4 flex items-center gap-2">
          <Activity className="size-4 text-primary" aria-hidden="true" />
          <h2 className="text-sm font-medium text-card-foreground">Model output</h2>
        </div>
        Waiting for the first readings…
      </div>
    )
  }
  const { stage, activity, risk, source } = prediction
  const StatusIcon = stage === "normal" ? CheckCircle2 : AlertTriangle
  const riskPercent = Math.min(MAX_RISK, Math.max(0, risk)) * 100
  return (
    <div className="h-full rounded-2xl border bg-card p-4 md:p-6" aria-live="polite">
      <div className="mb-4 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Activity className="size-4 text-primary" aria-hidden="true" />
          <h2 className="text-sm font-medium">Model output</h2>
        </div>
        {source === "fallback" && (
          <span className="text-xs text-muted-foreground">Rule-based check</span>
        )}
      </div>
      <div
        className={cn(
          "mb-3 flex items-center gap-2 rounded-xl px-4 py-3",
          STAGE_STYLE[stage],
        )}
      >
        <StatusIcon className="size-5 shrink-0" aria-hidden="true" />
        <span className="text-lg font-semibold">{STAGE_TEXT[stage]}</span>
      </div>
      <div className="mb-3">
        <div className="mb-2 flex items-center justify-between text-xs text-muted-foreground">
          <span>Risk</span>
          <span className="font-medium tabular-nums text-foreground">{risk.toFixed(2)}</span>
        </div>
        <div
          className="h-2 overflow-hidden rounded-full bg-muted"
          role="progressbar"
          aria-label="Faint risk"
          aria-valuemin={0}
          aria-valuemax={MAX_RISK}
          aria-valuenow={Math.min(MAX_RISK, Math.max(0, risk))}
        >
          <div
            className={cn("h-full rounded-full transition-[width] duration-300", RISK_BAR_STYLE[stage])}
            style={{ width: `${riskPercent}%` }}
          />
        </div>
      </div>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <span className="text-xs text-muted-foreground">Activity</span>
        <span className="rounded-full bg-muted px-2 py-1 text-xs font-medium text-foreground">
          {activity}
        </span>
      </div>
      <h3 className="mb-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">
        Recommended action
      </h3>
      <ul className="space-y-2 text-sm leading-relaxed">
        {recommendedActions(stage, activity).map((action) => (
          <li key={action} className="flex items-start gap-2">
            <Check className="mt-1 size-4 shrink-0 text-primary" aria-hidden="true" />
            <span>{action}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}
