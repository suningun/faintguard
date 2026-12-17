import type { JSX } from "react"
import { Activity, AlertTriangle, Check, CheckCircle2 } from "lucide-react"
import type { Activity as WearerActivity, Stage } from "@/lib/types"
import { recommendedActions } from "@/lib/advice"
import { cn } from "@/lib/utils"
import type { SceneSetting } from "@/sim/sceneMotion"

const STAGE_STYLE = {
  normal: "bg-success/10 text-success",
  warning: "bg-warning/15 text-warning-foreground",
  collapse: "bg-danger/10 text-danger",
} as const satisfies Record<Stage, string>

type PredictionCardProps = {
  readonly stage: Stage
  readonly activity: WearerActivity
  readonly setting: SceneSetting
  readonly eventActive: boolean
}

export function PredictionCard({ stage, activity, setting, eventActive }: PredictionCardProps): JSX.Element {
  const stairs = setting === "stairs"
  const faintScene = stairs || setting === "stand-up"
  const StatusIcon = stage === "normal" ? CheckCircle2 : AlertTriangle
  const heading = stage === "collapse" ? "Faint event"
    : stairs && eventActive ? "Low heart rate · seated safely"
    : stage === "warning" ? "Faint risk · band warning" : "Normal heart-rate monitoring"
  const response = stairs
    ? ["The band warns the wearer while climbing.", "The wearer stops, uses the handrail, and sits before the flagged interval."]
    : ["The band warns the wearer after they stand.", "The wearer starts lowering themself to the rug before the faint event."]
  const details = faintScene ? response : recommendedActions(stage, activity)
  return (
    <div className="h-full rounded-2xl border bg-card p-4 md:p-6">
      <div className="mb-4 flex items-center gap-2">
        <Activity className="size-4 text-primary" aria-hidden="true" />
        <h2 className="text-sm font-medium">Band response</h2>
      </div>
      <div className={cn("mb-3 flex items-center gap-2 rounded-xl px-4 py-3", STAGE_STYLE[stage])} aria-live="polite">
        <StatusIcon className="size-5 shrink-0" aria-hidden="true" />
        <span className="text-lg font-semibold">{heading}</span>
      </div>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <span className="text-xs text-muted-foreground">Activity</span>
        <span className="rounded-full bg-muted px-2 py-1 text-xs font-medium capitalize text-foreground">{activity}</span>
      </div>
      <ul className="space-y-2 text-sm leading-relaxed">
        {details.map((detail) => (
          <li key={detail} className="flex items-start gap-2">
            <Check className="mt-1 size-4 shrink-0 text-primary" aria-hidden="true" />
            <span>{detail}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}
