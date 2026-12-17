import { AlertTriangle, HeartPulse } from "lucide-react"
import type { JSX } from "react"
import { useReplayHeartbeat } from "@/hooks/useReplayHeartbeat"
import { SCENES } from "@/sim/sceneMotion"
import { useSimulatorStore } from "@/store/useSimulatorStore"
import { cn } from "@/lib/utils"

export function FirstPersonBand(): JSX.Element {
  const frame = useSimulatorStore((state) => state.frame)
  const heartRef = useReplayHeartbeat<SVGSVGElement>()
  const { motion, stage } = frame
  const lifted = motion.checkBand > 0.05 || stage !== "normal"
  const warning = stage === "warning"
  return (
    <div className="pointer-events-none absolute inset-0 z-[2] overflow-hidden" aria-hidden="true">
      <div
        className="absolute inset-0 transition-opacity duration-300"
        style={{
          opacity: frame.warning * 0.46 + motion.down * 0.36,
          background: "radial-gradient(ellipse, transparent 31%, #1d1819 100%)",
        }}
      />
      {motion.phone > 0.55 && (
        <div className="absolute bottom-[-8%] left-[41%] h-[48%] w-[15%] max-w-24 rotate-[-12deg] rounded-2xl border-[5px] border-[#25333c] bg-[#b3dadc] p-1.5 shadow-xl">
          <div className="h-1/3 rounded-md bg-[#638d83]" />
          <div className="mt-1 h-1/4 rounded-md bg-[#e3c6a6]" />
          <div className="mt-1 h-1/4 rounded-md bg-[#9db3c2]" />
        </div>
      )}
      <div className={cn(
        "absolute flex h-[22%] w-[37%] items-center justify-start rounded-l-full transition-[bottom,right,rotate] duration-200",
        lifted ? "-right-[3%] bottom-[12%] rotate-[16deg]" : "-right-[12%] -bottom-[2%] rotate-[22deg]",
      )} style={{ background: `linear-gradient(to right, #bc866b 0 42%, ${SCENES[motion.setting].top} 43% 100%)` }}>
        <div className={cn(
          "ml-[9%] grid min-h-10 min-w-10 place-content-center justify-items-center rounded-xl border-2 border-slate-500 px-2 text-center text-[10px] font-bold leading-tight shadow-lg sm:min-h-12 sm:min-w-12",
          warning ? "bg-amber-300 text-amber-950" : stage === "collapse" ? "bg-red-600 text-white" : "bg-slate-900 text-emerald-300",
        )}>
          {warning ? <AlertTriangle className="size-3" /> : <HeartPulse ref={heartRef} className="size-3" />}
          <span className="tabular-nums">{Math.round(frame.hr)}</span>
          <span className="text-[8px] tracking-wide">{warning && !frame.eventActive ? "SIT" : "BPM"}</span>
        </div>
      </div>
    </div>
  )
}
