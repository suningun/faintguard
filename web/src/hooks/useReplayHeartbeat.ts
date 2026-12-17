import { useEffect, useRef } from "react"
import { readReplay } from "@/store/useSimulatorStore"

const FLASH_SECONDS = 0.16

export function useReplayHeartbeat<T extends SVGElement>() {
  const ref = useRef<T>(null)
  useEffect(() => {
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)")
    let request = 0
    const animate = (now: number) => {
      if (ref.current) {
        const decay = Math.max(0, 1 - readReplay(now).secondsSinceBeat / FLASH_SECONDS)
        ref.current.style.scale = String(reducedMotion.matches ? 1 : 1 + 0.25 * decay)
      }
      request = requestAnimationFrame(animate)
    }
    request = requestAnimationFrame(animate)
    return () => cancelAnimationFrame(request)
  }, [])
  return ref
}
