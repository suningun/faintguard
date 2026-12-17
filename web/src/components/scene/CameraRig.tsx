import { useMemo, useRef } from "react"
import { useFrame, useThree } from "@react-three/fiber"
import { Vector3 } from "three"
import type { Camera } from "@/lib/types"
import type { SceneSetting } from "@/sim/sceneMotion"
import { readReplay } from "@/store/useSimulatorStore"
import { wearerX } from "./Character"

const FOLLOW_VIEW = {
  beach: [3.1, 1.85, 3.45],
  park: [1.95, 1.88, 3.25],
  track: [2.45, 1.83, 3.1],
  "stand-up": [2.45, 1.82, -3.35],
  stairs: [1.5, 1.7, 2.85],
} as const

export function CameraRig({ camera }: { readonly camera: Camera }): null {
  const active = useThree((state) => state.camera)
  const target = useMemo(() => new Vector3(), [])
  const position = useMemo(() => new Vector3(), [])
  const previousSetting = useRef<SceneSetting | null>(null)

  useFrame((_, rawDelta) => {
    const frame = readReplay()
    const m = frame.motion
    const x = wearerX(m.setting)
    const seat = 0.46 * m.sit
    const sway = Math.sin(frame.elapsed * 4.6) * frame.warning * (1 - m.sit) * (1 - m.down)
    if (camera === "third") {
      const [side, height, distance] = FOLLOW_VIEW[m.setting]
      position.set(x + side, m.y + height - 0.22 * m.down, m.z + distance)
      target.set(x + (m.setting === "beach" ? -0.4 : 0), m.y + 0.91 - seat * 0.38 - m.down * 0.52, m.z - 0.22)
      if (previousSetting.current !== m.setting) active.position.copy(position)
      else active.position.lerp(position, 1 - Math.exp(-8 * Math.min(rawDelta, 0.1)))
      active.lookAt(target)
      previousSetting.current = m.setting
      return
    }

    const bob = m.gait * Math.abs(Math.sin(m.stride)) * (m.setting === "track" ? 0.07 : 0.04)
    const eyeY = (1.57 - seat + bob) * (1 - m.down) + 0.31 * m.down
    const seatZ = m.setting === "stairs" ? -0.31 * m.sit : 0
    active.position.set(x + 0.09 * m.down, m.y + eyeY, m.z + seatZ)
    active.rotation.set(
      -0.65 * m.phone - 0.32 * m.checkBand - (m.setting === "stairs" ? 0.33 : 0.09) * m.sit + m.down * 0.34,
      m.yaw * (m.setting === "beach" ? -0.35 : 1) + sway * 0.065,
      sway * 0.085 + m.down * 0.74,
      "YXZ",
    )
  })

  return null
}
