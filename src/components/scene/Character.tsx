import { useMemo, useRef, type JSX, type RefObject } from "react"
import { useFrame } from "@react-three/fiber"
import { Group, Mesh, Vector3 } from "three"
import { SCENES, stairHeight, type SceneSetting } from "@/sim/sceneMotion"
import { readReplay } from "@/store/useSimulatorStore"

type Vec3 = [number, number, number]
const SKIN = "#ad7358"
const HAIR = "#342b30"
const UP = new Vector3(0, 1, 0)
const LEG_OUT = new Vector3(0, 0, -1)
const ARM_OUT = new Vector3(0, -0.24, 1)
const SIDES = [-1, 1] as const

export function wearerX(setting: SceneSetting): number {
  return setting === "stairs" ? 0.7 : 0
}

function Form({ at, shape, color }: {
  readonly at: Vec3
  readonly shape: Vec3
  readonly color: string
}): JSX.Element {
  return (
    <mesh position={at} scale={shape}>
      <sphereGeometry args={[1, 18, 13]} />
      <meshStandardMaterial color={color} roughness={0.78} />
    </mesh>
  )
}

function Detail({ at, size, color }: {
  readonly at: Vec3
  readonly size: Vec3
  readonly color: string
}): JSX.Element {
  return (
    <mesh position={at}>
      <boxGeometry args={size} />
      <meshStandardMaterial color={color} roughness={0.65} />
    </mesh>
  )
}

function Segment({ mesh, color, radius }: {
  readonly mesh: RefObject<Mesh | null>
  readonly color: string
  readonly radius: number
}): JSX.Element {
  return (
    <mesh ref={mesh}>
      <cylinderGeometry args={[radius * 0.8, radius, 1, 12]} />
      <meshStandardMaterial color={color} roughness={0.76} />
    </mesh>
  )
}

function useLimb() {
  const upper = useRef<Mesh>(null)
  const lower = useRef<Mesh>(null)
  const joint = useRef<Group>(null)
  const end = useRef<Group>(null)
  return { upper, lower, joint, end }
}

function usePoseVectors() {
  return useMemo(() => ({
    start: new Vector3(), end: new Vector3(), joint: new Vector3(),
    direction: new Vector3(), bend: new Vector3(), axis: new Vector3(),
  }), [])
}

type Limb = ReturnType<typeof useLimb>
type PoseVectors = ReturnType<typeof usePoseVectors>

function connect(mesh: Mesh | null, start: Vector3, end: Vector3, axis: Vector3): void {
  if (!mesh) return
  axis.subVectors(end, start)
  mesh.scale.y = axis.length() + 0.025
  mesh.position.copy(start).lerp(end, 0.5)
  mesh.quaternion.setFromUnitVectors(UP, axis.normalize())
}

/** Solve knee and elbow placement while keeping both segments at a fixed length. */
function poseLimb(limb: Limb, v: PoseVectors, upper: number, lower: number, bendToward: Vector3): void {
  v.direction.subVectors(v.end, v.start)
  const distance = Math.max(0.055, Math.min(upper + lower - 0.004, v.direction.length()))
  v.direction.normalize()
  v.end.copy(v.start).addScaledVector(v.direction, distance)
  const along = (upper ** 2 - lower ** 2 + distance ** 2) / (2 * distance)
  const bend = Math.sqrt(Math.max(0, upper ** 2 - along ** 2))
  v.bend.copy(bendToward).addScaledVector(v.direction, -bendToward.dot(v.direction)).normalize()
  v.joint.copy(v.start).addScaledVector(v.direction, along).addScaledVector(v.bend, bend)
  connect(limb.upper.current, v.start, v.joint, v.axis)
  connect(limb.lower.current, v.joint, v.end, v.axis)
  limb.joint.current?.position.copy(v.joint)
  limb.end.current?.position.copy(v.end)
}

function Arm({ limb, side, setting, phone }: {
  readonly limb: Limb
  readonly side: number
  readonly setting: SceneSetting
  readonly phone: RefObject<Group | null>
}): JSX.Element {
  const outfit = SCENES[setting]
  const longSleeves = setting === "park" || setting === "stairs"
  return (
    <>
      <Segment mesh={limb.upper} color={outfit.top} radius={0.087} />
      <Segment mesh={limb.lower} color={longSleeves ? outfit.top : SKIN} radius={0.057} />
      <group ref={limb.joint}>
        <Form at={[0, 0, 0]} shape={[0.068, 0.071, 0.069]} color={longSleeves ? outfit.top : SKIN} />
      </group>
      <group ref={limb.end}>
        <Form at={[0, -0.026, 0]} shape={[0.051, 0.073, 0.046]} color={SKIN} />
        {side === -1 && (
          <>
            <Form at={[0, 0.022, 0]} shape={[0.064, 0.028, 0.056]} color="#21323a" />
            <Detail at={[0, 0.025, -0.053]} size={[0.071, 0.057, 0.021]} color="#162632" />
            <Detail at={[0, 0.025, -0.065]} size={[0.046, 0.035, 0.006]} color="#6dd7c6" />
          </>
        )}
        {side === 1 && (
          <group ref={phone} rotation={[-0.6, -0.22, 0.09]} position={[-0.042, 0.05, -0.035]} visible={false}>
            <Detail at={[0, 0, 0]} size={[0.078, 0.125, 0.018]} color="#263944" />
            <Detail at={[0, 0, 0.011]} size={[0.064, 0.105, 0.005]} color="#9fd4da" />
            <Detail at={[0, -0.005, 0.015]} size={[0.05, 0.019, 0.004]} color="#f0d9ad" />
          </group>
        )}
      </group>
    </>
  )
}

function Leg({ limb, setting }: { readonly limb: Limb; readonly setting: SceneSetting }): JSX.Element {
  const outfit = SCENES[setting]
  const shin = outfit.short ? SKIN : outfit.pants
  return (
    <>
      <Segment mesh={limb.upper} color={outfit.pants} radius={0.111} />
      <Segment mesh={limb.lower} color={shin} radius={0.077} />
      <group ref={limb.joint}>
        <Form at={[0, 0, 0]} shape={[0.085, 0.089, 0.09]} color={outfit.pants} />
      </group>
      <group ref={limb.end}>
        <Form at={[0, -0.015, -0.048]} shape={[0.095, 0.063, 0.152]} color={outfit.shoes} />
        <Form at={[0, -0.047, -0.07]} shape={[0.098, 0.024, 0.151]} color={setting === "stand-up" ? "#938ba6" : "#e9e4d9"} />
      </group>
    </>
  )
}

function Face({ setting, head }: { readonly setting: SceneSetting; readonly head: RefObject<Group | null> }): JSX.Element {
  return (
    <group ref={head} position={[0, 0.66, 0.006]}>
      <Form at={[0, 0.006, 0]} shape={[0.139, 0.174, 0.136]} color={SKIN} />
      <Form at={[0, 0.111, 0.022]} shape={[0.146, 0.112, 0.139]} color={HAIR} />
      <Form at={[-0.09, 0.04, 0.067]} shape={[0.069, 0.118, 0.093]} color={HAIR} />
      <Form at={[0, -0.012, -0.134]} shape={[0.028, 0.035, 0.032]} color="#ba8267" />
      <Form at={[0.004, -0.068, -0.119]} shape={[0.043, 0.008, 0.014]} color="#623f3c" />
      {SIDES.map((side) => (
        <group key={side} position={[side * 0.057, 0.019, -0.115]}>
          <Form at={[0, 0, -0.007]} shape={[0.024, 0.015, 0.012]} color="#e6d5bf" />
          <Form at={[0, 0, -0.016]} shape={[0.009, 0.013, 0.008]} color="#2d282c" />
          <Form at={[0, 0.037, 0.004]} shape={[0.029, 0.009, 0.011]} color={HAIR} />
          <Form at={[side * 0.079, -0.015, 0.112]} shape={[0.022, 0.042, 0.029]} color={SKIN} />
        </group>
      ))}
      {setting === "beach" && (
        <>
          <Form at={[0, 0.147, 0]} shape={[0.163, 0.105, 0.155]} color="#dcaa72" />
          <Form at={[0, 0.113, -0.126]} shape={[0.162, 0.024, 0.146]} color="#ba8560" />
        </>
      )}
      {setting === "track" && <Form at={[0, 0.109, -0.026]} shape={[0.151, 0.036, 0.142]} color="#f2d77d" />}
    </group>
  )
}

export function Character({ setting }: { readonly setting: SceneSetting }): JSX.Element {
  const base = useRef<Group>(null)
  const torso = useRef<Group>(null)
  const head = useRef<Group>(null)
  const phone = useRef<Group>(null)
  const shadow = useRef<Mesh>(null)
  const leftLeg = useLimb()
  const rightLeg = useLimb()
  const leftArm = useLimb()
  const rightArm = useLimb()
  const v = usePoseVectors()
  const outfit = SCENES[setting]

  useFrame(() => {
    if (!base.current || !torso.current || !head.current) return
    const frame = readReplay()
    const m = frame.motion
    const x = wearerX(setting)
    const running = setting === "track"
    const stair = setting === "stairs"
    const breath = Math.sin(frame.elapsed * 2.2) * 0.008
    const stepBob = m.gait * Math.abs(Math.sin(m.stride)) * (running ? 0.065 : 0.036)
    const seatZ = stair ? -0.31 * m.sit : 0
    const hip = (0.89 - (stair ? 0.55 : 0.31) * m.sit + stepBob + breath) * (1 - m.down) + 0.2 * m.down
    const lift = 0.065 * m.support * (1 - m.sit) * (1 - m.down)
    const yaw = m.yaw
    base.current.position.set(x + 0.13 * m.down, m.y + hip - lift, m.z + seatZ)
    base.current.rotation.set(0, yaw, -1.47 * m.down, "YXZ")
    const dizziness = Math.sqrt(frame.warning) * (1 - m.down) * (1 - m.sit)
    const sway = dizziness * Math.sin(frame.elapsed * 4.6) * 0.14
    torso.current.rotation.set(
      -0.53 * m.phone - 0.24 * m.support * (1 - m.sit) - (running ? 0.19 : 0.035) * m.gait + 0.18 * m.down,
      0.075 * m.gait * Math.cos(m.stride),
      sway,
    )
    head.current.rotation.set(-0.28 * m.phone - 0.21 * m.checkBand, 0.16 * Math.sin(frame.elapsed * 0.4) * (1 - m.phone), -sway * 0.48)
    if (phone.current) phone.current.visible = m.phone > 0.34

    SIDES.forEach((side) => {
      const leg = side === -1 ? leftLeg : rightLeg
      const arm = side === -1 ? leftArm : rightArm
      const swing = Math.sin(m.stride + (side === 1 ? Math.PI : 0))
      const arc = Math.cos(m.stride + (side === 1 ? Math.PI : 0))
      const footZ = m.gait * (running ? 0.39 : 0.25) * swing - m.sit * (stair ? 0.37 : 0.31)
      const ground = stair ? stairHeight(m.z + seatZ + footZ * Math.cos(yaw)) : 0
      const footUp = m.gait * (running ? 0.26 : stair ? 0.19 : 0.12) * Math.max(0, arc)
      v.start.set(side * 0.108, -0.035, 0)
      v.end.set(side * (0.116 + 0.04 * m.sit),
        (ground - m.y - hip + lift + 0.073 + footUp) * (1 - m.down) + (-0.77 + side * 0.046) * m.down,
        footZ - 0.08 * m.down,
      )
      poseLimb(leg, v, 0.414, 0.397, LEG_OUT)
      leg.end.current?.rotation.set(-0.46 * arc * m.gait, side * 0.1, 0)

      const reachRail = stair && side * Math.cos(yaw) > 0 ? m.support * Math.cos(yaw) ** 2 : 0
      const check = side === -1 ? m.checkBand : 0
      const steadyHead = setting === "stand-up" && side === 1 ? dizziness * (1 - m.support) : 0
      v.start.set(side * 0.239, 0.422, 0)
      v.end.set(
        side * (0.255 - 0.195 * m.phone) * (1 - check) + 0.036 * check + side * 0.31 * reachRail,
        -0.06 + 0.24 * m.phone + 0.34 * check + 0.28 * reachRail + 0.64 * steadyHead + (running ? 0.17 : 0.04) * m.gait,
        -0.24 * m.phone - 0.29 * check - m.gait * swing * (running ? 0.3 : 0.17) - 0.16 * m.support * (1 - reachRail) - 0.08 * steadyHead,
      )
      poseLimb(arm, v, 0.27, 0.251, ARM_OUT)
      arm.end.current?.rotation.set(-0.2 - 0.45 * check, -side * 0.2, 0)
    })
    if (shadow.current) {
      shadow.current.position.set(x, stair ? stairHeight(m.z) + 0.026 : 0.026, m.z)
      shadow.current.scale.set(0.43 + 0.57 * m.down, 0.34, 1)
    }
  })

  return (
    <>
      <mesh ref={shadow} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[1, 24]} />
        <meshBasicMaterial color="#30424b" transparent opacity={0.16} depthWrite={false} polygonOffset polygonOffsetFactor={-2} />
      </mesh>
      <group ref={base} position={[wearerX(setting), 0.89, 0]}>
        <Form at={[0, 0.02, 0]} shape={[0.226, 0.166, 0.134]} color={outfit.pants} />
        <Leg limb={leftLeg} setting={setting} />
        <Leg limb={rightLeg} setting={setting} />
        <group ref={torso}>
          <Form at={[0, 0.271, -0.003]} shape={[0.246, 0.282, 0.156]} color={outfit.top} />
          <Form at={[0, 0.086, 0.002]} shape={[0.212, 0.091, 0.137]} color={outfit.top} />
          <Form at={[0, 0.488, -0.025]} shape={[0.104, 0.047, 0.103]} color={outfit.trim} />
          <Form at={[0, 0.553, -0.006]} shape={[0.076, 0.095, 0.071]} color={SKIN} />
          {setting === "track" && <Form at={[0, 0.3, -0.154]} shape={[0.09, 0.025, 0.008]} color={outfit.trim} />}
          {setting === "park" && <Detail at={[0, 0.29, -0.158]} size={[0.014, 0.37, 0.012]} color={outfit.trim} />}
          {setting === "stairs" && <Detail at={[-0.112, 0.33, -0.143]} size={[0.072, 0.063, 0.013]} color={outfit.trim} />}
          <Face setting={setting} head={head} />
          <Arm limb={leftArm} side={-1} setting={setting} phone={phone} />
          <Arm limb={rightArm} side={1} setting={setting} phone={phone} />
        </group>
      </group>
    </>
  )
}
