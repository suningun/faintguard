import { useMemo } from "react"
import { useFrame, useThree } from "@react-three/fiber"
import { Vector3 } from "three"
import type { Camera, Scenario } from "@/lib/types"
import { FAINT_COLLAPSE_AT } from "@/sim/bandSimulator"

type CameraRigProps = {
  readonly camera: Camera
  readonly scenario: Scenario
  readonly scenarioStartedAt: number
}

const FOLLOW_LAG = 3.8
const MAX_FRAME_DELTA_SECONDS = 0.05
const THIRD_PERSON_POSITION = new Vector3(0, 1.8, 3)
const THIRD_PERSON_LOOK_TARGET = new Vector3(0, 1.25, 0)
const FIRST_PERSON_EYE_HEIGHT = 1.6
const COLLAPSE_EYE_HEIGHT = 0.3
const COLLAPSE_DURATION_SECONDS = 0.9
const COLLAPSE_YAW = 1.25
const COLLAPSE_PITCH = 1.05
const WALK_BOB_AMPLITUDE = 0.025
const WALK_BOB_SPEED = 1.8
const RUN_BOB_AMPLITUDE = 0.06
const RUN_BOB_SPEED = 3.4
const PRE_FAINT_SWAY_SPEED = 0.7
const PRE_FAINT_SWAY_AMPLITUDE = 0.055
const PRE_FAINT_ROLL_AMPLITUDE = 0.025

/** Positions the follow camera or first-person view for the current scenario. */
export function CameraRig({
  camera: cameraMode,
  scenario,
  scenarioStartedAt,
}: CameraRigProps): null {
  const activeCamera = useThree((state) => state.camera)
  const firstPersonTarget = useMemo(() => new Vector3(), [])
  const followFactor = useMemo(() => new Vector3(), [])

  useFrame((state, rawDelta) => {
    const delta = Math.min(rawDelta, MAX_FRAME_DELTA_SECONDS)
    if (cameraMode === "third") {
      activeCamera.position.lerp(
        THIRD_PERSON_POSITION,
        1 - Math.exp(-FOLLOW_LAG * delta),
      )
      activeCamera.lookAt(THIRD_PERSON_LOOK_TARGET)
      return
    }

    const elapsedSeconds = Math.max(0, (Date.now() - scenarioStartedAt) / 1000)
    const isFaint = scenario === "faint"
    const preFaintProgress = isFaint
      ? Math.min(1, elapsedSeconds / FAINT_COLLAPSE_AT)
      : 0
    const rawCollapseProgress = isFaint
      ? Math.min(
          1,
          Math.max(0, (elapsedSeconds - FAINT_COLLAPSE_AT) / COLLAPSE_DURATION_SECONDS),
        )
      : 0
    const collapseProgress =
      rawCollapseProgress * rawCollapseProgress * (3 - 2 * rawCollapseProgress)
    const bobAmplitude =
      scenario === "walk"
        ? WALK_BOB_AMPLITUDE
        : scenario === "run"
          ? RUN_BOB_AMPLITUDE
          : 0
    const bobSpeed =
      scenario === "walk"
        ? WALK_BOB_SPEED
        : scenario === "run"
          ? RUN_BOB_SPEED
          : 0
    const bob = Math.sin(state.clock.elapsedTime * bobSpeed * Math.PI * 2) * bobAmplitude
    const sway =
      isFaint && rawCollapseProgress === 0
        ? Math.sin(elapsedSeconds * PRE_FAINT_SWAY_SPEED) *
          PRE_FAINT_SWAY_AMPLITUDE *
          preFaintProgress
        : 0
    const roll =
      isFaint && rawCollapseProgress === 0
        ? Math.sin(elapsedSeconds * PRE_FAINT_SWAY_SPEED * 0.8) *
          PRE_FAINT_ROLL_AMPLITUDE *
          preFaintProgress
        : 0
    const eyeHeight =
      FIRST_PERSON_EYE_HEIGHT +
      bob +
      (COLLAPSE_EYE_HEIGHT - FIRST_PERSON_EYE_HEIGHT) * collapseProgress

    activeCamera.position.set(0, eyeHeight, 0.04)
    activeCamera.rotation.order = "YXZ"
    if (rawCollapseProgress > 0) {
      activeCamera.rotation.set(
        COLLAPSE_PITCH * collapseProgress,
        COLLAPSE_YAW * collapseProgress,
        roll + collapseProgress * 0.12,
        "YXZ",
      )
      return
    }

    activeCamera.rotation.set(roll, sway, roll, "YXZ")
    followFactor.set(0, eyeHeight + 0.02, -10)
    firstPersonTarget.copy(followFactor)
    if (!isFaint) activeCamera.lookAt(firstPersonTarget)
  })

  return null
}
