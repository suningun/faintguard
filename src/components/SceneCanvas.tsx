import { useEffect, useLayoutEffect, useRef, type JSX } from "react"
import type { Camera, Scenario } from "@/lib/types"
import { FAINT_COLLAPSE_AT } from "@/sim/bandSimulator"
import { useSimulatorStore } from "@/store/useSimulatorStore"

type SceneCanvasProps = {
  readonly camera: Camera
  readonly scenario: Scenario
  readonly scenarioStartedAt: number
}

type GrassStroke = {
  readonly offset: number
  readonly height: number
  readonly lean: number
}

type GrassPatch = {
  readonly x: number
  readonly y: number
  readonly opacity: number
  readonly colorIndex: number
  readonly strokes: readonly GrassStroke[]
}

const SCENE_WIDTH = 400
const SCENE_HEIGHT = 225
const FRAME_INTERVAL_MS = 1000 / 30
const SCENARIO_LABELS = {
  stand: "Standing",
  walk: "Walking",
  run: "Running",
} as const satisfies Partial<Record<Scenario, string>>
const COLORS = {
  skyTop: "#AFCFE7",
  skyHorizon: "#E2ECED",
  sunCore: "rgba(255, 246, 211, 0.94)",
  sunGlow: "rgba(255, 242, 195, 0)",
  farHill: "#A8C3A0",
  nearHill: "#91B489",
  treeLeaves: "#789B78",
  treeLeavesLight: "#91AC83",
  treeTrunk: "#927C63",
  grassTop: "#A9C88F",
  grassBottom: "#83AB75",
  grassPatches: ["#71926D", "#789A70", "#829E74"],
  pathTop: "#D8C9A6",
  pathBottom: "#C2AD83",
  pathEdge: "rgba(132, 119, 88, 0.28)",
  personSkin: "#C89170",
  personHair: "#604C3F",
  personShirt: "#557F88",
  personSleeve: "#628D95",
  firstPersonSleeve: "#778D8A",
  personPants: "#4D6269",
  personShoes: "#786D61",
  band: "#4D91C7",
  bandScreen: "#34434D",
  screenHeart: "#E6A6A0",
  screenText: "#F5F1E8",
  shadow: "rgba(64, 78, 60, 0.2)",
  vignetteClear: "rgba(61, 75, 83, 0)",
} as const
const RANDOM_SEED = 7_346
const GRASS_PATCH_ATTEMPTS = 42
const GRASS_STROKES_MIN = 2
const GRASS_STROKES_VARIATION = 2
const GRASS_STROKE_HEIGHT_MIN = 2
const GRASS_STROKE_HEIGHT_VARIATION = 3
const GRASS_STROKE_SPREAD = 7
const GRASS_PATH_CLEARANCE = 12
const GRASS_SKIP_NEAR_PATH_CHANCE = 0.82
const GRASS_OPACITY_MIN = 0.12
const GRASS_OPACITY_VARIATION = 0.1
const HORIZON_Y = 119
const GROUND_Y = 128
const FULL_CIRCLE_RADIANS = Math.PI * 2
const MAX_PROGRESS = 1
const MIN_PROGRESS = 0
const COLLAPSE_DURATION_SECONDS = 0.9
const COLLAPSE_FALL_ANGLE = Math.PI / 2
const COLLAPSE_GROUND_DROP = 12
const POST_COLLAPSE_FADE_SECONDS = 2.8
const SWAY_SPEED = 2
const SWAY_AMPLITUDE = 0.04
const SWAY_RAMP_SECONDS = 3
const PRE_FAINT_SWAY_SPEED = 1.4
const PRE_FAINT_SWAY_DISTANCE = 2.2
const WALKING_SPEED = 4.5
const RUNNING_SPEED = 9
const WALKING_STRIDE = 5
const RUNNING_STRIDE = 10
const WALKING_BOB = 1.5
const RUNNING_BOB = 3
const RUNNING_LEAN = 0.08
const FIRST_PERSON_TILT_SCALE = 0.015
const FIRST_PERSON_COLLAPSE_TILT = 0.5
const FIRST_PERSON_DROP = 58
const FIRST_PERSON_ARM_BOB = 1.4
const FIRST_PERSON_ARM_SWAY = 0.08
const FIRST_PERSON_VIGNETTE_STRENGTH = 0.84
const PRE_FAINT_VIGNETTE_STRENGTH = 0.52
const VIGNETTE_INNER_RADIUS = 42
const VIGNETTE_OUTER_RADIUS = 240
const VIGNETTE_RGB = "49, 62, 70"
const DIM_OVERLAY_RGB = "64, 73, 78"
const TREE_PARALLAX_SCALE = 0.24
const FAR_HILL_PARALLAX_SCALE = 0.025
const NEAR_HILL_PARALLAX_SCALE = 0.075
const GRASS_PARALLAX_SCALE = 0.95
const PATH_TOP_LEFT = 193
const PATH_TOP_RIGHT = 207
const PATH_BOTTOM_LEFT = 80
const PATH_BOTTOM_RIGHT = 320
const THIRD_PERSON_FEET_Y = SCENE_HEIGHT * 0.85
const PERSON_HEAD_CENTER_Y = -93
const PERSON_HEAD_RADIUS_X = 8
const PERSON_HEAD_RADIUS_Y = 7
const PERSON_NECK_TOP = -86
const PERSON_NECK_HEIGHT = 5
const PERSON_SHOULDER_Y = -78
const PERSON_HIP_Y = -43
const PERSON_ARM_ELBOW_Y = -57
const PERSON_ARM_WRIST_Y = -40
const PERSON_EAR_RADIUS_X = 2.4
const PERSON_EAR_RADIUS_Y = 3
const PERSON_KNEE_Y = -22
const FIRST_PERSON_WRIST_X = 265
const FIRST_PERSON_WRIST_Y = 170
const FIRST_PERSON_WATCH_WIDTH = 64
const FIRST_PERSON_WATCH_HEIGHT = 36
const FIRST_PERSON_SCREEN_WIDTH = 50
const FIRST_PERSON_SCREEN_HEIGHT = 28
const FIRST_PERSON_WATCH_OFFSET_X = -6
const FIRST_PERSON_SCREEN_FONT = "600 12px sans-serif"
const FIRST_PERSON_SCREEN_TEXT_X = 7
const FIRST_PERSON_SCREEN_HEART_X = -15
const FIRST_PERSON_SCREEN_HEART_Y = 0
const FIRST_PERSON_ARM_ROTATION = -0.04
const TREE_POSITIONS = [
  { x: 54, y: 126, scale: 0.72 },
  { x: 134, y: 129, scale: 0.54 },
  { x: 337, y: 126, scale: 0.8 },
] as const
const GRASS_PATCH_COLORS = COLORS.grassPatches

function createSeededRandom(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state * 1_664_525 + 1_013_904_223) >>> 0
    return state / 4_294_967_296
  }
}

function pathHalfWidthAt(y: number): number {
  const progress = Math.min(
    MAX_PROGRESS,
    Math.max(MIN_PROGRESS, (y - HORIZON_Y) / (SCENE_HEIGHT - HORIZON_Y)),
  )
  const topHalfWidth = (PATH_TOP_RIGHT - PATH_TOP_LEFT) / 2
  const bottomHalfWidth = (PATH_BOTTOM_RIGHT - PATH_BOTTOM_LEFT) / 2
  return topHalfWidth + (bottomHalfWidth - topHalfWidth) * progress
}

function createGroundDetails(): readonly GrassPatch[] {
  const random = createSeededRandom(RANDOM_SEED)
  const patches: GrassPatch[] = []
  for (let patchIndex = 0; patchIndex < GRASS_PATCH_ATTEMPTS; patchIndex++) {
    const x = random() * SCENE_WIDTH
    const y = GROUND_Y + random() * (SCENE_HEIGHT - GROUND_Y)
    const nearPath = Math.abs(x - SCENE_WIDTH / 2) < pathHalfWidthAt(y) + GRASS_PATH_CLEARANCE
    if (nearPath && random() < GRASS_SKIP_NEAR_PATH_CHANCE) continue

    const strokeCount =
      GRASS_STROKES_MIN + Math.floor(random() * GRASS_STROKES_VARIATION)
    const strokes = Array.from({ length: strokeCount }, () => ({
      offset: (random() - 0.5) * GRASS_STROKE_SPREAD,
      height: GRASS_STROKE_HEIGHT_MIN + random() * GRASS_STROKE_HEIGHT_VARIATION,
      lean: (random() - 0.5) * 2,
    }))
    patches.push({
      x,
      y,
      opacity: GRASS_OPACITY_MIN + random() * GRASS_OPACITY_VARIATION,
      colorIndex: Math.floor(random() * GRASS_PATCH_COLORS.length),
      strokes,
    })
  }
  return patches
}

const GRASS_PATCHES = createGroundDetails()

function wrapPosition(position: number, period: number): number {
  return ((position % period) + period) % period
}

function drawSky(ctx: CanvasRenderingContext2D): void {
  const skyGradient = ctx.createLinearGradient(0, 0, 0, HORIZON_Y + 20)
  skyGradient.addColorStop(0, COLORS.skyTop)
  skyGradient.addColorStop(1, COLORS.skyHorizon)
  ctx.fillStyle = skyGradient
  ctx.fillRect(0, 0, SCENE_WIDTH, HORIZON_Y + 20)

  const sunGlow = ctx.createRadialGradient(326, 38, 3, 326, 38, 35)
  sunGlow.addColorStop(0, COLORS.sunCore)
  sunGlow.addColorStop(1, COLORS.sunGlow)
  ctx.fillStyle = sunGlow
  ctx.beginPath()
  ctx.arc(326, 38, 35, 0, FULL_CIRCLE_RADIANS)
  ctx.fill()
}

function drawHillLayer(
  ctx: CanvasRenderingContext2D,
  baseY: number,
  amplitude: number,
  scroll: number,
  color: string,
): void {
  ctx.save()
  ctx.translate(-wrapPosition(scroll, SCENE_WIDTH), 0)
  ctx.fillStyle = color
  for (let tileIndex = -1; tileIndex <= 1; tileIndex++) {
    const tileX = tileIndex * SCENE_WIDTH
    ctx.beginPath()
    ctx.moveTo(tileX, baseY)
    ctx.bezierCurveTo(
      tileX + 80,
      baseY - amplitude,
      tileX + 118,
      baseY - amplitude * 1.1,
      tileX + 180,
      baseY - amplitude * 0.48,
    )
    ctx.bezierCurveTo(
      tileX + 250,
      baseY + amplitude * 0.08,
      tileX + 310,
      baseY - amplitude * 0.92,
      tileX + SCENE_WIDTH,
      baseY - amplitude * 0.32,
    )
    ctx.lineTo(tileX + SCENE_WIDTH, SCENE_HEIGHT)
    ctx.lineTo(tileX, SCENE_HEIGHT)
    ctx.closePath()
    ctx.fill()
  }
  ctx.restore()
}

function drawTree(
  ctx: CanvasRenderingContext2D,
  x: number,
  groundY: number,
  scale: number,
): void {
  ctx.save()
  ctx.translate(x, groundY)
  ctx.scale(scale, scale)
  ctx.fillStyle = COLORS.treeTrunk
  ctx.fillRect(-2.5, -17, 5, 18)
  ctx.fillStyle = COLORS.treeLeaves
  ctx.beginPath()
  ctx.arc(0, -26, 13, 0, FULL_CIRCLE_RADIANS)
  ctx.arc(-8, -20, 9, 0, FULL_CIRCLE_RADIANS)
  ctx.arc(8, -20, 9, 0, FULL_CIRCLE_RADIANS)
  ctx.fill()
  ctx.fillStyle = COLORS.treeLeavesLight
  ctx.beginPath()
  ctx.arc(-3, -29, 6, 0, FULL_CIRCLE_RADIANS)
  ctx.fill()
  ctx.restore()
}

function drawTrees(ctx: CanvasRenderingContext2D, scroll: number): void {
  for (const tree of TREE_POSITIONS) {
    const x = wrapPosition(
      tree.x - scroll * TREE_PARALLAX_SCALE + 50,
      SCENE_WIDTH + 100,
    ) - 50
    drawTree(ctx, x, tree.y, tree.scale)
  }
}

function drawGround(ctx: CanvasRenderingContext2D): void {
  const grassGradient = ctx.createLinearGradient(0, GROUND_Y, 0, SCENE_HEIGHT)
  grassGradient.addColorStop(0, COLORS.grassTop)
  grassGradient.addColorStop(1, COLORS.grassBottom)
  ctx.fillStyle = grassGradient
  ctx.fillRect(0, GROUND_Y, SCENE_WIDTH, SCENE_HEIGHT - GROUND_Y)
}

function drawGroundDetails(ctx: CanvasRenderingContext2D, scroll: number): void {
  for (const patch of GRASS_PATCHES) {
    const x = wrapPosition(patch.x - scroll * GRASS_PARALLAX_SCALE, SCENE_WIDTH)
    ctx.save()
    ctx.globalAlpha = patch.opacity
    ctx.strokeStyle = GRASS_PATCH_COLORS[patch.colorIndex]
    ctx.lineWidth = 1
    ctx.lineCap = "round"
    ctx.beginPath()
    for (const stroke of patch.strokes) {
      const strokeX = x + stroke.offset
      ctx.moveTo(strokeX, patch.y)
      ctx.lineTo(strokeX + stroke.lean, patch.y - stroke.height)
    }
    ctx.stroke()
    ctx.restore()
  }
}

function drawPath(ctx: CanvasRenderingContext2D): void {
  const pathGradient = ctx.createLinearGradient(0, HORIZON_Y, 0, SCENE_HEIGHT)
  pathGradient.addColorStop(0, COLORS.pathTop)
  pathGradient.addColorStop(1, COLORS.pathBottom)
  ctx.fillStyle = pathGradient
  ctx.beginPath()
  ctx.moveTo(PATH_TOP_LEFT, HORIZON_Y)
  ctx.lineTo(PATH_TOP_RIGHT, HORIZON_Y)
  ctx.lineTo(PATH_BOTTOM_RIGHT, SCENE_HEIGHT)
  ctx.lineTo(PATH_BOTTOM_LEFT, SCENE_HEIGHT)
  ctx.closePath()
  ctx.fill()

  ctx.strokeStyle = "rgba(132, 119, 88, 0.12)"
  ctx.lineWidth = 4
  ctx.beginPath()
  ctx.moveTo(PATH_TOP_LEFT, HORIZON_Y)
  ctx.lineTo(PATH_BOTTOM_LEFT, SCENE_HEIGHT)
  ctx.moveTo(PATH_TOP_RIGHT, HORIZON_Y)
  ctx.lineTo(PATH_BOTTOM_RIGHT, SCENE_HEIGHT)
  ctx.stroke()
  ctx.strokeStyle = COLORS.pathEdge
  ctx.lineWidth = 1
  ctx.stroke()
}

function drawField(ctx: CanvasRenderingContext2D, movementDistance: number): void {
  drawSky(ctx)
  drawHillLayer(ctx, 126, 28, movementDistance * FAR_HILL_PARALLAX_SCALE, COLORS.farHill)
  drawHillLayer(ctx, 139, 20, movementDistance * NEAR_HILL_PARALLAX_SCALE, COLORS.nearHill)
  drawTrees(ctx, movementDistance)
  drawGround(ctx)
  drawGroundDetails(ctx, movementDistance)
  drawPath(ctx)
}

function drawShadow(
  ctx: CanvasRenderingContext2D,
  groundY: number,
  collapseProgress: number,
): void {
  ctx.fillStyle = COLORS.shadow
  ctx.beginPath()
  ctx.ellipse(
    SCENE_WIDTH / 2,
    groundY + 3,
    21 + collapseProgress * 45,
    4 + collapseProgress * 4,
    0,
    0,
    FULL_CIRCLE_RADIANS,
  )
  ctx.fill()
}

function drawShoe(ctx: CanvasRenderingContext2D, x: number, stride: number): void {
  ctx.save()
  ctx.translate(x, -1)
  ctx.rotate(stride * 0.015)
  ctx.fillStyle = COLORS.personShoes
  ctx.beginPath()
  ctx.ellipse(3, 0, 8, 3.8, 0, 0, FULL_CIRCLE_RADIANS)
  ctx.fill()
  ctx.restore()
}

function drawLeg(
  ctx: CanvasRenderingContext2D,
  side: -1 | 1,
  stride: number,
  kneeBend: number,
): void {
  const hipX = side * 6
  const kneeX = hipX + stride * 0.55
  const ankleX = hipX + stride
  ctx.strokeStyle = COLORS.personPants
  ctx.lineWidth = 10
  ctx.lineCap = "round"
  ctx.lineJoin = "round"
  ctx.beginPath()
  ctx.moveTo(hipX, PERSON_HIP_Y)
  ctx.lineTo(kneeX, PERSON_KNEE_Y + kneeBend)
  ctx.lineTo(ankleX, 0)
  ctx.stroke()
  drawShoe(ctx, ankleX, stride)
}

function drawArm(
  ctx: CanvasRenderingContext2D,
  side: -1 | 1,
  swing: number,
  stride: number,
): void {
  const shoulderX = side * 13
  const elbowX = side * 15 + swing * 0.55
  const wristX = side * 16 + swing
  const wristY = PERSON_ARM_WRIST_Y
  ctx.strokeStyle = COLORS.personSleeve
  ctx.lineWidth = 8
  ctx.lineCap = "round"
  ctx.beginPath()
  ctx.moveTo(shoulderX, PERSON_SHOULDER_Y + 4)
  ctx.quadraticCurveTo(elbowX, PERSON_ARM_ELBOW_Y, wristX, wristY + 2)
  ctx.stroke()
  ctx.strokeStyle = COLORS.personSkin
  ctx.lineWidth = 4
  ctx.beginPath()
  ctx.moveTo(wristX, wristY + 2)
  ctx.lineTo(wristX + swing * 0.12, wristY)
  ctx.stroke()
  ctx.fillStyle = COLORS.personSkin
  ctx.beginPath()
  ctx.arc(wristX + swing * 0.12, wristY, 3, 0, FULL_CIRCLE_RADIANS)
  ctx.fill()

  if (side === 1) {
    ctx.save()
    ctx.translate(wristX, wristY - 5)
    ctx.rotate(stride * 0.025)
    ctx.fillStyle = COLORS.band
    ctx.fillRect(-5, -2.5, 10, 5)
    ctx.fillStyle = COLORS.bandScreen
    ctx.fillRect(-2.5, -1.5, 5, 3)
    ctx.restore()
  }
}

function drawPerson(
  ctx: CanvasRenderingContext2D,
  groundY: number,
  collapseProgress: number,
  tilt: number,
  bob: number,
  stride: number,
  kneeBend: number,
): void {
  drawShadow(ctx, groundY, collapseProgress)
  ctx.save()
  ctx.translate(SCENE_WIDTH / 2, groundY)
  ctx.rotate(tilt)
  ctx.translate(0, -bob)

  const gaitStrength = Math.abs(stride)
  drawLeg(ctx, -1, stride, kneeBend * gaitStrength)
  drawLeg(ctx, 1, -stride, kneeBend * gaitStrength)

  ctx.fillStyle = COLORS.personShirt
  ctx.beginPath()
  ctx.moveTo(-14, PERSON_SHOULDER_Y)
  ctx.quadraticCurveTo(-17, PERSON_SHOULDER_Y + 2, -16, PERSON_SHOULDER_Y + 9)
  ctx.lineTo(-11, PERSON_HIP_Y)
  ctx.quadraticCurveTo(0, PERSON_HIP_Y + 3, 11, PERSON_HIP_Y)
  ctx.lineTo(16, PERSON_SHOULDER_Y + 9)
  ctx.quadraticCurveTo(17, PERSON_SHOULDER_Y + 2, 14, PERSON_SHOULDER_Y)
  ctx.closePath()
  ctx.fill()

  drawArm(ctx, -1, -stride * 2.5, stride)
  drawArm(ctx, 1, stride * 2.5, stride)

  ctx.fillStyle = COLORS.personSkin
  ctx.fillRect(-3, PERSON_NECK_TOP, 6, PERSON_NECK_HEIGHT)
  ctx.beginPath()
  ctx.ellipse(
    -PERSON_HEAD_RADIUS_X + 0.4,
    PERSON_HEAD_CENTER_Y,
    PERSON_EAR_RADIUS_X,
    PERSON_EAR_RADIUS_Y,
    0,
    0,
    FULL_CIRCLE_RADIANS,
  )
  ctx.ellipse(
    PERSON_HEAD_RADIUS_X - 0.4,
    PERSON_HEAD_CENTER_Y,
    PERSON_EAR_RADIUS_X,
    PERSON_EAR_RADIUS_Y,
    0,
    0,
    FULL_CIRCLE_RADIANS,
  )
  ctx.fill()
  ctx.fillStyle = COLORS.personHair
  ctx.beginPath()
  ctx.ellipse(
    0,
    PERSON_HEAD_CENTER_Y,
    PERSON_HEAD_RADIUS_X,
    PERSON_HEAD_RADIUS_Y,
    0,
    0,
    FULL_CIRCLE_RADIANS,
  )
  ctx.fill()
  ctx.strokeStyle = "#796553"
  ctx.lineWidth = 1
  ctx.beginPath()
  ctx.moveTo(-4, PERSON_HEAD_CENTER_Y - 5)
  ctx.quadraticCurveTo(-2, PERSON_HEAD_CENTER_Y - 7, 1, PERSON_HEAD_CENTER_Y - 6)
  ctx.stroke()
  ctx.restore()
}

function drawFirstPersonArm(
  ctx: CanvasRenderingContext2D,
  gaitSwing: number,
  heartRate: number | undefined,
): void {
  ctx.save()
  ctx.translate(0, gaitSwing * FIRST_PERSON_ARM_BOB)
  ctx.translate(FIRST_PERSON_WRIST_X, FIRST_PERSON_WRIST_Y)
  ctx.rotate(FIRST_PERSON_ARM_ROTATION + gaitSwing * FIRST_PERSON_ARM_SWAY)

  ctx.fillStyle = COLORS.personSkin
  ctx.beginPath()
  ctx.moveTo(-72, -12)
  ctx.quadraticCurveTo(-38, -16, -7, -12)
  ctx.lineTo(11, -10)
  ctx.lineTo(11, 10)
  ctx.quadraticCurveTo(-33, 15, -72, 12)
  ctx.closePath()
  ctx.fill()

  ctx.fillStyle = COLORS.firstPersonSleeve
  ctx.beginPath()
  ctx.moveTo(-FIRST_PERSON_WRIST_X - 30, -24)
  ctx.lineTo(-67, -16)
  ctx.lineTo(-57, -13)
  ctx.lineTo(-57, 14)
  ctx.lineTo(-68, 18)
  ctx.lineTo(-FIRST_PERSON_WRIST_X - 26, 48)
  ctx.closePath()
  ctx.fill()
  ctx.strokeStyle = "#91A09A"
  ctx.lineWidth = 2
  ctx.beginPath()
  ctx.moveTo(-62, -13)
  ctx.lineTo(-62, 15)
  ctx.stroke()

  ctx.fillStyle = COLORS.personSkin
  ctx.beginPath()
  ctx.moveTo(-60, -11)
  ctx.quadraticCurveTo(-35, -13, -8, -10)
  ctx.lineTo(11, -9)
  ctx.quadraticCurveTo(17, -7, 17, -2)
  ctx.lineTo(17, 5)
  ctx.quadraticCurveTo(14, 11, 7, 11)
  ctx.lineTo(-14, 9)
  ctx.quadraticCurveTo(-38, 13, -60, 10)
  ctx.closePath()
  ctx.fill()

  ctx.beginPath()
  ctx.moveTo(8, -11)
  ctx.lineTo(36, -11)
  ctx.quadraticCurveTo(43, -11, 44, -7)
  ctx.lineTo(47, -6)
  ctx.quadraticCurveTo(52, -5, 51, -1)
  ctx.lineTo(54, 1)
  ctx.quadraticCurveTo(56, 5, 52, 8)
  ctx.quadraticCurveTo(49, 11, 42, 10)
  ctx.lineTo(18, 9)
  ctx.quadraticCurveTo(11, 8, 8, 4)
  ctx.closePath()
  ctx.fill()

  ctx.fillStyle = COLORS.personSkin
  ctx.beginPath()
  ctx.moveTo(13, 4)
  ctx.quadraticCurveTo(18, 6, 25, 8)
  ctx.quadraticCurveTo(31, 10, 31, 14)
  ctx.quadraticCurveTo(30, 18, 25, 17)
  ctx.lineTo(14, 12)
  ctx.quadraticCurveTo(10, 9, 13, 4)
  ctx.fill()

  ctx.strokeStyle = "rgba(120, 78, 60, 0.24)"
  ctx.lineWidth = 0.8
  ctx.beginPath()
  ctx.moveTo(40, -8)
  ctx.quadraticCurveTo(42, -3, 41, 2)
  ctx.moveTo(46, -5)
  ctx.quadraticCurveTo(48, 0, 47, 4)
  ctx.moveTo(51, 0)
  ctx.quadraticCurveTo(52, 3, 50, 6)
  ctx.stroke()

  ctx.save()
  ctx.translate(FIRST_PERSON_WATCH_OFFSET_X, 0)
  ctx.fillStyle = COLORS.band
  ctx.beginPath()
  ctx.roundRect(
    -FIRST_PERSON_WATCH_WIDTH / 2,
    -FIRST_PERSON_WATCH_HEIGHT / 2,
    FIRST_PERSON_WATCH_WIDTH,
    FIRST_PERSON_WATCH_HEIGHT,
    8,
  )
  ctx.fill()
  ctx.fillStyle = COLORS.bandScreen
  ctx.beginPath()
  ctx.roundRect(
    -FIRST_PERSON_SCREEN_WIDTH / 2,
    -FIRST_PERSON_SCREEN_HEIGHT / 2,
    FIRST_PERSON_SCREEN_WIDTH,
    FIRST_PERSON_SCREEN_HEIGHT,
    5,
  )
  ctx.fill()

  ctx.strokeStyle = COLORS.screenHeart
  ctx.fillStyle = COLORS.screenHeart
  ctx.lineWidth = 1.3
  ctx.beginPath()
  ctx.moveTo(FIRST_PERSON_SCREEN_HEART_X, FIRST_PERSON_SCREEN_HEART_Y)
  ctx.bezierCurveTo(-18, -4, -13, -5, FIRST_PERSON_SCREEN_HEART_X + 1, -1.5)
  ctx.bezierCurveTo(-11, -5, -8, -4, FIRST_PERSON_SCREEN_HEART_X + 4, 0)
  ctx.lineTo(FIRST_PERSON_SCREEN_HEART_X + 1, 4)
  ctx.closePath()
  ctx.fill()
  ctx.stroke()
  ctx.fillStyle = COLORS.screenText
  ctx.font = FIRST_PERSON_SCREEN_FONT
  ctx.textAlign = "center"
  ctx.textBaseline = "middle"
  ctx.fillText(heartRate === undefined ? "--" : String(heartRate), FIRST_PERSON_SCREEN_TEXT_X, 0)
  ctx.restore()
  ctx.restore()
}

function drawVignette(
  ctx: CanvasRenderingContext2D,
  strength: number,
): void {
  if (strength <= MIN_PROGRESS) return
  const vignette = ctx.createRadialGradient(
    SCENE_WIDTH / 2,
    SCENE_HEIGHT / 2,
    VIGNETTE_INNER_RADIUS,
    SCENE_WIDTH / 2,
    SCENE_HEIGHT / 2,
    VIGNETTE_OUTER_RADIUS,
  )
  vignette.addColorStop(0, COLORS.vignetteClear)
  vignette.addColorStop(1, `rgba(${VIGNETTE_RGB}, ${strength})`)
  ctx.fillStyle = vignette
  ctx.fillRect(0, 0, SCENE_WIDTH, SCENE_HEIGHT)
}

function drawScene(
  ctx: CanvasRenderingContext2D,
  camera: Camera,
  scenario: Scenario,
  scenarioStartedAt: number,
  heartRate: number | undefined,
  now: number,
): void {
  const elapsedSeconds = Math.max(0, (now - scenarioStartedAt) / 1000)
  const isFaint = scenario === "faint"
  const collapseProgress = isFaint
    ? Math.min(
        MAX_PROGRESS,
        Math.max(
          MIN_PROGRESS,
          (elapsedSeconds - FAINT_COLLAPSE_AT) / COLLAPSE_DURATION_SECONDS,
        ),
      )
    : MIN_PROGRESS
  const sway =
    isFaint && collapseProgress === MIN_PROGRESS
      ? Math.sin(elapsedSeconds * SWAY_SPEED) *
        SWAY_AMPLITUDE *
        Math.min(MAX_PROGRESS, elapsedSeconds / SWAY_RAMP_SECONDS)
      : MIN_PROGRESS
  const movementSpeed =
    scenario === "run" ? RUNNING_SPEED : scenario === "walk" ? WALKING_SPEED : MIN_PROGRESS
  const gaitSwing = Math.sin(elapsedSeconds * movementSpeed)
  const movementDistance = elapsedSeconds * movementSpeed

  ctx.clearRect(0, 0, SCENE_WIDTH, SCENE_HEIGHT)
  if (camera === "first") {
    const preFaintProgress = isFaint
      ? Math.min(MAX_PROGRESS, elapsedSeconds / FAINT_COLLAPSE_AT)
      : MIN_PROGRESS
    const collapseFade = isFaint
      ? Math.min(
          MAX_PROGRESS,
          Math.max(
            MIN_PROGRESS,
            (elapsedSeconds - FAINT_COLLAPSE_AT - COLLAPSE_DURATION_SECONDS) /
              POST_COLLAPSE_FADE_SECONDS,
          ),
        )
      : MIN_PROGRESS
    const cameraTilt = isFaint
      ? collapseProgress * FIRST_PERSON_COLLAPSE_TILT + sway
      : gaitSwing * FIRST_PERSON_TILT_SCALE * (movementSpeed / WALKING_SPEED)
    const cameraBob = movementSpeed
      ? gaitSwing * (scenario === "run" ? RUNNING_BOB : WALKING_BOB)
      : MIN_PROGRESS

    ctx.save()
    ctx.filter = isFaint && collapseProgress === MIN_PROGRESS
      ? `blur(${1 + preFaintProgress}px)`
      : "none"
    ctx.translate(SCENE_WIDTH / 2, SCENE_HEIGHT / 2)
    ctx.rotate(cameraTilt)
    ctx.translate(
      -SCENE_WIDTH / 2,
      -SCENE_HEIGHT / 2 + cameraBob - collapseProgress * FIRST_PERSON_DROP,
    )
    drawField(ctx, movementDistance)
    drawFirstPersonArm(ctx, movementSpeed ? gaitSwing : MIN_PROGRESS, heartRate)
    ctx.restore()

    drawVignette(
      ctx,
      isFaint
        ? collapseProgress > MIN_PROGRESS
          ? FIRST_PERSON_VIGNETTE_STRENGTH
          : preFaintProgress * PRE_FAINT_VIGNETTE_STRENGTH
        : MIN_PROGRESS,
    )
    if (collapseFade > MIN_PROGRESS) {
      ctx.fillStyle = `rgba(${DIM_OVERLAY_RGB}, ${collapseFade * 0.62})`
      ctx.fillRect(0, 0, SCENE_WIDTH, SCENE_HEIGHT)
    }
    return
  }

  drawField(ctx, movementDistance)
  const preFaint = isFaint && collapseProgress === MIN_PROGRESS
  const gentleSway = preFaint
    ? Math.sin(elapsedSeconds * PRE_FAINT_SWAY_SPEED) * PRE_FAINT_SWAY_DISTANCE
    : MIN_PROGRESS
  const stride = gaitSwing * (scenario === "run" ? RUNNING_STRIDE : WALKING_STRIDE)
  const bob = movementSpeed
    ? Math.abs(gaitSwing) * (scenario === "run" ? RUNNING_BOB : WALKING_BOB)
    : MIN_PROGRESS
  const groundY = THIRD_PERSON_FEET_Y + collapseProgress * COLLAPSE_GROUND_DROP
  const lean = scenario === "run" ? -RUNNING_LEAN : MIN_PROGRESS
  const kneeBend = preFaint ? 3 + Math.abs(sway) * 8 : MIN_PROGRESS
  ctx.save()
  ctx.translate(gentleSway, 0)
  drawPerson(
    ctx,
    groundY,
    collapseProgress,
    collapseProgress * COLLAPSE_FALL_ANGLE + sway + lean,
    bob,
    stride,
    kneeBend,
  )
  ctx.restore()
}

function scenarioLabel(scenario: Scenario, elapsedSeconds: number): string {
  if (scenario !== "faint") return SCENARIO_LABELS[scenario]
  return elapsedSeconds < FAINT_COLLAPSE_AT ? "Pre-faint" : "Collapse"
}

/** Renders a crisp animated camera view of the wearer and surrounding scene. */
export function SceneCanvas({
  camera,
  scenario,
  scenarioStartedAt,
}: SceneCanvasProps): JSX.Element {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const heartRate = useSimulatorStore((state) => state.readings.at(-1)?.hr)
  const propsRef = useRef({ camera, scenario, scenarioStartedAt, heartRate })
  useLayoutEffect(() => {
    propsRef.current = { camera, scenario, scenarioStartedAt, heartRate }
  }, [camera, scenario, scenarioStartedAt, heartRate])

  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext("2d")
    if (!canvas || !ctx) return

    let frameId = 0
    let cssWidth = 0
    let cssHeight = 0
    let lastDrawAt = 0
    let needsRedraw = true

    const scheduleFrame = (): void => {
      if (frameId === 0 && document.visibilityState !== "hidden") {
        frameId = requestAnimationFrame(drawFrame)
      }
    }

    const resizeCanvas = (): void => {
      const bounds = canvas.getBoundingClientRect()
      if (bounds.width <= 0 || bounds.height <= 0) return
      cssWidth = bounds.width
      cssHeight = bounds.height
      const dpr = window.devicePixelRatio || 1
      const pixelWidth = Math.round(cssWidth * dpr)
      const pixelHeight = Math.round(cssHeight * dpr)
      if (canvas.width !== pixelWidth) canvas.width = pixelWidth
      if (canvas.height !== pixelHeight) canvas.height = pixelHeight
      ctx.setTransform(1, 0, 0, 1, 0, 0)
      ctx.scale(dpr, dpr)
      ctx.scale(cssWidth / SCENE_WIDTH, cssHeight / SCENE_HEIGHT)
      needsRedraw = true
      scheduleFrame()
    }

    const drawFrame = (timestamp: number): void => {
      frameId = 0
      if (document.visibilityState === "hidden") return
      if (needsRedraw || timestamp - lastDrawAt >= FRAME_INTERVAL_MS) {
        const currentProps = propsRef.current
        drawScene(
          ctx,
          currentProps.camera,
          currentProps.scenario,
          currentProps.scenarioStartedAt,
          currentProps.heartRate,
          Date.now(),
        )
        lastDrawAt = timestamp
        needsRedraw = false
      }
      scheduleFrame()
    }

    const handleVisibilityChange = (): void => {
      if (document.visibilityState === "hidden") {
        if (frameId !== 0) cancelAnimationFrame(frameId)
        frameId = 0
        return
      }
      lastDrawAt = 0
      needsRedraw = true
      scheduleFrame()
    }

    const resizeObserver = new ResizeObserver(resizeCanvas)
    resizeObserver.observe(canvas)
    document.addEventListener("visibilitychange", handleVisibilityChange)
    resizeCanvas()
    scheduleFrame()

    return () => {
      resizeObserver.disconnect()
      document.removeEventListener("visibilitychange", handleVisibilityChange)
      if (frameId !== 0) cancelAnimationFrame(frameId)
    }
  }, [])

  const elapsedSeconds = Math.max(0, (Date.now() - scenarioStartedAt) / 1000)
  return (
    <canvas
      ref={canvasRef}
      width={SCENE_WIDTH}
      height={SCENE_HEIGHT}
      className="block h-full w-full object-cover"
      role="img"
      aria-label={`Simulated wearer, ${scenarioLabel(scenario, elapsedSeconds).toLowerCase()}, ${camera}-person view`}
    />
  )
}
