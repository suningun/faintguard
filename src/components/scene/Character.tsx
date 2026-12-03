import { useEffect, useMemo, useRef, type JSX } from "react"
import { useFrame } from "@react-three/fiber"
import { useAnimations, useGLTF } from "@react-three/drei"
import {
  Box3,
  Group,
  LoopOnce,
  LoopRepeat,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  SkinnedMesh,
  Vector3,
  type AnimationAction,
  type Material,
  type Object3D,
  type Texture,
} from "three"
import { clone as cloneSkinnedModel } from "three/addons/utils/SkeletonUtils.js"
import type { Camera, Scenario } from "@/lib/types"
import { FAINT_COLLAPSE_AT } from "@/sim/bandSimulator"

type CharacterProps = {
  readonly camera: Camera
  readonly scenario: Scenario
  readonly scenarioStartedAt: number
}

type ModelInstance = {
  readonly root: Group
  readonly scene: Object3D
}

const MODEL_URL = "/models/character.glb"
const MODEL_HEIGHT_METERS = 1.75
const MODEL_FORWARD_YAW = Math.PI
const CLIP_CROSSFADE_SECONDS = 0.3
const MODEL_BODY_ERROR =
  "character.glb has no body (mesh) — re-export Idle.fbx from Mixamo With Skin"
const CLIP_NAMES = {
  stand: "Idle",
  walk: "Walk",
  run: "Run",
  preFaint: "DizzyIdle",
  collapse: "Fall",
} as const
const REPORTED_MISSING_CLIPS = new Set<string>()
let hasLoggedModelDimensions = false

type ClipName = (typeof CLIP_NAMES)[keyof typeof CLIP_NAMES]

function cloneStandardMaterialMaps(
  source: MeshStandardMaterial,
  destination: MeshStandardMaterial,
): void {
  destination.map = source.map?.clone() ?? null
  destination.alphaMap = source.alphaMap?.clone() ?? null
  destination.aoMap = source.aoMap?.clone() ?? null
  destination.bumpMap = source.bumpMap?.clone() ?? null
  destination.displacementMap = source.displacementMap?.clone() ?? null
  destination.emissiveMap = source.emissiveMap?.clone() ?? null
  destination.envMap = source.envMap?.clone() ?? null
  destination.lightMap = source.lightMap?.clone() ?? null
  destination.metalnessMap = source.metalnessMap?.clone() ?? null
  destination.normalMap = source.normalMap?.clone() ?? null
  destination.roughnessMap = source.roughnessMap?.clone() ?? null
}

function cloneMaterial(source: Material): Material {
  const destination = source.clone()
  if (source instanceof MeshStandardMaterial && destination instanceof MeshStandardMaterial) {
    cloneStandardMaterialMaps(source, destination)
  }
  if (source instanceof MeshPhysicalMaterial && destination instanceof MeshPhysicalMaterial) {
    destination.clearcoatMap = source.clearcoatMap?.clone() ?? null
    destination.clearcoatNormalMap = source.clearcoatNormalMap?.clone() ?? null
    destination.clearcoatRoughnessMap = source.clearcoatRoughnessMap?.clone() ?? null
    destination.iridescenceMap = source.iridescenceMap?.clone() ?? null
    destination.iridescenceThicknessMap = source.iridescenceThicknessMap?.clone() ?? null
    destination.sheenColorMap = source.sheenColorMap?.clone() ?? null
    destination.sheenRoughnessMap = source.sheenRoughnessMap?.clone() ?? null
    destination.specularColorMap = source.specularColorMap?.clone() ?? null
    destination.specularIntensityMap = source.specularIntensityMap?.clone() ?? null
    destination.transmissionMap = source.transmissionMap?.clone() ?? null
  }
  return destination
}

function cloneModel(source: Object3D): ModelInstance {
  const scene = cloneSkinnedModel(source)
  scene.traverse((child) => {
    if (!(child instanceof Mesh)) return
    child.geometry = child.geometry.clone()
    child.material = Array.isArray(child.material)
      ? child.material.map(cloneMaterial)
      : cloneMaterial(child.material)
  })

  const root = new Group()
  root.add(scene)
  normalizeModel(root)
  return { root, scene }
}

function updateSkeletons(root: Group): boolean {
  let hasMesh = false
  root.traverse((child) => {
    if (child instanceof Mesh) hasMesh = true
    if (child instanceof SkinnedMesh) child.skeleton.update()
  })
  return hasMesh
}

function normalizeModel(root: Group): void {
  root.updateMatrixWorld(true)
  if (!updateSkeletons(root)) throw new Error(MODEL_BODY_ERROR)
  const bounds = new Box3().setFromObject(root, true)
  const height = bounds.getSize(new Vector3()).y
  if (!Number.isFinite(height) || height <= 0) throw new Error(MODEL_BODY_ERROR)
  const scale = MODEL_HEIGHT_METERS / height
  const center = bounds.getCenter(new Vector3())

  root.scale.setScalar(scale)
  root.position.set(-center.x * scale, -bounds.min.y * scale, -center.z * scale)
  root.updateMatrixWorld(true)
  updateSkeletons(root)
  const scaledBounds = new Box3().setFromObject(root, true)
  const scaledHeight = scaledBounds.getSize(new Vector3()).y

  if (!hasLoggedModelDimensions) {
    hasLoggedModelDimensions = true
    console.info(
      `Character height before scaling: ${height.toFixed(2)} m; after scaling: ${scaledHeight.toFixed(2)} m.`,
    )
  }
}

function disposeMaterialMaps(material: Material): void {
  const textures: (Texture | null)[] = []
  if (material instanceof MeshStandardMaterial) {
    textures.push(
      material.map,
      material.alphaMap,
      material.aoMap,
      material.bumpMap,
      material.displacementMap,
      material.emissiveMap,
      material.envMap,
      material.lightMap,
      material.metalnessMap,
      material.normalMap,
      material.roughnessMap,
    )
  }
  if (material instanceof MeshPhysicalMaterial) {
    textures.push(
      material.clearcoatMap,
      material.clearcoatNormalMap,
      material.clearcoatRoughnessMap,
      material.iridescenceMap,
      material.iridescenceThicknessMap,
      material.sheenColorMap,
      material.sheenRoughnessMap,
      material.specularColorMap,
      material.specularIntensityMap,
      material.transmissionMap,
    )
  }
  for (const texture of textures) texture?.dispose()
  material.dispose()
}

function disposeModel(scene: Object3D): void {
  scene.traverse((child) => {
    if (!(child instanceof Mesh)) return
    child.geometry.dispose()
    const materials = Array.isArray(child.material) ? child.material : [child.material]
    for (const material of materials) disposeMaterialMaps(material)
  })
}

function getDesiredClip(
  scenario: Scenario,
  scenarioStartedAt: number,
  now: number,
): ClipName {
  if (scenario === "stand") return CLIP_NAMES.stand
  if (scenario === "walk") return CLIP_NAMES.walk
  if (scenario === "run") return CLIP_NAMES.run
  const elapsedSeconds = Math.max(0, (now - scenarioStartedAt) / 1000)
  return elapsedSeconds < FAINT_COLLAPSE_AT ? CLIP_NAMES.preFaint : CLIP_NAMES.collapse
}

/** Loads the animated character, crossfades scenario clips, and owns its cloned resources. */
export function Character({
  camera,
  scenario,
  scenarioStartedAt,
}: CharacterProps): JSX.Element {
  const { scene, animations } = useGLTF(MODEL_URL, true, true)
  const rootRef = useRef<Group>(null)
  const instance = useMemo(() => cloneModel(scene), [scene])
  const { actions } = useAnimations(animations, rootRef)
  const activeClip = useRef<ClipName | null>(null)
  const activeAction = useRef<AnimationAction | null>(null)
  const missingClips = useMemo(
    () => {
      const animationNames = new Set(animations.map((animation) => animation.name))
      return Object.values(CLIP_NAMES).filter((clipName) => !animationNames.has(clipName))
    },
    [animations],
  )

  useEffect(() => {
    if (missingClips.length === 0) return
    const missingClipNames = missingClips.join(", ")
    if (REPORTED_MISSING_CLIPS.has(missingClipNames)) return
    REPORTED_MISSING_CLIPS.add(missingClipNames)
    console.error(
      `Character model is missing animation clip(s): ${missingClipNames}. Keeping Idle animation.`,
    )
  }, [missingClips])

  useEffect(() => () => disposeModel(instance.scene), [instance.scene])

  useFrame(() => {
    const desiredClip = getDesiredClip(scenario, scenarioStartedAt, Date.now())
    const clipName = actions[desiredClip] ? desiredClip : CLIP_NAMES.stand
    if (activeClip.current !== clipName) {
      const nextAction = actions[clipName]
      if (!nextAction) return

      const isFall = clipName === CLIP_NAMES.collapse
      nextAction.reset()
      nextAction.enabled = true
      nextAction.clampWhenFinished = isFall
      nextAction.setLoop(
        isFall ? LoopOnce : LoopRepeat,
        isFall ? 1 : Number.POSITIVE_INFINITY,
      )
      nextAction.play()

      const previousAction = activeAction.current
      if (previousAction) {
        previousAction.crossFadeTo(nextAction, CLIP_CROSSFADE_SECONDS, true)
      } else {
        nextAction.fadeIn(CLIP_CROSSFADE_SECONDS)
      }

      activeClip.current = clipName
      activeAction.current = nextAction
    }
  })

  return (
    <group ref={rootRef} visible={camera === "third"} rotation={[0, MODEL_FORWARD_YAW, 0]}>
      <primitive object={instance.root} dispose={null} />
    </group>
  )
}
