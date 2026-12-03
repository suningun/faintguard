import {
  Component,
  Suspense,
  useEffect,
  useMemo,
  useRef,
  useState,
  type JSX,
  type MutableRefObject,
  type ReactNode,
} from "react"
import { useFrame, useThree } from "@react-three/fiber"
import { Environment } from "@react-three/drei"
import {
  CanvasTexture,
  Color,
  BufferGeometry,
  Mesh,
  RepeatWrapping,
  SRGBColorSpace,
  Texture,
  TextureLoader,
  type Group,
  type Material,
  type Object3D,
} from "three"
import { GLTFLoader, type GLTF } from "three/addons/loaders/GLTFLoader.js"

type WorldProps = {
  readonly speed: { current: number }
}

type StreetAssets = {
  readonly pavement: Texture
  readonly asphalt: Texture
  readonly curb: Texture
  readonly wall: Texture
  readonly streetLamp: GLTF
}

type StreetAssetBoundaryProps = {
  readonly children: ReactNode
  readonly onFailure: (error: Error) => void
}

type StreetAssetBoundaryState = {
  readonly failed: boolean
}

type StreetSegmentProps = {
  readonly index: number
  readonly assets: StreetAssets
}

type ShopHouseProps = {
  readonly side: 1 | -1
  readonly variant: number
  readonly wallTexture: Texture
}

type TreeProps = {
  readonly position: readonly [number, number, number]
}

const STREET_ASSET_PATH = "/env/street/"
const PAVEMENT_URL = `${STREET_ASSET_PATH}pavement_02_diff_1k.webp`
const ASPHALT_URL = `${STREET_ASSET_PATH}asphalt_06_diff_1k.webp`
const CURB_URL = `${STREET_ASSET_PATH}concrete_floor_01_diff_1k.webp`
const HDRI_URL = `${STREET_ASSET_PATH}wide_street_01_1k.hdr`
const STREET_LAMP_URL = `${STREET_ASSET_PATH}kenney-light-curved.glb`
const WORLD_GROUND_LENGTH = 1000
const WORLD_GROUND_CENTER_Z = -480
const SIDEWALK_WIDTH = 10
const SIDEWALK_CENTER_X = 1.2
const ROAD_WIDTH = 8.2
const ROAD_CENTER_X = -8.25
const CURB_CENTER_X = -3.95
const STREET_SEGMENT_LENGTH = 24
const STREET_SEGMENT_COUNT = 6
const STREET_RECYCLE_Z = 14
const STREET_RECYCLE_DISTANCE = STREET_SEGMENT_LENGTH * STREET_SEGMENT_COUNT
const DISTANT_BUILDING_SPACING = 42
const DISTANT_BUILDING_COUNT = 6
const DISTANT_BUILDING_RECYCLE_DISTANCE =
  DISTANT_BUILDING_SPACING * DISTANT_BUILDING_COUNT
const DISTANT_BUILDING_PARALLAX = 0.18
const MAX_FRAME_DELTA_SECONDS = 0.05
const GROUND_SCROLL_SCALE = 0.035
const PAVEMENT_SCROLL_SCALE = 0.048
const ROAD_SCROLL_SCALE = 0.055
const REPORTED_ASSET_FAILURES = new Set<string>()
const SHOP_NAMES = [
  "Soi Nine",
  "River Walk",
  "Mali Pantry",
  "Golden Mango",
  "Morning Lotus",
  "Corner House",
] as const
const FACADE_COLORS = [
  "#E2C9A8",
  "#D9C6B4",
  "#D8D6C7",
  "#E6D3B4",
  "#D6C2AE",
  "#E2D6C1",
] as const
const AWNING_COLORS = [
  "#A85F47",
  "#728875",
  "#C28B53",
  "#7E7163",
  "#B06D57",
  "#6F8581",
] as const
const SEGMENT_INDICES = Array.from({ length: STREET_SEGMENT_COUNT }, (_, index) => index)
const DISTANT_BUILDING_INDICES = Array.from(
  { length: DISTANT_BUILDING_COUNT },
  (_, index) => index,
)

class StreetAssetBoundary extends Component<
  StreetAssetBoundaryProps,
  StreetAssetBoundaryState
> {
  state: StreetAssetBoundaryState = { failed: false }

  static getDerivedStateFromError(): StreetAssetBoundaryState {
    return { failed: true }
  }

  componentDidCatch(error: Error): void {
    this.props.onFailure(error)
  }

  render(): ReactNode {
    return this.state.failed ? null : this.props.children
  }
}

function configureTexture(
  texture: Texture,
  repeatX: number,
  repeatY: number,
): Texture {
  texture.colorSpace = SRGBColorSpace
  texture.wrapS = RepeatWrapping
  texture.wrapT = RepeatWrapping
  texture.repeat.set(repeatX, repeatY)
  texture.needsUpdate = true
  return texture
}

function disposeScene(scene: Object3D): void {
  const geometries = new Set<BufferGeometry>()
  const materials = new Set<Material>()
  const textures = new Set<Texture>()

  scene.traverse((child) => {
    if (!(child instanceof Mesh)) return
    geometries.add(child.geometry)
    const childMaterials = Array.isArray(child.material)
      ? child.material
      : [child.material]
    for (const material of childMaterials) {
      materials.add(material)
      for (const value of Object.values(material)) {
        if (value instanceof Texture) textures.add(value)
      }
    }
  })

  for (const geometry of geometries) geometry.dispose()
  for (const texture of textures) texture.dispose()
  for (const material of materials) material.dispose()
}

function disposeStreetAssets(assets: StreetAssets): void {
  assets.pavement.dispose()
  assets.asphalt.dispose()
  assets.curb.dispose()
  assets.wall.dispose()
  disposeScene(assets.streetLamp.scene)
}

function getAssetFile(reason: unknown, fallback: string): string {
  if (!(reason instanceof Error)) return fallback
  const match = reason.message.match(/public\/env\/street\/[^\s]+/)
  return match?.[0] ?? fallback
}

function reportAssetFailure(
  reason: unknown,
  fallback = "a street-scene asset",
): string {
  const file = getAssetFile(reason, fallback)
  if (!REPORTED_ASSET_FAILURES.has(file)) {
    REPORTED_ASSET_FAILURES.add(file)
    console.error(`Street asset ${file} failed to load; using the plain city fallback.`, reason)
  }
  return file
}

function loadStreetAsset<T>(fileName: string, load: () => Promise<T>): Promise<T> {
  return load().catch((cause: unknown) => {
    throw new Error(`Unable to load public/env/street/${fileName}`, { cause })
  })
}

function createSignTexture(label: string): Texture {
  const canvas = document.createElement("canvas")
  canvas.width = 512
  canvas.height = 112
  const context = canvas.getContext("2d")
  if (!context) throw new Error("Unable to create the shop sign texture.")

  context.fillStyle = "#F2D8A7"
  context.fillRect(0, 0, canvas.width, canvas.height)
  context.fillStyle = "#5B4939"
  context.textAlign = "center"
  context.textBaseline = "middle"
  context.font = "600 48px sans-serif"
  context.fillText(label, canvas.width / 2, canvas.height / 2, 460)

  const texture = new CanvasTexture(canvas)
  texture.colorSpace = SRGBColorSpace
  texture.needsUpdate = true
  return texture
}

function ShopHouse({
  side,
  variant,
  wallTexture,
}: ShopHouseProps): JSX.Element {
  const signTexture = useMemo(
    () => createSignTexture(SHOP_NAMES[variant % SHOP_NAMES.length]),
    [variant],
  )
  const floors = 3 + (variant % 3)
  const buildingHeight = floors * 3.05
  const centerX = side === 1 ? 9.35 : -15.2
  const facadeX = centerX - side * 2.85
  const facadeRotation = -side * Math.PI / 2
  const frontOffset = -side * 0.06
  const awningColor = AWNING_COLORS[variant % AWNING_COLORS.length]
  const wallColor = FACADE_COLORS[variant % FACADE_COLORS.length]

  useEffect(() => () => signTexture.dispose(), [signTexture])

  return (
    <group>
      <mesh
        castShadow
        receiveShadow
        position={[centerX, buildingHeight / 2, 0]}
      >
        <boxGeometry args={[5.7, buildingHeight, STREET_SEGMENT_LENGTH]} />
        <meshStandardMaterial
          color={wallColor}
          map={wallTexture}
          roughness={0.92}
        />
      </mesh>
      <mesh
        position={[facadeX, 1.25, 0]}
        rotation={[0, facadeRotation, 0]}
      >
        <boxGeometry args={[0.08, 2.5, STREET_SEGMENT_LENGTH - 1]} />
        <meshStandardMaterial color="#65584B" roughness={0.82} />
      </mesh>
      {Array.from({ length: floors - 1 }, (_, floorIndex) => {
        const windowHeight = 3.05 + floorIndex * 3.05
        return (
          <group key={`floor-${floorIndex}`}>
            {[-1, 1].map((windowSide) => (
              <mesh
                key={`window-${windowSide}`}
                castShadow
                position={[
                  facadeX + frontOffset,
                  windowHeight,
                  windowSide * 4.2,
                ]}
              >
                <boxGeometry args={[0.1, 1.2, 1.5]} />
                <meshStandardMaterial
                  color="#72979A"
                  metalness={0.1}
                  roughness={0.36}
                />
              </mesh>
            ))}
            {floorIndex > 0 && (
              <group position={[facadeX - side * 0.5, windowHeight - 0.75, 0]}>
                <mesh castShadow>
                  <boxGeometry args={[0.9, 0.12, 6.2]} />
                  <meshStandardMaterial color="#B5A58E" roughness={0.9} />
                </mesh>
                <mesh position={[-side * 0.42, 0.38, 0]} castShadow>
                  <boxGeometry args={[0.08, 0.72, 6.2]} />
                  <meshStandardMaterial color="#786B5D" roughness={0.88} />
                </mesh>
              </group>
            )}
          </group>
        )
      })}
      <mesh
        position={[facadeX + frontOffset, 2.85, 0]}
        rotation={[0, facadeRotation, 0]}
      >
        <boxGeometry args={[0.1, 1.75, 5.2]} />
        <meshStandardMaterial color="#4F5550" roughness={0.52} />
      </mesh>
      <mesh
        position={[facadeX - side * 0.52, 3.05, 0]}
        castShadow
      >
        <boxGeometry args={[1.05, 0.14, 6.4]} />
        <meshStandardMaterial color={awningColor} roughness={0.8} />
      </mesh>
      <mesh
        position={[facadeX - side * 1.04, 2.7, 0]}
        castShadow
      >
        <boxGeometry args={[0.12, 0.55, 6.4]} />
        <meshStandardMaterial color={awningColor} roughness={0.8} />
      </mesh>
      <mesh
        position={[facadeX - side * 0.13, 3.75, 0]}
        rotation={[0, facadeRotation, 0]}
      >
        <planeGeometry args={[4.2, 0.8]} />
        <meshBasicMaterial map={signTexture} toneMapped={false} />
      </mesh>
      {[-1, 1].map((unitSide) => (
        <mesh
          key={`aircon-${unitSide}`}
          position={[facadeX - side * 0.2, 5.15, unitSide * 5]}
          castShadow
        >
          <boxGeometry args={[0.55, 0.48, 1.15]} />
          <meshStandardMaterial color="#DDD4C4" roughness={0.86} />
        </mesh>
      ))}
    </group>
  )
}

function StreetTree({ position }: TreeProps): JSX.Element {
  return (
    <group position={position}>
      <mesh position={[0, 0.08, 0]} receiveShadow>
        <boxGeometry args={[1.5, 0.16, 1.5]} />
        <meshStandardMaterial color="#867E6C" roughness={1} />
      </mesh>
      <mesh castShadow position={[0, 1.25, 0]}>
        <cylinderGeometry args={[0.12, 0.2, 2.45, 7]} />
        <meshStandardMaterial color="#80674F" roughness={1} />
      </mesh>
      <mesh castShadow position={[0, 3.05, 0]}>
        <icosahedronGeometry args={[1.15, 1]} />
        <meshStandardMaterial color="#66816B" roughness={1} />
      </mesh>
      <mesh castShadow position={[0.62, 2.7, 0.16]} scale={0.72}>
        <dodecahedronGeometry args={[1, 0]} />
        <meshStandardMaterial color="#789174" roughness={1} />
      </mesh>
    </group>
  )
}

function Bench(): JSX.Element {
  return (
    <group position={[1.6, 0, 0]} rotation={[0, Math.PI / 2, 0]}>
      <mesh position={[0, 0.5, 0]} castShadow>
        <boxGeometry args={[0.5, 0.12, 1.8]} />
        <meshStandardMaterial color="#87694D" roughness={0.8} />
      </mesh>
      <mesh position={[0, 0.95, -0.78]} castShadow>
        <boxGeometry args={[0.12, 0.9, 1.8]} />
        <meshStandardMaterial color="#87694D" roughness={0.8} />
      </mesh>
      {[-0.65, 0.65].map((support) => (
        <mesh key={support} position={[0, 0.25, support]} castShadow>
          <boxGeometry args={[0.42, 0.5, 0.12]} />
          <meshStandardMaterial color="#665B4D" roughness={0.9} />
        </mesh>
      ))}
    </group>
  )
}

function PottedPlant({
  position,
}: TreeProps): JSX.Element {
  return (
    <group position={position}>
      <mesh position={[0, 0.3, 0]} castShadow>
        <cylinderGeometry args={[0.26, 0.2, 0.56, 8]} />
        <meshStandardMaterial color="#A96E4F" roughness={0.9} />
      </mesh>
      <mesh position={[0, 0.95, 0]} castShadow>
        <icosahedronGeometry args={[0.62, 0]} />
        <meshStandardMaterial color="#71866A" roughness={1} />
      </mesh>
      <mesh position={[0.22, 1.05, 0.14]} scale={0.58} castShadow>
        <dodecahedronGeometry args={[0.5, 0]} />
        <meshStandardMaterial color="#849375" roughness={1} />
      </mesh>
    </group>
  )
}

function FoodCart(): JSX.Element {
  return (
    <group position={[-1.2, 0, 0]} rotation={[0, -Math.PI / 2, 0]}>
      <mesh position={[0, 0.75, 0]} castShadow>
        <boxGeometry args={[1.5, 1.2, 2.1]} />
        <meshStandardMaterial color="#C28C57" roughness={0.8} />
      </mesh>
      <mesh position={[0, 1.5, 0]} castShadow>
        <boxGeometry args={[1.8, 0.12, 2.35]} />
        <meshStandardMaterial color="#9C6047" roughness={0.8} />
      </mesh>
      <mesh position={[0, 1.92, 0]} castShadow>
        <boxGeometry args={[0.12, 0.78, 0.12]} />
        <meshStandardMaterial color="#705944" roughness={0.9} />
      </mesh>
      {[-0.65, 0.65].map((wheel) => (
        <mesh
          key={wheel}
          position={[0.82, 0.28, wheel]}
          rotation={[0, 0, Math.PI / 2]}
          castShadow
        >
          <cylinderGeometry args={[0.24, 0.24, 0.12, 10]} />
          <meshStandardMaterial color="#746D61" roughness={0.9} />
        </mesh>
      ))}
    </group>
  )
}

function Scooter(): JSX.Element {
  return (
    <group position={[-2.8, 0, 0]} rotation={[0, Math.PI / 2, 0]}>
      <mesh position={[0, 0.72, 0]} castShadow>
        <boxGeometry args={[0.46, 0.6, 1.35]} />
        <meshStandardMaterial color="#65827C" roughness={0.58} />
      </mesh>
      <mesh position={[0, 1.14, -0.18]} castShadow>
        <boxGeometry args={[0.5, 0.17, 0.75]} />
        <meshStandardMaterial color="#4B4F4B" roughness={0.6} />
      </mesh>
      {[-0.55, 0.55].map((wheel) => (
        <mesh
          key={wheel}
          position={[0, 0.34, wheel]}
          rotation={[0, 0, Math.PI / 2]}
          castShadow
        >
          <cylinderGeometry args={[0.34, 0.34, 0.13, 12]} />
          <meshStandardMaterial color="#5F5E58" roughness={0.9} />
        </mesh>
      ))}
      <mesh position={[0, 1.12, 0.52]} castShadow>
        <cylinderGeometry args={[0.05, 0.05, 0.62, 8]} />
        <meshStandardMaterial color="#827660" roughness={0.7} />
      </mesh>
      <mesh position={[0, 1.42, 0.52]} castShadow>
        <boxGeometry args={[0.72, 0.08, 0.1]} />
        <meshStandardMaterial color="#746B5C" roughness={0.75} />
      </mesh>
    </group>
  )
}

function TukTuk(): JSX.Element {
  return (
    <group position={[-3.05, 0, 0]} rotation={[0, Math.PI / 2, 0]}>
      <mesh position={[0, 0.8, 0]} castShadow>
        <boxGeometry args={[1.55, 1.15, 2.5]} />
        <meshStandardMaterial color="#B87547" roughness={0.7} />
      </mesh>
      <mesh position={[0, 1.75, -0.1]} castShadow>
        <boxGeometry args={[1.72, 0.16, 2.25]} />
        <meshStandardMaterial color="#D3AD72" roughness={0.75} />
      </mesh>
      <mesh position={[0, 1.35, 0.95]} castShadow>
        <boxGeometry args={[1.15, 0.62, 0.08]} />
        <meshStandardMaterial color="#759196" metalness={0.08} roughness={0.35} />
      </mesh>
      {[-0.95, 0.95].map((wheel) => (
        <mesh
          key={wheel}
          position={[0.7, 0.35, wheel]}
          rotation={[0, 0, Math.PI / 2]}
          castShadow
        >
          <cylinderGeometry args={[0.38, 0.38, 0.17, 12]} />
          <meshStandardMaterial color="#5D5C56" roughness={0.9} />
        </mesh>
      ))}
    </group>
  )
}

function StreetSegment({ index, assets }: StreetSegmentProps): JSX.Element {
  const lampInstance = useMemo(
    () => assets.streetLamp.scene.clone(true),
    [assets.streetLamp.scene],
  )

  return (
    <group>
      <ShopHouse
        side={1}
        variant={index}
        wallTexture={assets.wall}
      />
      <ShopHouse
        side={-1}
        variant={index + 2}
        wallTexture={assets.wall}
      />
      {index % 2 === 0 ? (
        <>
          <primitive
            object={lampInstance}
            position={[4.4, 0, -6]}
            scale={6.8}
            dispose={null}
          />
          <StreetTree position={[5.05, 0, -18]} />
          <PottedPlant position={[5.35, 0, -2]} />
        </>
      ) : (
        <>
          <StreetTree position={[5.05, 0, -6]} />
          <primitive
            object={lampInstance}
            position={[4.4, 0, -18]}
            scale={6.8}
            dispose={null}
          />
          <PottedPlant position={[5.35, 0, -14]} />
        </>
      )}
      {index % 2 === 1 && <Bench />}
      {index % 3 === 0 ? <FoodCart /> : <Scooter />}
      {index % 3 === 2 && <TukTuk />}
      <mesh position={[ROAD_CENTER_X - 1.9, -0.02, 0]}>
        <boxGeometry args={[0.12, 0.018, 5.8]} />
        <meshStandardMaterial color="#C7B99A" roughness={1} transparent opacity={0.58} />
      </mesh>
      <mesh position={[ROAD_CENTER_X + 1.8, -0.02, -9]}>
        <boxGeometry args={[0.1, 0.018, 4.8]} />
        <meshStandardMaterial color="#BFB39A" roughness={1} transparent opacity={0.48} />
      </mesh>
    </group>
  )
}

function DistantBuilding({ index }: { readonly index: number }): JSX.Element {
  const height = 11 + (index % 3) * 2.5
  const side = index % 2 === 0 ? 1 : -1
  const x = side * (19 + (index % 3) * 2)

  return (
    <group position={[x, 0, 0]}>
      <mesh position={[0, height / 2, 0]}>
        <boxGeometry args={[7, height, 30]} />
        <meshStandardMaterial
          color={index % 2 === 0 ? "#D5C5B1" : "#D0C5B4"}
          roughness={1}
        />
      </mesh>
      {Array.from({ length: 3 }, (_, windowIndex) => (
        <mesh
          key={windowIndex}
          position={[-side * 3.56, 3.2 + windowIndex * 2.6, 0]}
          rotation={[0, -side * Math.PI / 2, 0]}
        >
          <planeGeometry args={[4, 1.15]} />
          <meshStandardMaterial
            color="#8F9D98"
            roughness={0.65}
            transparent
            opacity={0.72}
          />
        </mesh>
      ))}
    </group>
  )
}

function FallbackStreet({
  segmentRefs,
  distantRefs,
}: {
  readonly segmentRefs: MutableRefObject<Array<Group | null>>
  readonly distantRefs: MutableRefObject<Array<Group | null>>
}): JSX.Element {
  return (
    <>
      <color attach="background" args={["#E9D7BF"]} />
      <fog attach="fog" args={["#E9D7BF", 55, 170]} />
      <mesh
        position={[SIDEWALK_CENTER_X, 0, WORLD_GROUND_CENTER_Z]}
        rotation={[-Math.PI / 2, 0, 0]}
        receiveShadow
      >
        <planeGeometry args={[SIDEWALK_WIDTH, WORLD_GROUND_LENGTH]} />
        <meshStandardMaterial color="#AAA79F" roughness={1} />
      </mesh>
      <mesh
        position={[ROAD_CENTER_X, -0.03, WORLD_GROUND_CENTER_Z]}
        rotation={[-Math.PI / 2, 0, 0]}
        receiveShadow
      >
        <planeGeometry args={[ROAD_WIDTH, WORLD_GROUND_LENGTH]} />
        <meshStandardMaterial color="#777772" roughness={1} />
      </mesh>
      {SEGMENT_INDICES.map((index) => (
        <group
          key={`fallback-street-${index}`}
          ref={(group) => {
            segmentRefs.current[index] = group
          }}
          position={[0, 0, -12 - index * STREET_SEGMENT_LENGTH]}
        >
          <mesh           position={[9.35, 6, 0]}>
            <boxGeometry args={[5.7, 12, STREET_SEGMENT_LENGTH]} />
            <meshStandardMaterial color="#D5C8B7" roughness={1} />
          </mesh>
          <mesh           position={[-15.2, 6, 0]}>
            <boxGeometry args={[5.7, 12, STREET_SEGMENT_LENGTH]} />
            <meshStandardMaterial color="#D0C6B8" roughness={1} />
          </mesh>
        </group>
      ))}
      {DISTANT_BUILDING_INDICES.map((index) => (
        <group
          key={`fallback-distant-${index}`}
          ref={(group) => {
            distantRefs.current[index] = group
          }}
          position={[0, 0, -30 - index * DISTANT_BUILDING_SPACING]}
        >
          <DistantBuilding index={index} />
        </group>
      ))}
    </>
  )
}

/** Replaces the park with a warm, moving city sidewalk and recycles its street scenery. */
export function World({ speed }: WorldProps): JSX.Element {
  const segmentRefs = useRef<Array<Group | null>>([])
  const distantRefs = useRef<Array<Group | null>>([])
  const loadedAssetsRef = useRef<StreetAssets | null>(null)
  const [assets, setAssets] = useState<StreetAssets | null>(null)
  const [assetFailure, setAssetFailure] = useState<string | null>(null)
  const { gl } = useThree()

  useEffect(() => {
    let active = true
    const loadAssets = async (): Promise<void> => {
      const results = await Promise.allSettled([
        loadStreetAsset("pavement_02_diff_1k.webp", () =>
          new TextureLoader().loadAsync(PAVEMENT_URL),
        ),
        loadStreetAsset("asphalt_06_diff_1k.webp", () =>
          new TextureLoader().loadAsync(ASPHALT_URL),
        ),
        loadStreetAsset("concrete_floor_01_diff_1k.webp", () =>
          new TextureLoader().loadAsync(CURB_URL),
        ),
        loadStreetAsset("kenney-light-curved.glb", () =>
          new GLTFLoader().loadAsync(STREET_LAMP_URL),
        ),
      ])
      const [
        pavementResult,
        asphaltResult,
        curbResult,
        lampResult,
      ] = results

      const releaseLoadedResults = (): void => {
        if (pavementResult.status === "fulfilled") pavementResult.value.dispose()
        if (asphaltResult.status === "fulfilled") asphaltResult.value.dispose()
        if (curbResult.status === "fulfilled") curbResult.value.dispose()
        if (lampResult.status === "fulfilled") disposeScene(lampResult.value.scene)
      }

      if (!active) {
        releaseLoadedResults()
        return
      }

      if (
        pavementResult.status !== "fulfilled" ||
        asphaltResult.status !== "fulfilled" ||
        curbResult.status !== "fulfilled" ||
        lampResult.status !== "fulfilled"
      ) {
        const failed = results.find((result) => result.status === "rejected")
        const reason =
          failed?.status === "rejected"
            ? failed.reason
            : new Error("A street-scene asset could not be loaded.")
        setAssetFailure(reportAssetFailure(reason))
        releaseLoadedResults()
        return
      }

      const pavement = configureTexture(pavementResult.value, 3, 110)
      const asphalt = configureTexture(asphaltResult.value, 4, 110)
      const curb = configureTexture(curbResult.value, 1, 110)
      const wall = configureTexture(curbResult.value.clone(), 1, 1)

      const loadedAssets: StreetAssets = {
        pavement,
        asphalt,
        curb,
        wall,
        streetLamp: lampResult.value,
      }
      loadedAssetsRef.current = loadedAssets
      setAssets(loadedAssets)
    }

    void loadAssets().catch((reason: unknown) => {
      if (!active) return
      setAssetFailure(reportAssetFailure(reason, HDRI_URL))
    })

    return () => {
      active = false
      const loadedAssets = loadedAssetsRef.current
      if (loadedAssets) {
        disposeStreetAssets(loadedAssets)
        loadedAssetsRef.current = null
      }
    }
  }, [gl])

  useEffect(() => {
    if (!assetFailure) return
    const loadedAssets = loadedAssetsRef.current
    if (!loadedAssets) return
    disposeStreetAssets(loadedAssets)
    loadedAssetsRef.current = null
    setAssets(null)
  }, [assetFailure])

  useFrame((_, rawDelta) => {
    const movementSpeed = speed.current
    if (movementSpeed <= 0 || assetFailure) return
    const delta = Math.min(rawDelta, MAX_FRAME_DELTA_SECONDS)

    if (assets) {
      assets.pavement.offset.y =
        (assets.pavement.offset.y + movementSpeed * delta * PAVEMENT_SCROLL_SCALE) % 1
      assets.asphalt.offset.y =
        (assets.asphalt.offset.y + movementSpeed * delta * ROAD_SCROLL_SCALE) % 1
      assets.curb.offset.y =
        (assets.curb.offset.y + movementSpeed * delta * GROUND_SCROLL_SCALE) % 1
    }

    for (const group of segmentRefs.current) {
      if (!group) continue
      group.position.z += movementSpeed * delta
      if (group.position.z > STREET_RECYCLE_Z) {
        group.position.z -= STREET_RECYCLE_DISTANCE
      }
    }
    for (const group of distantRefs.current) {
      if (!group) continue
      group.position.z += movementSpeed * delta * DISTANT_BUILDING_PARALLAX
      if (group.position.z > STREET_RECYCLE_Z) {
        group.position.z -= DISTANT_BUILDING_RECYCLE_DISTANCE
      }
    }
  })

  if (!assets || assetFailure) {
    return (
      <>
        <hemisphereLight args={["#FFF0D7", "#857968", 1.8]} />
        <directionalLight
          castShadow
          position={[4, 22, 3]}
          intensity={2.2}
          color="#FFE0AE"
          shadow-mapSize={[1024, 1024]}
          shadow-camera-far={75}
          shadow-camera-left={-24}
          shadow-camera-right={24}
          shadow-camera-top={22}
          shadow-camera-bottom={-22}
          shadow-radius={4}
        />
        <mesh
          position={[0, -0.12, WORLD_GROUND_CENTER_Z]}
          rotation={[-Math.PI / 2, 0, 0]}
          receiveShadow
        >
          <planeGeometry args={[80, WORLD_GROUND_LENGTH]} />
          <meshStandardMaterial color="#A99C87" roughness={1} />
        </mesh>
        <FallbackStreet
          segmentRefs={segmentRefs}
          distantRefs={distantRefs}
        />
      </>
    )
  }

  return (
    <>
      <color attach="background" args={["#E7D7C2"]} />
      <fog attach="fog" args={[new Color("#E7D7C2"), 52, 185]} />
      <hemisphereLight args={["#FFF0D7", "#82745E", 1.55]} />
      <directionalLight
        castShadow
        position={[4, 22, 3]}
        intensity={2.2}
        color="#FFE0AE"
        shadow-mapSize={[1024, 1024]}
        shadow-camera-far={75}
        shadow-camera-left={-24}
        shadow-camera-right={24}
        shadow-camera-top={22}
        shadow-camera-bottom={-22}
        shadow-radius={4}
      />
      <mesh
        position={[0, -0.12, WORLD_GROUND_CENTER_Z]}
        rotation={[-Math.PI / 2, 0, 0]}
        receiveShadow
      >
        <planeGeometry args={[80, WORLD_GROUND_LENGTH]} />
        <meshStandardMaterial color="#A99C87" roughness={1} />
      </mesh>
      <mesh
        position={[SIDEWALK_CENTER_X, 0, WORLD_GROUND_CENTER_Z]}
        rotation={[-Math.PI / 2, 0, 0]}
        receiveShadow
      >
        <planeGeometry args={[SIDEWALK_WIDTH, WORLD_GROUND_LENGTH]} />
        <meshStandardMaterial map={assets.pavement} roughness={0.94} />
      </mesh>
      <mesh
        position={[ROAD_CENTER_X, -0.03, WORLD_GROUND_CENTER_Z]}
        rotation={[-Math.PI / 2, 0, 0]}
        receiveShadow
      >
        <planeGeometry args={[ROAD_WIDTH, WORLD_GROUND_LENGTH]} />
        <meshStandardMaterial map={assets.asphalt} roughness={0.98} />
      </mesh>
      <mesh
        position={[CURB_CENTER_X, 0.04, WORLD_GROUND_CENTER_Z]}
        receiveShadow
      >
        <boxGeometry args={[0.32, 0.14, WORLD_GROUND_LENGTH]} />
        <meshStandardMaterial map={assets.curb} roughness={0.95} />
      </mesh>
      <mesh
        position={[SIDEWALK_CENTER_X, 0.012, WORLD_GROUND_CENTER_Z]}
        rotation={[-Math.PI / 2, 0, 0]}
      >
        <planeGeometry args={[SIDEWALK_WIDTH, WORLD_GROUND_LENGTH]} />
        <meshStandardMaterial color="#E4D4BA" roughness={1} transparent opacity={0.16} />
      </mesh>
      {SEGMENT_INDICES.map((index) => (
        <group
          key={`street-segment-${index}`}
          ref={(group) => {
            segmentRefs.current[index] = group
          }}
          position={[0, 0, -12 - index * STREET_SEGMENT_LENGTH]}
        >
          <StreetSegment index={index} assets={assets} />
        </group>
      ))}
      {DISTANT_BUILDING_INDICES.map((index) => (
        <group
          key={`distant-building-${index}`}
          ref={(group) => {
            distantRefs.current[index] = group
          }}
          position={[0, 0, -30 - index * DISTANT_BUILDING_SPACING]}
        >
          <DistantBuilding index={index} />
        </group>
      ))}
      <StreetAssetBoundary
        onFailure={(error) => {
          setAssetFailure(reportAssetFailure(error, HDRI_URL))
        }}
      >
        <Suspense fallback={null}>
          <Environment files={HDRI_URL} background />
        </Suspense>
      </StreetAssetBoundary>
    </>
  )
}
