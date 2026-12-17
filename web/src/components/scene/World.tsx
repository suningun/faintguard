import { useMemo, useRef, type JSX } from "react"
import { useFrame } from "@react-three/fiber"
import { BackSide, Color, Group, Quaternion, Vector3, type ShaderMaterial } from "three"
import {
  STAIR_COUNT, STAIR_DEPTH, STAIR_RISE, STAIR_START, type SceneSetting,
} from "@/sim/sceneMotion"
import { readReplay } from "@/store/useSimulatorStore"

type Vec3 = [number, number, number]

const LIGHTING = {
  beach: { sky: "#deb29d", horizon: "#ffb274", zenith: "#6e8dac", sun: "#ffe3ad", key: "#ffd19a", fog: 0.008 },
  park: { sky: "#cadfd4", horizon: "#edf5d6", zenith: "#8bbbd2", sun: "#fff4c4", key: "#fff1c5", fog: 0.022 },
  track: { sky: "#c7dbe9", horizon: "#fee5cd", zenith: "#90b8de", sun: "#fff8df", key: "#ffefd8", fog: 0.015 },
  "stand-up": { sky: "#e0e7e0", horizon: "#faf0dc", zenith: "#aec9ce", sun: "#fff5d8", key: "#ffe3bd", fog: 0 },
  stairs: { sky: "#b8ced9", horizon: "#f3f2e6", zenith: "#8caec6", sun: "#fff8e6", key: "#fbf4dc", fog: 0.005 },
} as const

const SKY_VERTEX = `
  varying vec3 direction;
  void main() {
    direction = normalize(position);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`
const SKY_FRAGMENT = `
  varying vec3 direction;
  uniform vec3 horizon;
  uniform vec3 zenith;
  uniform vec3 sunColor;
  uniform vec3 sunDirection;
  void main() {
    vec3 ray = normalize(direction);
    float height = clamp(ray.y, 0.0, 1.0);
    vec3 sky = mix(horizon, zenith, pow(smoothstep(0.0, 0.8, height), 0.55));
    float disk = length(ray - sunDirection);
    sky += sunColor * (0.32 * exp(-disk * 8.0) + 0.68 * exp(-disk * 28.0));
    sky = mix(sky, sunColor * 1.15, 1.0 - smoothstep(0.029, 0.034, disk));
    gl_FragColor = vec4(sky, 1.0);
    #include <colorspace_fragment>
  }
`

function Sky({ setting }: { readonly setting: SceneSetting }): JSX.Element {
  const uniforms = useMemo(() => {
    const lighting = LIGHTING[setting]
    return {
      horizon: { value: new Color(lighting.horizon) },
      zenith: { value: new Color(lighting.zenith) },
      sunColor: { value: new Color(lighting.sun) },
      sunDirection: { value: new Vector3(-0.18, setting === "beach" ? 0.052 : 0.46, -1).normalize() },
    }
  }, [setting])
  return (
    <mesh>
      <sphereGeometry args={[200, 28, 20]} />
      <shaderMaterial side={BackSide} depthWrite={false} uniforms={uniforms} vertexShader={SKY_VERTEX} fragmentShader={SKY_FRAGMENT} />
    </mesh>
  )
}

function Block({ at, size, color, metal = 0 }: {
  readonly at: Vec3
  readonly size: Vec3
  readonly color: string
  readonly metal?: number
}): JSX.Element {
  return (
    <mesh position={at} receiveShadow>
      <boxGeometry args={size} />
      <meshStandardMaterial color={color} metalness={metal} roughness={0.83} />
    </mesh>
  )
}

function Rail({ from, to, radius = 0.027, color = "#47616a" }: {
  readonly from: Vec3
  readonly to: Vec3
  readonly radius?: number
  readonly color?: string
}): JSX.Element {
  const start = new Vector3(...from)
  const direction = new Vector3(...to).sub(start)
  const length = direction.length()
  const center = start.addScaledVector(direction, 0.5)
  const rotation = new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), direction.normalize())
  return (
    <mesh position={center} quaternion={rotation}>
      <cylinderGeometry args={[radius, radius, length, 8]} />
      <meshStandardMaterial color={color} roughness={0.55} />
    </mesh>
  )
}

const WATER_VERTEX = `
  varying vec3 world;
  void main() {
    vec4 p = modelMatrix * vec4(position, 1.0);
    world = p.xyz;
    gl_Position = projectionMatrix * viewMatrix * p;
  }
`
const WATER_FRAGMENT = `
  varying vec3 world;
  uniform float time;
  uniform vec3 nearWater;
  uniform vec3 farWater;
  uniform vec3 glint;
  uniform vec3 foam;
  void main() {
    float distanceToShore = -world.z - 5.3;
    float shore = 0.27 * sin(world.x * 0.7 + time * 0.9) + 0.25 * sin(time * 1.25);
    if (distanceToShore < shore) discard;
    float ripple = sin(world.z * 6.2 + world.x * 2.4 + time * 2.4) *
      sin(world.z * 3.7 - world.x * 2.1 - time * 1.6);
    float depth = smoothstep(0.0, 45.0, distanceToShore);
    vec3 color = mix(nearWater, farWater, depth);
    color += ripple * 0.022;
    float reflection = exp(-abs(world.x + 0.18 * distanceToShore) * (0.30 / (1.0 + depth * 2.0)));
    color = mix(color, glint, reflection * (0.15 + 0.48 * smoothstep(0.17, 0.9, ripple)) * (0.46 + 0.54 * depth));
    float wash = 1.0 - smoothstep(0.02, 0.24, distanceToShore - shore);
    color = mix(color, foam, wash * 0.82);
    gl_FragColor = vec4(color, 1.0);
    #include <colorspace_fragment>
  }
`

function SunsetSea(): JSX.Element {
  const ocean = useRef<ShaderMaterial>(null)
  const uniforms = useMemo(() => ({
    time: { value: 0 }, nearWater: { value: new Color("#648b91") },
    farWater: { value: new Color("#667c9a") }, foam: { value: new Color("#f5dec1") },
    glint: { value: new Color("#ffcd93") },
  }), [])
  useFrame(({ clock }) => {
    if (ocean.current) ocean.current.uniforms.time.value = clock.elapsedTime
  })
  return (
    <>
      <Block at={[0, -0.16, 14]} size={[115, 0.28, 42]} color="#e7bf8d" />
      <Block at={[0, -0.12, -5.3]} size={[115, 0.24, 4.2]} color="#ba9681" />
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.018, -82]}>
        <planeGeometry args={[240, 164]} />
        <shaderMaterial ref={ocean} uniforms={uniforms} vertexShader={WATER_VERTEX} fragmentShader={WATER_FRAGMENT} />
      </mesh>
      {[[-5.3, 0.22, -1], [-6.7, 0.21, -2.4], [6.2, 0.16, -3.1]].map(([x, y, z], i) => (
        <mesh key={x} position={[x, y, z]} scale={[1.3, 0.42, 0.82]} rotation={[0, i * 0.8, 0]}>
          <icosahedronGeometry args={[0.61 + i * 0.14, 1]} />
          <meshStandardMaterial color={i === 2 ? "#967b78" : "#a28a81"} roughness={1} />
        </mesh>
      ))}
      {[[-4.5, -2.7], [3.6, -1.8], [-3.6, 0.9], [7.1, 0.8]].map(([x, z]) => (
        <group key={x} position={[x, 0, z]}>
          {[-0.2, -0.08, 0.06, 0.18].map((tip, i) => (
            <Rail key={tip} from={[0, 0, 0]} to={[tip, 0.31 + (i % 3) * 0.13, -0.1 + tip]} radius={0.013} color="#8d8953" />
          ))}
        </group>
      ))}
    </>
  )
}

function Tree({ x, z, variant }: { readonly x: number; readonly z: number; readonly variant: number }): JSX.Element {
  const height = 2.8 + (variant % 3) * 0.62
  const colors = ["#437d56", "#648b51", "#6b9b67", "#376c53"]
  return (
    <group position={[x, 0, z]}>
      <mesh position={[0, height * 0.39, 0]}>
        <cylinderGeometry args={[0.085, 0.18, height * 0.78, 8]} />
        <meshStandardMaterial color="#755d4b" />
      </mesh>
      {[-0.65, 0.05, 0.77].map((branch, i) => (
        <mesh key={branch} position={[branch, height + (i === 1 ? 0.43 : 0), (i - 1) * 0.36]} scale={[1.12, 0.93 + i * 0.13, 1.0]}>
          <icosahedronGeometry args={[1.13, 2]} />
          <meshStandardMaterial color={colors[(i + variant) % colors.length]} roughness={0.93} flatShading />
        </mesh>
      ))}
    </group>
  )
}

function Bench({ x, z }: { readonly x: number; readonly z: number }): JSX.Element {
  return (
    <group position={[x, 0, z]}>
      <Block at={[0, 0.42, 0]} size={[1.25, 0.1, 0.4]} color="#a87851" />
      <Block at={[0, 0.72, -0.17]} size={[1.23, 0.26, 0.08]} color="#bc8d60" />
      {[-0.46, 0.46].map((side) => <Block key={side} at={[side, 0.21, 0]} size={[0.09, 0.42, 0.33]} color="#41504a" />)}
    </group>
  )
}

const SEGMENT_LENGTH = 13
const TRAIL_SEGMENTS = 7

function ParkSegment({ variant }: { readonly variant: number }): JSX.Element {
  return (
    <>
      <Block at={[0, -0.043, -SEGMENT_LENGTH / 2]} size={[2.75, 0.08, SEGMENT_LENGTH]} color="#dac7a4" />
      {[-1.45, 1.45].map((x) => <Block key={x} at={[x, -0.06, -SEGMENT_LENGTH / 2]} size={[0.15, 0.1, SEGMENT_LENGTH]} color="#adab78" />)}
      <Tree x={-3.1 - (variant % 3) * 0.45} z={-2.2} variant={variant} />
      <Tree x={4.0} z={-7.2 - (variant % 2) * 2} variant={variant + 2} />
      <Tree x={-6.6} z={-9.1} variant={variant + 1} />
      {variant % 2 === 0 && <Bench x={2.45} z={-3.75} />}
      {[0, 1, 2, 3, 4].map((i) => (
        <mesh key={i} position={[(i % 2 ? -1 : 1) * (1.9 + i * 0.16), 0.12, -2.2 * i - 0.8]} scale={[0.36, 0.19, 0.35]}>
          <icosahedronGeometry args={[1, 1]} />
          <meshStandardMaterial color={i % 3 === 0 ? "#e1b980" : "#83a360"} flatShading />
        </mesh>
      ))}
    </>
  )
}

function TrackSegment({ variant }: { readonly variant: number }): JSX.Element {
  return (
    <>
      <Block at={[1.55, -0.052, -SEGMENT_LENGTH / 2]} size={[7.3, 0.1, SEGMENT_LENGTH]} color="#ba5d4a" />
      {[-2.01, -0.82, 0.37, 1.56, 2.75, 3.94, 5.13].map((x) => (
        <Block key={x} at={[x, 0.004, -SEGMENT_LENGTH / 2]} size={[0.055, 0.009, SEGMENT_LENGTH]} color="#ffefe0" />
      ))}
      <Block at={[-2.85, -0.035, -SEGMENT_LENGTH / 2]} size={[1.15, 0.07, SEGMENT_LENGTH]} color="#6b8685" />
      {variant % 3 === 0 && <Block at={[1.55, 0.009, -10]} size={[7.17, 0.009, 0.16]} color="#fff0e2" />}
      {[0, 1, 2].map((i) => (
        <Block key={i} at={[7.15 + i * 0.54, 0.13 + i * 0.23, -6.5]} size={[0.63, 0.28 + i * 0.46, 11.5]} color={i % 2 ? "#60838f" : "#87a0a4"} />
      ))}
      {variant % 2 === 0 && (
        <>
          <Rail from={[-5.75, 0, -7]} to={[-5.75, 5.7, -7]} radius={0.075} color="#536676" />
          <Block at={[-5.75, 5.62, -7]} size={[0.9, 0.24, 0.2]} color="#dae5e6" metal={0.33} />
        </>
      )}
      {variant % 3 === 1 && <Tree x={10.3} z={-6.5} variant={variant} />}
    </>
  )
}

function MovingGround({ track }: { readonly track: boolean }): JSX.Element {
  const groups = useRef<Group[]>([])
  useFrame(() => {
    const { motion } = readReplay()
    const period = TRAIL_SEGMENTS * SEGMENT_LENGTH
    groups.current.forEach((segment, i) => {
      const z = (motion.stroll + (TRAIL_SEGMENTS - i) * SEGMENT_LENGTH - 4) % period
      segment.position.z = z > 13 ? z - period : z
    })
  })
  return (
    <>
      <Block at={[0, -0.24, -33]} size={[110, 0.43, 144]} color={track ? "#67895b" : "#92ad70"} />
      {Array.from({ length: TRAIL_SEGMENTS }, (_, i) => (
        <group key={i} position={[0, 0, -i * SEGMENT_LENGTH]} ref={(group) => { if (group) groups.current[i] = group }}>
          {track ? <TrackSegment variant={i} /> : <ParkSegment variant={i} />}
        </group>
      ))}
    </>
  )
}

function HousePlant({ x, z }: { readonly x: number; readonly z: number }): JSX.Element {
  return (
    <group position={[x, 0, z]}>
      <mesh position={[0, 0.16, 0]}>
        <cylinderGeometry args={[0.24, 0.18, 0.32, 14]} />
        <meshStandardMaterial color="#b97751" />
      </mesh>
      {[-0.38, -0.19, 0.03, 0.22, 0.38].map((offset, i) => (
        <mesh key={offset} position={[offset, 0.58 + (i % 3) * 0.15, 0.06 * i - 0.2]} rotation={[0.1, i * 0.5, -offset * 2]} scale={[0.15, 0.37, 0.06]}>
          <sphereGeometry args={[1, 10, 8]} />
          <meshStandardMaterial color={i % 2 ? "#648765" : "#386955"} />
        </mesh>
      ))}
    </group>
  )
}

function LivingRoom(): JSX.Element {
  return (
    <>
      <Block at={[0, -0.105, -0.65]} size={[10, 0.2, 10]} color="#c8a681" />
      {Array.from({ length: 15 }, (_, i) => (
        <Block key={i} at={[i * 0.54 - 4.05, -0.002, -0.65]} size={[0.013, 0.005, 10]} color="#ae8e72" />
      ))}
      <Block at={[0, 1.8, 2.22]} size={[9.3, 3.6, 0.17]} color="#e7d8c5" />
      <Block at={[-4.48, 1.8, -1.65]} size={[0.17, 3.6, 7.8]} color="#eadeca" />
      <Block at={[0, 1.8, -4.82]} size={[9.3, 3.6, 0.16]} color="#ddd2be" />
      <Block at={[0, 3.62, -1.29]} size={[9.3, 0.15, 7.2]} color="#f0e6d5" />
      <Block at={[0, 0.09, -4.72]} size={[9.1, 0.15, 0.045]} color="#eee3d0" />
      <Block at={[0.1, 0.007, -0.82]} size={[3.25, 0.025, 2.25]} color="#b39b8d" />
      {[-1.51, 1.51].map((x) => <Block key={x} at={[x, 0.022, -0.82]} size={[0.035, 0.005, 2.12]} color="#e2c8ad" />)}
      <Block at={[0, 0.24, 1.04]} size={[2.35, 0.39, 1.02]} color="#536f70" />
      <Block at={[0, 0.64, 1.54]} size={[2.33, 1.04, 0.32]} color="#5a797a" />
      {[-1.13, 1.13].map((x) => <Block key={x} at={[x, 0.52, 1.02]} size={[0.22, 0.42, 0.98]} color="#6e8a88" />)}
      {[-0.66, 0, 0.66].map((x) => (
        <Block key={x} at={[x, 0.447, 0.99]} size={[0.64, 0.11, 0.92]} color="#7b9691" />
      ))}
      <group position={[-0.75, 0.76, 1.28]} rotation={[-0.16, 0.12, 0.28]}>
        <Block at={[0, 0, 0]} size={[0.45, 0.46, 0.17]} color="#d7a96f" />
      </group>
      <group position={[-2.73, 1.99, 2.119]}>
        <Block at={[0, 0, 0]} size={[2.4, 1.65, 0.11]} color="#c3dce0" />
        {[-1.17, 0, 1.17].map((x) => <Block key={x} at={[x, 0, -0.071]} size={[0.045, 1.68, 0.045]} color="#fff4dd" />)}
        {[-0.83, 0, 0.83].map((y) => <Block key={y} at={[0, y, -0.072]} size={[2.42, 0.045, 0.045]} color="#fff4dd" />)}
      </group>
      <Block at={[1.99, 1.97, 2.11]} size={[1.03, 0.74, 0.09]} color="#b4886e" />
      <Block at={[1.99, 1.97, 2.06]} size={[0.92, 0.63, 0.029]} color="#e9c390" />
      <Block at={[2.19, 1.97, 2.036]} size={[0.32, 0.33, 0.03]} color="#8caca6" />
      <HousePlant x={1.96} z={1.37} />
      <HousePlant x={-3.55} z={0.83} />
      <Block at={[-2.94, 0.44, -1.74]} size={[1.69, 0.1, 0.72]} color="#8e6c58" />
      {[-3.62, -2.26].map((x) => <Block key={x} at={[x, 0.21, -1.74]} size={[0.09, 0.43, 0.63]} color="#725b4f" />)}
      <Block at={[0.35, 0.4, -4.33]} size={[2.17, 0.7, 0.65]} color="#9d765c" />
      <Block at={[0.35, 0.79, -4.32]} size={[2.22, 0.09, 0.68]} color="#bd9070" />
      {[-0.28, 0.98].map((x) => <Block key={x} at={[x, 0.45, -3.994]} size={[0.24, 0.032, 0.06]} color="#594a41" />)}
      <Block at={[0.35, 1.96, -4.72]} size={[1.85, 0.99, 0.09]} color="#a67a61" />
      <Block at={[0.35, 1.96, -4.66]} size={[1.72, 0.87, 0.04]} color="#ebcfaa" />
      <Block at={[0.72, 2.03, -4.633]} size={[0.85, 0.38, 0.024]} color="#90aca1" />
      <HousePlant x={-1.44} z={-4.13} />
      <group position={[1.65, 0, -4.23]}>
        <Rail from={[0, 0.05, 0]} to={[0, 1.46, 0]} radius={0.034} color="#675950" />
        <mesh position={[0, 1.49, 0]}>
          <cylinderGeometry args={[0.15, 0.25, 0.32, 18]} />
          <meshStandardMaterial color="#f3dfb7" emissive="#775737" emissiveIntensity={0.22} />
        </mesh>
      </group>
    </>
  )
}

function Stairwell(): JSX.Element {
  const railEnd = STAIR_START - (STAIR_COUNT + 1) * STAIR_DEPTH
  return (
    <>
      <Block at={[0, -0.12, 2.7]} size={[6.7, 0.2, 6.8]} color="#aaa49b" />
      <Block at={[0, STAIR_COUNT * STAIR_RISE - 0.28, railEnd - 2]} size={[3.36, 0.56, 4.1]} color="#c5c2b6" />
      {Array.from({ length: STAIR_COUNT }, (_, i) => {
        const tread = i + 1
        const height = tread * STAIR_RISE
        const z = STAIR_START - (tread + 0.5) * STAIR_DEPTH
        return (
          <group key={tread}>
            <Block at={[0, height / 2, z]} size={[2.55, height, STAIR_DEPTH + 0.006]} color={tread % 2 ? "#c8c4b7" : "#d2cdc1"} />
            <Block at={[0, height + 0.012, z + 0.154]} size={[2.56, 0.027, 0.067]} color="#807f78" />
          </group>
        )
      })}
      {[-1.26, 1.26].map((x) => (
        <group key={x}>
          <Rail from={[x, 0.93, 0.15]} to={[x, STAIR_COUNT * STAIR_RISE + 0.99, railEnd]} radius={0.047} color="#48666d" />
          {[0, 2, 4, 6, 8].map((step) => {
            const z = STAIR_START - (step + 0.45) * STAIR_DEPTH
            return <Rail key={step} from={[x, step * STAIR_RISE, z]} to={[x, step * STAIR_RISE + 0.99, z]} color="#657f82" />
          })}
        </group>
      ))}
      <Block at={[-2.63, 2.45, -1.5]} size={[0.2, 4.9, 11]} color="#d5ded8" />
      <Block at={[2.63, 0.39, -1.5]} size={[0.2, 0.76, 11]} color="#c0ccc6" />
      {[-5.4, -2.8, -0.2, 2.4].map((z) => (
        <Block key={z} at={[2.63, 2.2, z]} size={[0.19, 4.4, 0.15]} color="#d0dad5" />
      ))}
      <Block at={[2.62, 4.36, -1.5]} size={[0.22, 0.34, 11]} color="#d0dad5" />
      <Block at={[-1.71, 2.98, -6.5]} size={[1.81, 2.55, 0.18]} color="#ced7d0" />
      <Block at={[1.71, 2.98, -6.5]} size={[1.81, 2.55, 0.18]} color="#ced7d0" />
      <Block at={[0, 2.82, -6.53]} size={[1.43, 2.22, 0.13]} color="#749491" />
      <Block at={[0.18, 2.89, -6.437]} size={[0.18, 0.06, 0.04]} color="#e1e6dd" />
      <Block at={[0, 2.4, 3.76]} size={[5.4, 4.8, 0.15]} color="#c6d4d0" />
      <Block at={[-1.18, 1.43, 3.65]} size={[1.28, 2.71, 0.055]} color="#7a9696" />
      <Block at={[0.94, 1.91, 3.65]} size={[1.31, 1.3, 0.06]} color="#dbe6e4" />
      <Block at={[0.94, 1.91, 3.607]} size={[1.21, 1.20, 0.04]} color="#a3c4ce" />
      <Block at={[0.94, 1.91, 3.58]} size={[0.035, 1.26, 0.04]} color="#e2e8e2" />
      <HousePlant x={1.93} z={0.76} />
    </>
  )
}

export function World({ setting }: { readonly setting: SceneSetting }): JSX.Element {
  const lighting = LIGHTING[setting]
  return (
    <>
      <color attach="background" args={[lighting.sky]} />
      <fogExp2 attach="fog" args={[lighting.sky, lighting.fog]} />
      <hemisphereLight args={[lighting.horizon, "#706759", setting === "beach" ? 1.7 : 2.05]} />
      <directionalLight color={lighting.key} intensity={2.3} position={[-5, 7, -5]} />
      <directionalLight color="#dbe8f5" intensity={0.8} position={[4, 4, 5]} />
      <Sky setting={setting} />
      {setting === "beach" && <SunsetSea />}
      {(setting === "park" || setting === "track") && <MovingGround key={setting} track={setting === "track"} />}
      {setting === "stand-up" && <LivingRoom />}
      {setting === "stairs" && <Stairwell />}
    </>
  )
}
