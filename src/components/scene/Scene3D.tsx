import {
  Component, useEffect, useState, type JSX, type ReactNode,
} from "react"
import { Canvas, useThree } from "@react-three/fiber"
import { SceneCanvas } from "@/components/SceneCanvas"
import { useSimulatorStore } from "@/store/useSimulatorStore"
import type { Camera } from "@/lib/types"
import { CameraRig } from "./CameraRig"
import { Character } from "./Character"
import { World } from "./World"

class CanvasBoundary extends Component<
  { readonly children: ReactNode; readonly camera: Camera },
  { readonly failed: boolean }
> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch(error: Error) {
    console.error("The 3D scene failed; using the 2D camera view.", error)
  }

  render(): ReactNode {
    return this.state.failed ? <SceneCanvas camera={this.props.camera} /> : this.props.children
  }
}

function VisibilityPause(): null {
  const setFrameloop = useThree((state) => state.setFrameloop)
  useEffect(() => {
    function update() {
      setFrameloop(document.visibilityState === "hidden" ? "never" : "always")
    }
    update()
    document.addEventListener("visibilitychange", update)
    return () => document.removeEventListener("visibilitychange", update)
  }, [setFrameloop])
  return null
}

function webGLAvailable(): boolean {
  try {
    const context = document.createElement("canvas").getContext("webgl2")
    if (!context) return false
    context.getExtension("WEBGL_lose_context")?.loseContext()
    return true
  } catch {
    return false
  }
}

export function Scene3D({ camera }: { readonly camera: Camera }): JSX.Element {
  const setting = useSimulatorStore((state) => state.frame.motion.setting)
  const [available] = useState(webGLAvailable)
  if (!available) return <SceneCanvas camera={camera} />

  return (
    <CanvasBoundary camera={camera}>
      <Canvas
        aria-label={`3D ${camera}-person camera view`}
        className="!absolute inset-0 block h-full w-full"
        camera={{ position: [1.8, 1.8, 3.2], fov: 53, near: 0.05, far: 260 }}
        dpr={[1, 1.5]}
        gl={{ antialias: true, alpha: false }}
      >
        <VisibilityPause />
        <World setting={setting} />
        <CameraRig camera={camera} />
        {camera === "third" && <Character setting={setting} />}
      </Canvas>
    </CanvasBoundary>
  )
}
