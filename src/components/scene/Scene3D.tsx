import {
  Component,
  Suspense,
  useCallback,
  useEffect,
  useRef,
  useState,
  type JSX,
  type ReactNode,
  type RefObject,
} from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { HeartPulse } from "lucide-react";
import { SceneCanvas } from "@/components/SceneCanvas";
import { useSimulatorStore } from "@/store/useSimulatorStore";
import type { Camera, Scenario } from "@/lib/types";
import { FAINT_COLLAPSE_AT } from "@/sim/bandSimulator";
import { CameraRig } from "@/components/scene/CameraRig";
import { Character } from "@/components/scene/Character";
import { World } from "@/components/scene/World";

type Scene3DProps = {
  readonly camera: Camera;
};

type SceneContentsProps = {
  readonly camera: Camera;
  readonly scenario: Scenario;
  readonly scenarioStartedAt: number;
  readonly onFailure: (error: Error) => void;
};

type CanvasFailureBoundaryProps = {
  readonly children: ReactNode;
  readonly onFailure: (error: Error) => void;
};

type CanvasFailureBoundaryState = {
  readonly failed: boolean;
};

type FaintOverlayProps = {
  readonly scenario: Scenario;
  readonly scenarioStartedAt: number;
  readonly overlayRef: RefObject<HTMLDivElement | null>;
};

const SCENARIO_SPEEDS = {
  stand: 0,
  walk: 1.4,
  run: 3.5,
  faint: 0,
} as const satisfies Record<Scenario, number>;
const SPEED_EASE_SECONDS = 0.45;
const MAX_FRAME_DELTA_SECONDS = 0.05;
const COLLAPSE_DURATION_SECONDS = 0.9;
const PRE_FAINT_VIGNETTE_STRENGTH = 0.42;
const COLLAPSE_VIGNETTE_STRENGTH = 0.8;
const COLLAPSE_DIM_DURATION_SECONDS = 2.4;
const COLLAPSE_DIM_STRENGTH = 0.56;
const PRE_FAINT_MAX_BLUR_PX = 1.5;
const REPORTED_SCENE_FAILURES = new Set<string>();

/** True when the browser can create a WebGL context; checked once before mounting the 3D canvas. */
function hasWebGL(): boolean {
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas.getContext("webgl2") ?? canvas.getContext("webgl"));
  } catch {
    return false;
  }
}

/** Catches errors inside the 3D scene (e.g. the character model failing to load) and reports them. */
class CanvasFailureBoundary extends Component<
  CanvasFailureBoundaryProps,
  CanvasFailureBoundaryState
> {
  state: CanvasFailureBoundaryState = { failed: false };

  static getDerivedStateFromError(): CanvasFailureBoundaryState {
    return { failed: true };
  }

  componentDidCatch(error: Error): void {
    this.props.onFailure(error);
  }

  render(): ReactNode {
    return this.state.failed ? null : this.props.children;
  }
}

/** Stops rendering frames while the browser tab is hidden. */
function VisibilityPause(): null {
  const setFrameloop = useThree((state) => state.setFrameloop);

  useEffect(() => {
    const updateFrameloop = (): void => {
      setFrameloop(document.visibilityState === "hidden" ? "never" : "always");
    };
    updateFrameloop();
    document.addEventListener("visibilitychange", updateFrameloop);
    return () =>
      document.removeEventListener("visibilitychange", updateFrameloop);
  }, [setFrameloop]);

  return null;
}

/** Camera, world and character; eases the world speed toward the current scenario's speed. */
function SceneContents({
  camera,
  scenario,
  scenarioStartedAt,
  onFailure,
}: SceneContentsProps): JSX.Element {
  const speed = useRef(0);

  useFrame((_, rawDelta) => {
    const delta = Math.min(rawDelta, MAX_FRAME_DELTA_SECONDS);
    const targetSpeed = SCENARIO_SPEEDS[scenario];
    const easing = 1 - Math.exp(-delta / SPEED_EASE_SECONDS);
    speed.current += (targetSpeed - speed.current) * easing;
  });

  return (
    <>
      <VisibilityPause />
      <CameraRig
        camera={camera}
        scenario={scenario}
        scenarioStartedAt={scenarioStartedAt}
      />
      <World speed={speed} />
      <CanvasFailureBoundary onFailure={onFailure}>
        <Suspense fallback={null}>
          <Character
            camera={camera}
            scenario={scenario}
            scenarioStartedAt={scenarioStartedAt}
          />
        </Suspense>
      </CanvasFailureBoundary>
    </>
  );
}

/** First-person faint effect: vignette and blur before collapse, then darkening after. */
function FaintOverlay({
  scenario,
  scenarioStartedAt,
  overlayRef,
}: FaintOverlayProps): null {
  useEffect(() => {
    let frameId = 0;

    const drawOverlay = (): void => {
      if (document.visibilityState === "hidden") return;
      const overlay = overlayRef.current;
      if (overlay) {
        const isFaint = scenario === "faint";
        const elapsedSeconds = Math.max(
          0,
          (Date.now() - scenarioStartedAt) / 1000,
        );
        const preFaintProgress = isFaint
          ? Math.min(1, elapsedSeconds / FAINT_COLLAPSE_AT)
          : 0;
        const collapseProgress = isFaint
          ? Math.min(
              1,
              Math.max(
                0,
                (elapsedSeconds - FAINT_COLLAPSE_AT) /
                  COLLAPSE_DURATION_SECONDS,
              ),
            )
          : 0;
        const dimProgress = isFaint
          ? Math.min(
              1,
              Math.max(
                0,
                (elapsedSeconds -
                  FAINT_COLLAPSE_AT -
                  COLLAPSE_DURATION_SECONDS) /
                  COLLAPSE_DIM_DURATION_SECONDS,
              ),
            )
          : 0;
        const vignetteStrength =
          collapseProgress > 0
            ? COLLAPSE_VIGNETTE_STRENGTH
            : preFaintProgress * PRE_FAINT_VIGNETTE_STRENGTH;
        const centerDim = dimProgress * COLLAPSE_DIM_STRENGTH;
        const edgeDim = Math.max(vignetteStrength, dimProgress * 0.8);
        const blur =
          collapseProgress > 0 ? 0 : preFaintProgress * PRE_FAINT_MAX_BLUR_PX;

        overlay.style.background = `radial-gradient(ellipse at center, rgba(28, 38, 42, ${centerDim}) 38%, rgba(28, 38, 42, ${edgeDim}) 100%)`;
        overlay.style.backdropFilter = `blur(${blur}px)`;
        overlay.style.opacity = isFaint ? "1" : "0";
      }
      frameId = requestAnimationFrame(drawOverlay);
    };

    const updateVisibility = (): void => {
      if (document.visibilityState === "hidden") {
        if (frameId !== 0) cancelAnimationFrame(frameId);
        frameId = 0;
      } else if (frameId === 0) {
        frameId = requestAnimationFrame(drawOverlay);
      }
    };

    document.addEventListener("visibilitychange", updateVisibility);
    if (document.visibilityState !== "hidden") {
      frameId = requestAnimationFrame(drawOverlay);
    }
    return () => {
      document.removeEventListener("visibilitychange", updateVisibility);
      if (frameId !== 0) cancelAnimationFrame(frameId);
    };
  }, [overlayRef, scenario, scenarioStartedAt]);

  return null;
}

/** Mounts one camera view, its first-person watch overlay, and its 2D safety fallback. */
export function Scene3D({ camera }: Scene3DProps): JSX.Element {
  const scenario = useSimulatorStore((state) => state.scenario);
  const scenarioStartedAt = useSimulatorStore(
    (state) => state.scenarioStartedAt,
  );
  const heartRate = useSimulatorStore((state) => state.readings.at(-1)?.hr);
  const [sceneFailed, setSceneFailed] = useState(false);
  const [webglUnavailable] = useState(() => !hasWebGL());
  const overlayRef = useRef<HTMLDivElement>(null);

  const handleSceneFailure = useCallback((error: Error): void => {
    if (!REPORTED_SCENE_FAILURES.has(error.message)) {
      REPORTED_SCENE_FAILURES.add(error.message);
      console.error("The 3D scene failed; using the 2D camera view.", error);
    }
    setSceneFailed(true);
  }, []);

  useEffect(() => {
    if (webglUnavailable)
      console.warn("WebGL is not available; using the 2D camera view.");
  }, [webglUnavailable]);

  const use2DFallback = sceneFailed || webglUnavailable;
  return (
    <div className="absolute inset-0 overflow-hidden bg-[#C9DDE2]">
      {use2DFallback ? (
        <SceneCanvas
          camera={camera}
          scenario={scenario}
          scenarioStartedAt={scenarioStartedAt}
        />
      ) : (
        <Canvas
          aria-label={`3D ${camera}-person camera view`}
          className="!absolute inset-0 block h-full w-full"
          camera={{ position: [0, 1.8, 3], fov: 48, near: 0.1, far: 150 }}
          dpr={[1, 1.5]}
          shadows="percentage"
          frameloop="always"
          gl={{ antialias: true, alpha: false }}
        >
          <SceneContents
            camera={camera}
            scenario={scenario}
            scenarioStartedAt={scenarioStartedAt}
            onFailure={handleSceneFailure}
          />
        </Canvas>
      )}
      {!use2DFallback && camera === "first" && (
        <>
          <div
            ref={overlayRef}
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 z-[1]"
          />
          <FaintOverlay
            scenario={scenario}
            scenarioStartedAt={scenarioStartedAt}
            overlayRef={overlayRef}
          />
          <div
            className="absolute bottom-3 right-3 z-10 flex size-16 flex-col items-center justify-center rounded-full border border-watch-edge bg-watch-case text-watch-success shadow-lg"
            role="img"
            aria-label={`Live watch display, ${heartRate ?? "--"} beats per minute`}
          >
            <HeartPulse className="size-3.5 text-danger" aria-hidden="true" />
            <span className="text-sm font-semibold tabular-nums">
              {heartRate ?? "--"}
            </span>
            <span className="text-[8px] font-medium tracking-wide">BPM</span>
          </div>
        </>
      )}
    </div>
  );
}
