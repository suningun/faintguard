import { AlertTriangle, Heart } from "lucide-react"
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type JSX,
  type PointerEvent as ReactPointerEvent,
} from "react"
import { useReplayHeartbeat } from "@/hooks/useReplayHeartbeat"
import { CollapseCountdown } from "./CollapseCountdown"
import { cn } from "../lib/utils"
import { useSimulatorStore } from "../store/useSimulatorStore"

const LONG_PRESS_DURATION_MS = 3_000
const LONG_PRESS_PROGRESS_INTERVAL_MS = 40
const WARNING_DISMISS_DURATION_MS = 30_000
const DISMISSED_MESSAGE_DURATION_MS = 1_500
const RESOLVED_MESSAGE_DURATION_MS = 3_000
const MILLISECONDS_PER_MINUTE = 60_000
const BUTTON_RING_RADIUS = 23
const BUTTON_RING_CIRCUMFERENCE = 2 * Math.PI * BUTTON_RING_RADIUS
const WATCH_BODY_WIDTH_PX = 280
const WATCH_BODY_HEIGHT_PX = 330
const WATCH_BODY_BORDER_WIDTH_PX = 6
const WATCH_BODY_BORDER_RADIUS = "2.5rem"
const WATCH_SCREEN_BORDER_RADIUS = "1.8rem"
const SIDE_BUTTON_WIDTH_PX = 10
const SMS_MESSAGE_MAX_WIDTH_PX = WATCH_BODY_WIDTH_PX
const WATCH_BODY_STYLE = {
  height: WATCH_BODY_HEIGHT_PX,
  width: WATCH_BODY_WIDTH_PX,
  borderWidth: WATCH_BODY_BORDER_WIDTH_PX,
  borderRadius: WATCH_BODY_BORDER_RADIUS,
} as const
const WATCH_SCREEN_STYLE = { borderRadius: WATCH_SCREEN_BORDER_RADIUS } as const
const SIDE_BUTTON_STYLE = { width: SIDE_BUTTON_WIDTH_PX } as const
const SMS_MESSAGE_STYLE = { maxWidth: SMS_MESSAGE_MAX_WIDTH_PX } as const

type WatchFaceProps = {
  readonly side?: "left" | "right"
}

type ScreenState =
  | "normal"
  | "warning"
  | "collapse"
  | "dismissed"
  | "alerted"
  | "sos"
  | "resolved"

type NormalView = "heart-rate" | "time"

/**
 * Renders the simulator's display-only smartwatch and accessible physical side button.
 */
export function WatchFace({ side = "right" }: WatchFaceProps): JSX.Element {
  const stage = useSimulatorStore((state) => state.frame.stage)
  const heartRate = useSimulatorStore((state) => Math.round(state.frame.hr))
  const activity = useSimulatorStore((state) => state.frame.motion.activity)
  const stairScene = useSimulatorStore((state) => state.frame.motion.setting === "stairs")
  const stairSeat = useSimulatorStore((state) => state.frame.motion.setting === "stairs" && state.frame.motion.sit > 0.9)
  const heartRef = useReplayHeartbeat<SVGSVGElement>()
  const alertState = useSimulatorStore((state) => state.alertState)
  const alertSource = useSimulatorStore((state) => state.alertSource)
  const alertStartedAt = useSimulatorStore((state) => state.alertStartedAt)
  const alertResolvedAt = useSimulatorStore((state) => state.alertResolvedAt)
  const alertSentAt = useSimulatorStore((state) => state.alertSentAt)
  const alertHeartRate = useSimulatorStore((state) => state.alertHeartRate)
  const markAlerted = useSimulatorStore((state) => state.markAlerted)
  const resolveAlert = useSimulatorStore((state) => state.resolveAlert)
  const sendManualSos = useSimulatorStore((state) => state.sendManualSos)
  const [now, setNow] = useState(() => Date.now())
  const [normalView, setNormalView] = useState<NormalView>("heart-rate")
  const [warningDismissedUntil, setWarningDismissedUntil] = useState<number | null>(null)
  const [showDismissedMessage, setShowDismissedMessage] = useState(false)
  const [longPressProgress, setLongPressProgress] = useState(0)
  const longPressTimerRef = useRef<number | null>(null)
  const longPressProgressTimerRef = useRef<number | null>(null)
  const warningDismissTimerRef = useRef<number | null>(null)
  const dismissedMessageTimerRef = useRef<number | null>(null)
  const resolvedMessageTimerRef = useRef<number | null>(null)
  const longPressTriggeredRef = useRef(false)
  const previousStageRef = useRef(stage)

  const clearLongPressTimers = useCallback((): void => {
    if (longPressTimerRef.current !== null) {
      window.clearTimeout(longPressTimerRef.current)
      longPressTimerRef.current = null
    }
    if (longPressProgressTimerRef.current !== null) {
      window.clearInterval(longPressProgressTimerRef.current)
      longPressProgressTimerRef.current = null
    }
  }, [])

  const clearWarningTimers = useCallback((): void => {
    if (warningDismissTimerRef.current !== null) {
      window.clearTimeout(warningDismissTimerRef.current)
      warningDismissTimerRef.current = null
    }
    if (dismissedMessageTimerRef.current !== null) {
      window.clearTimeout(dismissedMessageTimerRef.current)
      dismissedMessageTimerRef.current = null
    }
  }, [])

  const dismissWarning = useCallback((): void => {
    clearWarningTimers()
    setWarningDismissedUntil(Date.now() + WARNING_DISMISS_DURATION_MS)
    setShowDismissedMessage(true)
    dismissedMessageTimerRef.current = window.setTimeout(() => {
      setShowDismissedMessage(false)
      dismissedMessageTimerRef.current = null
    }, DISMISSED_MESSAGE_DURATION_MS)
    warningDismissTimerRef.current = window.setTimeout(() => {
      setWarningDismissedUntil(null)
      warningDismissTimerRef.current = null
    }, WARNING_DISMISS_DURATION_MS)
  }, [clearWarningTimers])

  const warningIsDismissed =
    stage === "warning" &&
    warningDismissedUntil !== null &&
    warningDismissedUntil > now
  const resolvedMessageIsVisible =
    alertState === "resolved" &&
    alertResolvedAt !== null &&
    now < alertResolvedAt + RESOLVED_MESSAGE_DURATION_MS

  let screenState: ScreenState
  if (alertState === "resolved") {
    screenState = resolvedMessageIsVisible ? "resolved" : "normal"
  } else if (alertState === "alerted") {
    screenState = alertSource === "manual-sos" ? "sos" : "alerted"
  } else if (stage === "collapse") {
    screenState = "collapse"
  } else if (stage === "warning" && warningIsDismissed) {
    screenState = showDismissedMessage ? "dismissed" : "normal"
  } else {
    screenState = stage
  }

  const handleShortPress = useCallback((): void => {
    if (alertState === "countdown") {
      resolveAlert()
      return
    }
    if (alertState === "alerted") {
      return
    }
    if (stage === "warning") {
      dismissWarning()
      return
    }
    if (screenState === "normal") {
      setNormalView((view) => (view === "heart-rate" ? "time" : "heart-rate"))
    }
  }, [alertState, dismissWarning, resolveAlert, screenState, stage])

  const handlePointerDown = useCallback(
    (event: ReactPointerEvent<HTMLButtonElement>): void => {
      if (event.button !== 0) {
        return
      }
      event.currentTarget.setPointerCapture(event.pointerId)
      clearLongPressTimers()
      longPressTriggeredRef.current = false
      const startedAt = Date.now()
      longPressProgressTimerRef.current = window.setInterval(() => {
        setLongPressProgress(
          Math.min(1, (Date.now() - startedAt) / LONG_PRESS_DURATION_MS),
        )
      }, LONG_PRESS_PROGRESS_INTERVAL_MS)
      longPressTimerRef.current = window.setTimeout(() => {
        longPressTriggeredRef.current = true
        clearLongPressTimers()
        setLongPressProgress(0)
        sendManualSos()
      }, LONG_PRESS_DURATION_MS)
    },
    [clearLongPressTimers, sendManualSos],
  )

  const handlePointerUp = useCallback((): void => {
    clearLongPressTimers()
    setLongPressProgress(0)
  }, [clearLongPressTimers])

  const handlePointerCancel = useCallback((): void => {
    clearLongPressTimers()
    longPressTriggeredRef.current = false
    setLongPressProgress(0)
  }, [clearLongPressTimers])

  const handleButtonClick = useCallback((): void => {
    if (longPressTriggeredRef.current) {
      longPressTriggeredRef.current = false
      return
    }
    handleShortPress()
  }, [handleShortPress])

  useEffect(() => {
    const intervalId = window.setInterval(() => setNow(Date.now()), MILLISECONDS_PER_MINUTE)
    return () => window.clearInterval(intervalId)
  }, [])

  useEffect(() => {
    if (alertState !== "resolved" || alertResolvedAt === null) {
      return
    }
    const remaining = Math.max(
      0,
      alertResolvedAt + RESOLVED_MESSAGE_DURATION_MS - Date.now(),
    )
    resolvedMessageTimerRef.current = window.setTimeout(() => {
      setNow(Date.now())
      resolvedMessageTimerRef.current = null
    }, remaining)
    return () => {
      if (resolvedMessageTimerRef.current !== null) {
        window.clearTimeout(resolvedMessageTimerRef.current)
        resolvedMessageTimerRef.current = null
      }
    }
  }, [alertResolvedAt, alertState, stage])

  useEffect(() => {
    if (previousStageRef.current !== stage) {
      previousStageRef.current = stage
      clearLongPressTimers()
      clearWarningTimers()
      longPressTriggeredRef.current = false
      setLongPressProgress(0)
      setWarningDismissedUntil(null)
      setShowDismissedMessage(false)
    }
    return () => {
      clearLongPressTimers()
      clearWarningTimers()
    }
  }, [clearLongPressTimers, clearWarningTimers, stage])

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent): void => {
      if (
        event.key.toLowerCase() !== "b" ||
        event.repeat ||
        event.altKey ||
        event.ctrlKey ||
        event.metaKey
      ) {
        return
      }
      const target = event.target
      if (
        target instanceof HTMLElement &&
        (target.isContentEditable || target.closest("input, textarea, select") !== null)
      ) {
        return
      }
      event.preventDefault()
      handleShortPress()
    }
    window.addEventListener("keydown", handleKeyDown)
    return () => window.removeEventListener("keydown", handleKeyDown)
  }, [handleShortPress])

  const time = new Intl.DateTimeFormat(undefined, {
    hour: "2-digit",
    minute: "2-digit",
  }).format(now)
  const buttonLabel =
    alertState === "countdown"
      ? "I'm OK"
      : stage === "warning"
        ? "Dismiss warning"
        : "Side button"
  const sentTime =
    alertSentAt === null
      ? ""
      : new Intl.DateTimeFormat(undefined, {
          hour: "2-digit",
          minute: "2-digit",
        }).format(alertSentAt)

  return (
    <div className="relative isolate mx-auto w-fit max-w-[80vw]">
      <div
        className="absolute left-1/2 -top-6 z-0 h-10 w-28 -translate-x-1/2 rounded-2xl border border-watch-edge bg-watch-case"
        aria-hidden="true"
      />
      <div
        className="absolute -bottom-6 left-1/2 z-0 h-10 w-28 -translate-x-1/2 rounded-2xl border border-watch-edge bg-watch-case"
        aria-hidden="true"
      />
      <div
        className="relative z-10 border-watch-edge bg-watch-case p-2 shadow-lg"
        style={WATCH_BODY_STYLE}
      >
        <div
          className={cn(
            "flex h-full flex-col items-center justify-center overflow-hidden px-4 py-4 text-center text-background transition-colors duration-150 motion-reduce:transition-none",
            screenState === "warning" && "animate-pulse bg-warning text-warning-foreground",
            (screenState === "collapse" || screenState === "alerted" || screenState === "sos") &&
              "bg-danger-surface text-danger-foreground",
            (screenState === "normal" ||
              screenState === "dismissed" ||
              screenState === "resolved") &&
              "bg-foreground",
            "motion-reduce:animate-none",
          )}
          style={WATCH_SCREEN_STYLE}
          aria-live={
            screenState === "warning" ||
            screenState === "collapse" ||
            screenState === "alerted" ||
            screenState === "sos"
              ? "assertive"
              : undefined
          }
        >
          <div
            key={screenState}
            className="flex animate-in flex-col items-center fade-in duration-150 motion-reduce:animate-none"
          >
            {screenState === "normal" &&
              (normalView === "time" ? (
                <>
                  <time className="text-5xl font-semibold tabular-nums">{time}</time>
                  <span className="mt-4 flex items-center gap-2 text-sm text-success-foreground">
                    <span className="size-2 rounded-full bg-watch-success" aria-hidden="true" />
                    Normal
                  </span>
                </>
              ) : (
                <>
                  <time className="text-base font-medium tabular-nums">{time}</time>
                  <div className="mt-3 flex items-center gap-2">
                    <Heart ref={heartRef} className="size-4 fill-current text-background" aria-hidden="true" />
                    <span className="text-5xl font-semibold tabular-nums">
                      {heartRate ?? "--"}
                    </span>
                  </div>
                  <span className="text-xs uppercase tracking-widest">BPM</span>
                  <span className="mt-3 text-xs capitalize">{activity}</span>
                  <span className="mt-2 flex items-center gap-2 text-xs text-success-foreground">
                    <span className="size-2 rounded-full bg-watch-success" aria-hidden="true" />
                    Normal
                  </span>
                </>
              ))}

            {screenState === "warning" && (
              <>
                <AlertTriangle className="size-9" aria-hidden="true" />
                <p className="mt-3 text-xl font-semibold">{stairSeat ? "Stay seated" : stairScene ? "Stop and sit down" : "Sit or lie down now"}</p>
                <p className="mt-2 text-3xl font-semibold tabular-nums">
                  {heartRate ?? "--"} <span className="text-sm">BPM</span>
                </p>
                <p className="mt-3 text-xs">{stairSeat ? "Low heart rate · rest on the step" : stairScene ? "Use the handrail" : "Lower yourself to the floor"}</p>
              </>
            )}

            {screenState === "dismissed" && (
              <p className="text-2xl font-semibold" aria-live="polite">
                Dismissed
              </p>
            )}

            {screenState === "collapse" && alertStartedAt !== null && (
              <>
                <p className="text-2xl font-semibold" aria-live="assertive">
                  Are you OK?
                </p>
                <p className="mt-2 text-2xl font-semibold tabular-nums">{heartRate} BPM</p>
                <CollapseCountdown startedAt={alertStartedAt} onComplete={markAlerted} />
                <p className="mt-2 text-xs">Press side button if OK</p>
              </>
            )}

            {screenState === "alerted" && (
              <>
                <AlertTriangle className="size-9" aria-hidden="true" />
                <p className="mt-3 text-lg font-semibold">
                  Caregiver alerted (simulated)
                </p>
              </>
            )}

            {screenState === "sos" && (
              <>
                <AlertTriangle className="size-9" aria-hidden="true" />
                <p className="mt-3 text-xl font-semibold">SOS sent (simulated)</p>
              </>
            )}

            {screenState === "resolved" && (
              <p className="text-2xl font-semibold">Glad you're OK</p>
            )}
          </div>
        </div>
      </div>

      <div
        className={cn(
          "absolute top-1/2 z-10 -translate-y-1/2",
          side === "right" ? "-right-2" : "-left-2",
        )}
      >
        {longPressProgress > 0 && (
          <svg
            className="pointer-events-none absolute left-1/2 top-1/2 size-14 -translate-x-1/2 -translate-y-1/2 -rotate-90 text-primary"
            viewBox="0 0 56 56"
            aria-hidden="true"
          >
            <circle
              cx="28"
              cy="28"
              r={BUTTON_RING_RADIUS}
              fill="none"
              stroke="currentColor"
              strokeDasharray={BUTTON_RING_CIRCUMFERENCE}
              strokeDashoffset={BUTTON_RING_CIRCUMFERENCE * (1 - longPressProgress)}
              strokeLinecap="round"
              strokeWidth="3"
            />
          </svg>
        )}
        <button
          type="button"
          aria-label={buttonLabel}
          className={cn(
            "relative h-10 rounded-full border border-watch-edge bg-watch-case shadow-sm transition-transform focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2",
            side === "right" ? "active:-translate-x-0.5" : "active:translate-x-0.5",
          )}
          style={SIDE_BUTTON_STYLE}
          onClick={handleButtonClick}
          onPointerDown={handlePointerDown}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerCancel}
          onPointerLeave={handlePointerUp}
        />
      </div>

      {screenState === "alerted" && alertHeartRate !== null && (
        <p className="mt-3 text-center text-xs text-muted-foreground" style={SMS_MESSAGE_STYLE}>
          Simulated SMS at {sentTime}: Faint detected at {alertHeartRate} BPM.
        </p>
      )}
    </div>
  )
}
