import { useEffect, useRef, useState, type JSX } from "react"

const COUNTDOWN_SECONDS = 30
const MILLISECONDS_PER_SECOND = 1000
const COUNTDOWN_REFRESH_MS = 250
const MIN_REMAINING_SECONDS = 0
const RING_RADIUS = 48
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS
const RING_VIEWBOX = "0 0 120 120"
const RING_STROKE_WIDTH = 8

type CollapseCountdownProps = {
  readonly startedAt: number
  readonly onComplete: () => void
}

function getRemainingSeconds(startedAt: number): number {
  const elapsedMilliseconds = Date.now() - startedAt
  const remainingMilliseconds = COUNTDOWN_SECONDS * MILLISECONDS_PER_SECOND - elapsedMilliseconds
  return Math.max(MIN_REMAINING_SECONDS, Math.ceil(remainingMilliseconds / MILLISECONDS_PER_SECOND))
}

/** Counts down from the recorded collapse time until the caregiver alert is sent. */
export function CollapseCountdown({
  startedAt,
  onComplete,
}: CollapseCountdownProps): JSX.Element {
  const [remainingSeconds, setRemainingSeconds] = useState(() => getRemainingSeconds(startedAt))
  const completionCalled = useRef(false)
  const progress = remainingSeconds / COUNTDOWN_SECONDS

  useEffect(() => {
    const updateCountdown = () => {
      const nextRemainingSeconds = getRemainingSeconds(startedAt)
      setRemainingSeconds(nextRemainingSeconds)
      if (nextRemainingSeconds === 0 && !completionCalled.current) {
        completionCalled.current = true
        onComplete()
      }
    }

    updateCountdown()
    const intervalId = window.setInterval(updateCountdown, COUNTDOWN_REFRESH_MS)
    return () => window.clearInterval(intervalId)
  }, [startedAt, onComplete])

  return (
    <div className="flex flex-col items-center gap-3">
      <div
        role="timer"
        aria-label="Time remaining before caregiver alert"
        className="relative grid size-28 place-items-center"
      >
        <svg viewBox={RING_VIEWBOX} className="absolute inset-0 size-full -rotate-90" aria-hidden="true">
          <circle
            cx="60"
            cy="60"
            r={RING_RADIUS}
            fill="none"
            stroke="currentColor"
            strokeOpacity="0.25"
            strokeWidth={RING_STROKE_WIDTH}
          />
          <circle
            cx="60"
            cy="60"
            r={RING_RADIUS}
            fill="none"
            stroke="currentColor"
            strokeDasharray={RING_CIRCUMFERENCE}
            strokeDashoffset={RING_CIRCUMFERENCE * (1 - progress)}
            strokeLinecap="round"
            strokeWidth={RING_STROKE_WIDTH}
          />
        </svg>
        <span className="text-4xl font-semibold tabular-nums">{remainingSeconds}</span>
      </div>
    </div>
  )
}
