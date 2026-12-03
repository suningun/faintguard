import { useEffect, useRef } from "react"
import { BandSimulator } from "@/sim/bandSimulator"
import { predict } from "@/model/predict"
import { useSimulatorStore } from "@/store/useSimulatorStore"

/** Produces one reading per second to keep the local simulator state current. */
export function useBandSimulation(): void {
  const deviceId = useSimulatorStore((state) => state.deviceId)
  const simulatorRef = useRef<BandSimulator | null>(null)

  useEffect(() => {
    simulatorRef.current = new BandSimulator(deviceId)

    const tick = () => {
      try {
        const { scenario, scenarioStartedAt, readings, addReading } = useSimulatorStore.getState()
        const secondsInScenario = Math.floor((Date.now() - scenarioStartedAt) / 1000)
        const simulator = simulatorRef.current
        if (!simulator) {
          throw new Error("Band simulator is not initialized.")
        }
        const reading = simulator.next(scenario, secondsInScenario)
        const prediction = predict([...readings, reading])
        addReading(reading, prediction)
      } catch (err) {
        console.error("Simulation step failed; skipping this second", err)
      }
    }

    tick()
    const intervalId = setInterval(tick, 1000)
    return () => {
      clearInterval(intervalId)
    }
  }, [deviceId])
}
