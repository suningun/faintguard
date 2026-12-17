import { useEffect, useRef, type JSX } from "react"
import type { Camera } from "@/lib/types"
import type { ReplayFrame } from "@/sim/replay"
import { SCENES } from "@/sim/sceneMotion"
import { readReplay, useSimulatorStore } from "@/store/useSimulatorStore"

const WIDTH = 560
const HEIGHT = 315

function box(ctx: CanvasRenderingContext2D, color: string, x: number, y: number, w: number, h: number): void {
  ctx.fillStyle = color
  ctx.fillRect(x, y, w, h)
}

function oval(ctx: CanvasRenderingContext2D, color: string, x: number, y: number, rx: number, ry: number): void {
  ctx.fillStyle = color
  ctx.beginPath()
  ctx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2)
  ctx.fill()
}

function polygon(ctx: CanvasRenderingContext2D, color: string, points: readonly [number, number][]): void {
  ctx.fillStyle = color
  ctx.beginPath()
  for (const [x, y] of points) ctx.lineTo(x, y)
  ctx.closePath()
  ctx.fill()
}

function stroke(ctx: CanvasRenderingContext2D, color: string, width: number, points: readonly [number, number][]): void {
  ctx.strokeStyle = color
  ctx.lineWidth = width
  ctx.lineCap = "round"
  ctx.lineJoin = "round"
  ctx.beginPath()
  for (const [x, y] of points) ctx.lineTo(x, y)
  ctx.stroke()
}

function sky(ctx: CanvasRenderingContext2D, top: string, bottom: string): void {
  const gradient = ctx.createLinearGradient(0, 0, 0, 168)
  gradient.addColorStop(0, top)
  gradient.addColorStop(1, bottom)
  ctx.fillStyle = gradient
  ctx.fillRect(0, 0, WIDTH, HEIGHT)
}

function shore(ctx: CanvasRenderingContext2D, time: number): void {
  sky(ctx, "#718caf", "#ffbd84")
  const glow = ctx.createRadialGradient(189, 124, 12, 189, 124, 94)
  glow.addColorStop(0, "#ffe3a8d9")
  glow.addColorStop(1, "#ffc39300")
  ctx.fillStyle = glow
  ctx.fillRect(0, 10, WIDTH, 210)
  oval(ctx, "#ffe6ac", 189, 124, 22, 22)
  box(ctx, "#63818e", 0, 151, WIDTH, 101)
  for (let i = 0; i < 12; i++) {
    const y = 154 + i * i * 0.72
    const wobble = Math.sin(time + i) * 7
    stroke(ctx, i % 2 ? "#b9a696" : "#e3b18a", 1 + i * 0.19,
      [[179 - i * 3 + wobble, y], [195 + i * 4 + wobble, y]])
    stroke(ctx, "#91a1a2", 0.8 + i * 0.12, [[0, y + 3], [140 - i * 2, y + 3]])
  }
  polygon(ctx, "#ecc49b", [[0, 226], [105, 230], [230, 235], [348, 243], [560, 241], [560, 315], [0, 315]])
  stroke(ctx, "#f3dcc0", 3, [[0, 226], [105, 230], [230, 235], [348, 243], [560, 241]])
  oval(ctx, "#a58781", 461, 270, 29, 8)
  oval(ctx, "#ac9282", 73, 267, 24, 6)
}

function tree(ctx: CanvasRenderingContext2D, x: number, y: number, scale: number, i: number): void {
  box(ctx, "#806350", x - 6 * scale, y - 68 * scale, 12 * scale, 70 * scale)
  const color = i % 2 ? "#4f8063" : "#61916a"
  oval(ctx, color, x - 20 * scale, y - 65 * scale, 31 * scale, 26 * scale)
  oval(ctx, color, x + 22 * scale, y - 76 * scale, 30 * scale, 28 * scale)
  oval(ctx, i % 2 ? "#61916a" : "#78a16b", x, y - 95 * scale, 36 * scale, 29 * scale)
}

function trail(ctx: CanvasRenderingContext2D, running: boolean, scroll: number): void {
  sky(ctx, "#8ebbd6", "#e5ecd0")
  box(ctx, running ? "#82a471" : "#9cb678", 0, 135, WIDTH, 180)
  for (let i = 0; i < 7; i++) {
    const depth = ((i * 31 + scroll * 13) % 190) / 190
    const y = 133 + depth * depth * 157
    const spread = 42 + depth * 180
    const x = 280 - spread
    if (running) {
      stroke(ctx, "#708793", 1 + depth * 3, [[x - 20, y], [x - 20, y - 60 * depth], [x + 1, y - 61 * depth]])
    } else {
      tree(ctx, x, y, 0.35 + depth * 1.42, i)
      tree(ctx, 560 - x, y + 8, 0.3 + depth * 1.2, i + 1)
    }
  }
  polygon(ctx, running ? "#b95f4d" : "#d5be98", [[264, 137], [302, 137], [522, 315], [39, 315]])
  if (running) {
    for (let i = 0; i <= 6; i++) {
      stroke(ctx, "#f6eadc", 1.5, [[264 + i * 6.33, 137], [39 + i * 80.5, 315]])
    }
    box(ctx, "#8499a4", 437, 162, 96, 14)
    box(ctx, "#637e89", 452, 145, 88, 14)
  } else {
    stroke(ctx, "#aab182", 2, [[264, 137], [39, 315]])
    stroke(ctx, "#aab182", 2, [[302, 137], [522, 315]])
    box(ctx, "#735b4b", 445, 208, 6, 29)
    box(ctx, "#735b4b", 484, 208, 6, 29)
    box(ctx, "#ad7b58", 437, 192, 64, 19)
    box(ctx, "#c68f60", 432, 211, 73, 8)
  }
}

function room(ctx: CanvasRenderingContext2D): void {
  box(ctx, "#e4d4c1", 0, 0, WIDTH, HEIGHT)
  polygon(ctx, "#c1a384", [[0, 187], [560, 184], [560, 315], [0, 315]])
  box(ctx, "#fff5de", 45, 26, 124, 108)
  box(ctx, "#a6c9cc", 50, 31, 114, 98)
  box(ctx, "#faf0db", 103, 30, 4, 100)
  box(ctx, "#faf0db", 49, 78, 117, 4)
  polygon(ctx, "#ae9386", [[139, 228], [435, 222], [505, 291], [56, 297]])
  box(ctx, "#607d77", 105, 154, 186, 77)
  box(ctx, "#56706c", 93, 182, 19, 53)
  box(ctx, "#56706c", 282, 181, 20, 54)
  box(ctx, "#7d9b90", 111, 206, 168, 17)
  box(ctx, "#c69d6c", 118, 177, 40, 27)
  box(ctx, "#bb9a7c", 360, 46, 87, 66)
  box(ctx, "#e8c59b", 365, 50, 77, 58)
  oval(ctx, "#82a9a1", 413, 83, 19, 19)
  box(ctx, "#b47858", 478, 202, 30, 26)
  oval(ctx, "#527a62", 488, 186, 12, 28)
  oval(ctx, "#789266", 503, 187, 10, 18)
}

function stairs(ctx: CanvasRenderingContext2D, first: boolean, turn: boolean): void {
  sky(ctx, "#a4c5d7", "#e2e5d9")
  if (first) {
    polygon(ctx, "#d7dfd8", [[0, 0], [190, 65], [200, 194], [0, 310]])
    polygon(ctx, "#bbc9c4", [[560, 0], [389, 65], [369, 195], [560, 311]])
    for (let i = 0; i < 9; i++) {
      const y = 129 + i * i * 2.35
      const w = 89 + i * 26
      polygon(ctx, i % 2 ? "#c4bfb2" : "#d7d0c2", [[280 - w, y], [280 + w, y], [306 + w, y + 31], [254 - w, y + 31]])
      stroke(ctx, "#787e78", 2 + i * 0.13, [[280 - w, y], [280 + w, y]])
    }
    stroke(ctx, "#587880", 6, [[0, 206], [193, 116], [367, 116], [560, 206]])
    if (turn) box(ctx, "#879f99", 237, 63, 93, 65)
  } else {
    box(ctx, "#cfdad3", 0, 148, WIDTH, 167)
    for (let i = 0; i < 10; i++) {
      box(ctx, i % 2 ? "#c3beb0" : "#d6d0c1", 25 + i * 52, 266 - i * 15, 53, 55 + i * 16)
      stroke(ctx, "#827f76", 3, [[25 + i * 52, 266 - i * 15], [76 + i * 52, 266 - i * 15]])
    }
    stroke(ctx, "#526e75", 6, [[23, 193], [549, 44]])
    for (let i = 0; i < 6; i++) stroke(ctx, "#687f84", 4, [[26 + i * 102, 193 - i * 29], [26 + i * 102, 263 - i * 29]])
  }
}

function person(ctx: CanvasRenderingContext2D, x: number, y: number, frame: ReplayFrame): void {
  const m = frame.motion
  const look = m.setting === "stairs" && m.yaw > Math.PI / 2 ? -1 : 1
  const outfit = SCENES[m.setting]
  const swing = Math.sin(m.stride) * m.gait * (m.setting === "track" ? 19 : 12)
  const skin = "#ad7358"
  const hip = 53 - 29 * m.sit - 44 * m.down
  oval(ctx, "#34444935", x, y, 24 + 34 * m.down, 5)
  ctx.save()
  ctx.translate(x, y - hip)
  ctx.scale(look, 1)
  ctx.rotate(1.42 * m.down + frame.warning * (1 - m.sit) * (1 - m.down) * Math.sin(frame.elapsed * 4.6) * 0.10)
  for (const side of [-1, 1]) {
    const kneeX = 19 * m.sit + swing * side
    const footY = (hip + 7 * m.sit) * (1 - m.down) + 47 * m.down - Math.max(0, swing * side) * 0.53
    const footX = kneeX + swing * side * 0.68 + 3
    stroke(ctx, outfit.pants, 11, [[-2 * side, 0], [kneeX, 24 - 15 * m.sit]])
    stroke(ctx, outfit.short ? skin : outfit.pants, 9, [[kneeX, 24 - 15 * m.sit], [footX, footY]])
    stroke(ctx, outfit.shoes, 7, [[footX - 3, footY], [footX + 8, footY]])
  }
  ctx.rotate(0.48 * m.phone + 0.12 * m.gait)
  stroke(ctx, outfit.top, 21, [[0, -5], [0, -32]])
  const wristX = 5 + 15 * m.phone + 14 * m.checkBand + 15 * m.support - swing * 0.55
  const wristY = -7 - 12 * m.phone - 17 * m.checkBand - 9 * m.support
  stroke(ctx, outfit.top, 10, [[0, -28], [-5, -18]])
  stroke(ctx, skin, 6, [[-5, -18], [wristX, wristY]])
  box(ctx, "#243943", wristX - 2, wristY - 3, 5, 6)
  if (m.phone > 0.35) box(ctx, "#416373", wristX + 1, wristY - 11, 5, 12)
  oval(ctx, skin, 1, -45, 10, 12)
  oval(ctx, "#342b30", -1, -51, 10, 7)
  oval(ctx, "#f3e4d6", 6, -45, 2, 1.2)
  if (m.setting === "track" || m.setting === "beach") {
    box(ctx, outfit.trim, -10, -51, m.setting === "beach" ? 25 : 21, 4)
  }
  ctx.restore()
}

function draw(ctx: CanvasRenderingContext2D, camera: Camera, frame: ReplayFrame): void {
  const m = frame.motion
  const first = camera === "first"
  ctx.clearRect(0, 0, WIDTH, HEIGHT)
  ctx.save()
  if (first && m.down > 0) {
    ctx.translate(WIDTH / 2, HEIGHT / 2)
    ctx.rotate(m.down * 0.4)
    ctx.scale(1 + m.down * 0.36, 1 + m.down * 0.36)
    ctx.translate(-WIDTH / 2, -HEIGHT / 2)
  }
  if (m.setting === "beach") shore(ctx, frame.elapsed)
  if (m.setting === "park" || m.setting === "track") trail(ctx, m.setting === "track", m.stroll)
  if (m.setting === "stand-up") room(ctx)
  if (m.setting === "stairs") stairs(ctx, first, m.yaw > Math.PI / 2)
  ctx.restore()
  if (!first) {
    const x = m.setting === "stairs" ? 61 - 109 * m.z : m.setting === "stand-up" ? 260 - 86 * m.z : 280
    const y = m.setting === "stairs" ? 263 - 71 * m.y : m.setting === "stand-up" ? 259 - 27 * m.sit : 258
    person(ctx, x, y, frame)
  }
}

export function SceneCanvas({ camera }: { readonly camera: Camera }): JSX.Element {
  const ref = useRef<HTMLCanvasElement>(null)
  const setting = useSimulatorStore((state) => state.frame.motion.setting)
  const label = useSimulatorStore((state) => state.frame.motion.label)
  useEffect(() => {
    const canvas = ref.current
    const ctx = canvas?.getContext("2d")
    if (!canvas || !ctx) return
    let animation = 0
    let last = -Infinity
    const paint = (timestamp: number) => {
      if (timestamp - last >= 30) {
        const width = canvas.clientWidth * Math.min(window.devicePixelRatio, 2)
        const height = canvas.clientHeight * Math.min(window.devicePixelRatio, 2)
        if (width > 0 && height > 0) {
          if (canvas.width !== Math.round(width)) canvas.width = Math.round(width)
          if (canvas.height !== Math.round(height)) canvas.height = Math.round(height)
          ctx.setTransform(canvas.width / WIDTH, 0, 0, canvas.height / HEIGHT, 0, 0)
          draw(ctx, camera, readReplay(timestamp))
        }
        last = timestamp
      }
      animation = requestAnimationFrame(paint)
    }
    animation = requestAnimationFrame(paint)
    return () => cancelAnimationFrame(animation)
  }, [camera])
  return (
    <canvas ref={ref} className="absolute inset-0 h-full w-full" role="img"
      aria-label={`${SCENES[setting].name}, ${label}, ${camera}-person view`} />
  )
}
