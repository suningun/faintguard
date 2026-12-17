import type { JSX } from "react"
import { createHashRouter, Navigate, RouterProvider } from "react-router"
import Simulator from "@/views/Simulator"

const router = createHashRouter([
  { path: "/", element: <Navigate to="/simulator" replace /> },
  { path: "/simulator", element: <Simulator /> },
])

/** Redirects the root URL to the single simulator page. */
export function App(): JSX.Element {
  return <RouterProvider router={router} />
}
