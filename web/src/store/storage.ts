/** Reads validated JSON, falling back when storage is blocked or contains invalid data. */
export function loadJson<T>(
  key: string,
  fallback: T,
  isValue: (value: unknown) => value is T,
): T {
  try {
    const raw = window.localStorage.getItem(key)
    if (raw === null) return fallback
    const value: unknown = JSON.parse(raw)
    return isValue(value) ? value : fallback
  } catch (err) {
    console.warn(`Could not read ${key} from storage`, err)
    return fallback
  }
}

/** Persists JSON without letting unavailable or full storage interrupt the app. */
export function saveJson(key: string, value: unknown): boolean {
  try {
    window.localStorage.setItem(key, JSON.stringify(value))
    return true
  } catch (err) {
    console.warn(`Could not save ${key} to storage`, err)
    return false
  }
}
