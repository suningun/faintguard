import type { JSX, ReactNode } from "react"
import { cn } from "@/lib/utils"

type Option<T extends string> = {
  readonly value: T
  readonly label: string
  readonly icon?: ReactNode
}

type SegmentedControlProps<T extends string> = {
  readonly label: string
  readonly options: readonly Option<T>[]
  readonly value: T
  readonly onChange: (value: T) => void
  readonly dimmed?: boolean
}

/** Provides accessible, compact choices without changing the selected value model. */
export function SegmentedControl<T extends string>({
  label,
  options,
  value,
  onChange,
  dimmed,
}: SegmentedControlProps<T>): JSX.Element {
  return (
    <div className={cn(dimmed && "rounded-lg bg-muted/50 p-2")}>
      <p className="mb-2 text-xs uppercase tracking-wide text-muted-foreground">{label}</p>
      <div
        role="radiogroup"
        aria-label={label}
        className={cn(
          "inline-flex overflow-hidden rounded-lg border border-border bg-background",
          dimmed && "border-dashed bg-muted/70",
        )}
      >
        {options.map((option) => (
          <button
            key={option.value}
            type="button"
            role="radio"
            aria-checked={option.value === value}
            onClick={() => onChange(option.value)}
            className={cn(
              "inline-flex h-10 items-center gap-1 px-4 text-sm transition-colors focus-visible:z-10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset",
              dimmed
                ? "cursor-not-allowed bg-muted text-muted-foreground"
                : option.value === value
                  ? "bg-primary text-primary-foreground"
                  : "text-muted-foreground hover:bg-muted hover:text-foreground",
            )}
          >
            {option.icon && <span aria-hidden="true">{option.icon}</span>}
            {option.label}
          </button>
        ))}
      </div>
    </div>
  )
}
