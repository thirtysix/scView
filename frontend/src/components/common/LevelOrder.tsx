import { ChevronLeft, ChevronRight, Plus, X } from "lucide-react";
import { Help } from "@/components/common/Help";
import { MIN_TREND_LEVELS, moveLevel } from "@/lib/orderedLevels";

/**
 * The levels of a trend, in order: move one earlier or later, leave one out, put one back.
 * Starts from the column's own order (its saved category order); the first level is the start.
 */
export function LevelOrder({
  options,
  value,
  onChange,
}: {
  /** Every value of the column, in its own order. */
  options: readonly string[];
  /** The levels kept, in the order chosen. */
  value: readonly string[];
  onChange: (levels: string[]) => void;
}) {
  const left = options.filter((v) => !value.includes(v));
  const btn =
    "rounded p-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700 disabled:opacity-30";
  return (
    <div
      className="flex flex-wrap items-center gap-1.5 text-xs"
      data-testid="level-order"
    >
      <span className="text-slate-500">
        <Help id="trend.order">Order</Help>
      </span>
      {value.map((v, i) => (
        <span key={v} className="flex items-center gap-0.5">
          {i > 0 && <span className="px-0.5 text-slate-400">&lt;</span>}
          <span className="flex items-center rounded-full border border-primary/40 bg-primary/10 py-0.5 pl-1 pr-1.5 text-primary">
            <button
              type="button"
              aria-label={`Move ${v} earlier`}
              disabled={i === 0}
              onClick={() => onChange(moveLevel(value, i, -1))}
              className={btn}
            >
              <ChevronLeft className="h-3 w-3" />
            </button>
            <span className="px-0.5">{v}</span>
            <button
              type="button"
              aria-label={`Move ${v} later`}
              disabled={i === value.length - 1}
              onClick={() => onChange(moveLevel(value, i, 1))}
              className={btn}
            >
              <ChevronRight className="h-3 w-3" />
            </button>
            <button
              type="button"
              aria-label={`Leave ${v} out`}
              onClick={() => onChange(value.filter((x) => x !== v))}
              className={btn}
            >
              <X className="h-3 w-3" />
            </button>
          </span>
        </span>
      ))}
      {left.map((v) => (
        <button
          key={v}
          type="button"
          aria-label={`Put ${v} back`}
          onClick={() => onChange([...value, v])}
          className="flex items-center gap-0.5 rounded-full border border-slate-200 px-2 py-0.5 text-slate-400 hover:bg-slate-50"
        >
          <Plus className="h-3 w-3" />
          {v}
        </button>
      ))}
      {value.length < MIN_TREND_LEVELS && (
        <span className="text-amber-700">
          A trend needs at least {MIN_TREND_LEVELS} levels.
        </span>
      )}
    </div>
  );
}
