import type { NumericReading } from "@/api/de";
import { CapNote } from "@/components/common/Caption";

/** "development_stage: 12 text values read as numbers (unit: year), one slope". */
export function readingSummary(name: string, r: NumericReading): string {
  const n = `${r.n_values.toLocaleString()} text value${r.n_values === 1 ? "" : "s"}`;
  return `${name}: ${n} read as numbers${r.unit ? ` (unit: ${r.unit})` : ""}, fitted as one slope`;
}

/**
 * Pseudobulk DE: each numeric covariate held as text ("54-year-old stage") with the number
 * each value was read as, so the numbers in the design can be checked. Collapsed by default.
 */
export function NumericReadings({ readings }: { readings?: Record<string, NumericReading> }) {
  const entries = Object.entries(readings ?? {});
  if (!entries.length) return null;
  return (
    <div className="mt-0.5" data-testid="de-numeric-readings">
      {entries.map(([name, r]) => (
        <details key={name} className="mt-0.5">
          <summary className="cursor-pointer text-slate-500">{readingSummary(name, r)}</summary>
          <table className="mt-0.5 text-[10px] text-slate-600">
            <thead>
              <tr className="text-left text-slate-500">
                <th className="pr-3 font-medium" title="The covariate's value as the dataset holds it">
                  Value
                </th>
                <th className="pr-3 text-right font-medium" title="The number fitted for this value">
                  Number
                </th>
                <th className="text-right font-medium" title="Pseudobulk samples with this value">
                  Samples
                </th>
              </tr>
            </thead>
            <tbody>
              {r.rows.map((row) => (
                <tr key={row.value}>
                  <td className="pr-3">{row.value}</td>
                  <td className="pr-3 text-right tabular-nums">
                    {row.number.toLocaleString(undefined, { maximumFractionDigits: 3 })}
                  </td>
                  <td className="text-right tabular-nums">{row.n_samples.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <CapNote shown={r.rows.length} total={r.n_values} by="number, smallest first" />
        </details>
      ))}
    </div>
  );
}
