import type { DatasetActivity } from "@/api/system";
import { stepLabel } from "@/lib/stepLabel";

/** Poll while something holds the dataset, and slowly otherwise (a run started elsewhere, by
 * the MCP or another tab, is seen within this). */
export const ACTIVITY_POLL_BUSY_MS = 3_000;
export const ACTIVITY_POLL_IDLE_MS = 15_000;

/** A run or an edit holds the dataset: its requests wait. */
export function isHeld(a: DatasetActivity | null | undefined): boolean {
  return !!a && (!!a.run || a.edit);
}

function computes(a: DatasetActivity | null | undefined) {
  return a?.compute ?? [];
}

/** Something works on the dataset: a run, an edit, or a long computation that holds no lock
 * (copy number, a variable-gene check). Polled fast while it lasts. */
export function isBusy(a: DatasetActivity | null | undefined): boolean {
  return isHeld(a) || computes(a).length > 0;
}

/** "Copy number", "Copy number +1" when several run at once. */
function computeNames(a: DatasetActivity | null | undefined): string | null {
  const [first, ...rest] = computes(a);
  if (!first) return null;
  return rest.length > 0 ? `${first.label} +${rest.length}` : first.label;
}

function minutesSince(iso: string, now: number): number {
  const t = Date.parse(iso);
  return Number.isFinite(t) ? Math.max(0, Math.floor((now - t) / 60_000)) : 0;
}

/** The chip's tooltip for computations that hold no lock: each one and how long it has run.
 * Other requests still answer meanwhile, so no page shows a waiting banner for these. */
export function computeText(a: DatasetActivity | null | undefined, now: number = Date.now()): string | null {
  const c = computes(a);
  if (c.length === 0) return null;
  const each = c.map((x) => {
    const m = minutesSince(x.started, now);
    return `${x.label} (${m < 1 ? "under a minute" : `${m} min`})`;
  });
  return `Running on this dataset: ${each.join(", ")}. Its result is saved when it ends; other views still answer meanwhile.`;
}

/** What a waiting card says instead of a bare spinner, or null when nothing holds the dataset. */
export function waitText(a: DatasetActivity | null | undefined): string | null {
  if (!a) return null;
  if (a.run) {
    if (a.run.cancelling) return "Waiting for the run to stop";
    if (a.run.step) return `Waiting for the run to finish (now: ${stepLabel(a.run.step)})`;
    // Work that has the dataset to itself and names itself (pseudotime, PAGA): no pipeline run.
    const names = computeNames(a);
    return names ? `Waiting for ${names} to finish` : "Waiting for the run to finish";
  }
  if (a.edit) return "Waiting for another change to this dataset to be saved";
  return null;
}

/** The header chip while something works on the dataset ("running: Clustering", "running: Copy
 * number"), else null. A computation is named before an edit: its own save holds the lock. */
export function chipText(a: DatasetActivity | null | undefined): string | null {
  if (!a) return null;
  const names = computeNames(a);
  if (a.run) return a.run.step ? `running: ${stepLabel(a.run.step)}` : names ? `running: ${names}` : "running";
  if (names) return `running: ${names}`;
  if (a.edit) return "saving";
  return null;
}

/** The chip's tooltip: what a waiting card says, else the computations. */
export function chipTitle(a: DatasetActivity | null | undefined, now: number = Date.now()): string | null {
  return waitText(a) ?? computeText(a, now);
}

/** The banner over a page whose requests wait for the run, or null. */
export function bannerText(a: DatasetActivity | null | undefined): string | null {
  if (!a) return null;
  if (a.run) {
    const names = a.run.step ? null : computeNames(a);
    if (names)
      return (
        `${names} is working on this dataset. The cards here wait for it and fill in once it has ` +
        "finished; nothing needs reloading."
      );
    const now = a.run.step ? ` (now: ${stepLabel(a.run.step)})` : " (preparing or saving)";
    return (
      `A pipeline run is working on this dataset${now}. The cards here wait for it and fill in ` +
      "once it has finished; nothing needs reloading."
    );
  }
  if (a.edit) {
    const names = computeNames(a);
    return (
      `Another change to this dataset is being saved${names ? ` (running now: ${names})` : ""}. ` +
      "The cards here wait for it and fill in once it is done."
    );
  }
  return null;
}
