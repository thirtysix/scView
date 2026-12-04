import type { DatasetActivity } from "@/api/system";
import { stepLabel } from "@/lib/stepLabel";

/** Poll while something holds the dataset, and slowly otherwise (a run started elsewhere, by
 * the MCP or another tab, is seen within this). */
export const ACTIVITY_POLL_BUSY_MS = 3_000;
export const ACTIVITY_POLL_IDLE_MS = 15_000;

export function isHeld(a: DatasetActivity | null | undefined): boolean {
  return !!a && (!!a.run || a.edit);
}

/** What a waiting card says instead of a bare spinner, or null when nothing holds the dataset. */
export function waitText(a: DatasetActivity | null | undefined): string | null {
  if (!a) return null;
  if (a.run) {
    if (a.run.cancelling) return "Waiting for the run to stop";
    return a.run.step ? `Waiting for the run to finish (now: ${stepLabel(a.run.step)})` : "Waiting for the run to finish";
  }
  if (a.edit) return "Waiting for another change to this dataset to be saved";
  return null;
}

/** The header chip while something holds the dataset ("running: Clustering"), else null. */
export function chipText(a: DatasetActivity | null | undefined): string | null {
  if (!a) return null;
  if (a.run) return a.run.step ? `running: ${stepLabel(a.run.step)}` : "running";
  if (a.edit) return "saving";
  return null;
}

/** The banner over a page whose requests wait for the run, or null. */
export function bannerText(a: DatasetActivity | null | undefined): string | null {
  if (!a) return null;
  if (a.run) {
    const now = a.run.step ? ` (now: ${stepLabel(a.run.step)})` : " (preparing or saving)";
    return (
      `A pipeline run is working on this dataset${now}. The cards here wait for it and fill in ` +
      "once it has finished; nothing needs reloading."
    );
  }
  if (a.edit) {
    return "Another change to this dataset is being saved. The cards here wait for it and fill in once it is done.";
  }
  return null;
}
