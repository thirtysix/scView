import { apiFetch } from "./client";

/** The backend's memory budget (GET /system/memory). */
export interface SystemMemory {
  /** What scView may use; null when unknown */
  limit_bytes: number | null;
  used_bytes: number | null;
  available_bytes: number | null;
  /** A container limit (SCVIEW_MEMORY_GB), not the whole machine's memory */
  limited: boolean;
  source: "container limit" | "machine" | "unknown";
  /** Set when the previous backend was killed (most often out of memory) and restarted */
  unclean_restart?: { restarted_at: string; previous_start: string | null } | null;
  /** A hosted site (DEPLOYMENT_MODE=public): its users ask the site admin for memory, not .env */
  hosted?: boolean;
}

export function getSystemMemory(): Promise<SystemMemory> {
  return apiFetch<SystemMemory>("/system/memory");
}

/** This scView's version and the latest release (GET /system/version). */
export interface SystemVersion {
  version: string;
  /** "off": UPDATE_CHECK=false, GitHub is never asked */
  check: "on" | "off";
  /** The latest release on GitHub; null when off or it could not be read */
  latest: string | null;
  update_available: boolean;
  release_url: string | null;
}

export function getSystemVersion(): Promise<SystemVersion> {
  return apiFetch<SystemVersion>("/system/version");
}

/** What holds a dataset now (GET /datasets/{id}/activity): never waits for the dataset. */
export interface DatasetActivity {
  dataset_id: string;
  /** The pipeline run working on it; `step` null before its first step and while it saves */
  run: { step: string | null; cancelling: boolean } | null;
  /** Another change holds the dataset (a label save, markers being computed, a result being saved) */
  edit: boolean;
  /** Long computations working on it that hold no lock (copy number, the variable-gene check, ...),
   * earliest first; absent from a backend before v0.93 */
  compute?: DatasetCompute[];
}

export interface DatasetCompute {
  kind: string;
  /** What the page says: "Copy number" */
  label: string;
  /** ISO time it started */
  started: string;
}

export function getDatasetActivity(datasetId: string): Promise<DatasetActivity> {
  return apiFetch<DatasetActivity>(`/datasets/${encodeURIComponent(datasetId)}/activity`);
}
