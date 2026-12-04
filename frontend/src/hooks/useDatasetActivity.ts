import { useQuery } from "@tanstack/react-query";
import { getDatasetActivity, type DatasetActivity } from "@/api/system";
import { ACTIVITY_POLL_BUSY_MS, ACTIVITY_POLL_IDLE_MS, isBusy } from "@/lib/datasetActivity";

/** What works on the dataset now (a run, an edit, a long computation), polled: fast while busy,
 * slowly otherwise. */
export function useDatasetActivity(datasetId: string | null | undefined): DatasetActivity | null {
  const q = useQuery({
    queryKey: ["dataset-activity", datasetId],
    queryFn: () => getDatasetActivity(datasetId as string),
    enabled: !!datasetId,
    refetchInterval: (query) => (isBusy(query.state.data) ? ACTIVITY_POLL_BUSY_MS : ACTIVITY_POLL_IDLE_MS),
    retry: false,
  });
  return q.data && q.data.dataset_id === datasetId ? q.data : null;
}
