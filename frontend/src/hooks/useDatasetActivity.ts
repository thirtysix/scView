import { useQuery } from "@tanstack/react-query";
import { getDatasetActivity, type DatasetActivity } from "@/api/system";
import { ACTIVITY_POLL_BUSY_MS, ACTIVITY_POLL_IDLE_MS, isHeld } from "@/lib/datasetActivity";

/** What holds the dataset now (a run, an edit), polled: fast while held, slowly otherwise. */
export function useDatasetActivity(datasetId: string | null | undefined): DatasetActivity | null {
  const q = useQuery({
    queryKey: ["dataset-activity", datasetId],
    queryFn: () => getDatasetActivity(datasetId as string),
    enabled: !!datasetId,
    refetchInterval: (query) => (isHeld(query.state.data) ? ACTIVITY_POLL_BUSY_MS : ACTIVITY_POLL_IDLE_MS),
    retry: false,
  });
  return q.data && q.data.dataset_id === datasetId ? q.data : null;
}
