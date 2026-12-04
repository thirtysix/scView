import { unitTitle, unitWord } from "@/lib/spatial";
import { useDatasetStore } from "@/stores/datasetStore";
import { formatNumber } from "@/lib/formatting";
import { DatasetDownloadMenu } from "@/components/common/DatasetDownloadMenu";
import { SessionMenu } from "@/components/common/SessionMenu";
import { ShareLinkButton } from "@/components/common/ShareLinkButton";
import type { LargeDatasetInfo } from "@/api/types";
import { largeDatasetTitle } from "@/lib/largeDataset";
import { useDatasetActivity } from "@/hooks/useDatasetActivity";
import { chipText, chipTitle } from "@/lib/datasetActivity";

function LargeDatasetNote({ info }: { info: LargeDatasetInfo }) {
  const slow = info.gene_store !== "ready" || !info.counts;
  return (
    <span
      title={largeDatasetTitle(info)}
      className={`rounded-full px-2 py-0.5 text-xs font-medium ${slow ? "bg-amber-100 text-amber-700" : "bg-sky-100 text-sky-700"}`}
    >
      Large dataset: matrices stay on disk{slow ? " (see note)" : ""}
    </span>
  );
}

export function Header() {
  const currentDataset = useDatasetStore((s) => s.currentDataset);
  // A run, an edit or a long computation (copy number, a variable-gene check) working on the
  // dataset: said in the chip, not "ready".
  const activity = useDatasetActivity(currentDataset?.id);
  const held = chipText(activity);

  return (
    <header className="flex h-14 shrink-0 items-center justify-between border-b border-slate-200 bg-white px-6">
      <div className="flex items-center gap-4">
        {currentDataset ? (
          <>
            <h1 className="text-sm font-semibold text-slate-900">
              {currentDataset.name}
            </h1>
            <div className="flex gap-3 text-xs text-slate-500">
              {currentDataset.n_cells != null && (
                <span title={`${unitTitle(currentDataset.spatial)} (rows of obs) in the dataset as stored`}>{formatNumber(currentDataset.n_cells)} {unitWord(currentDataset.spatial)}</span>
              )}
              {currentDataset.n_genes != null && (
                <span title="Genes (rows of var) in the dataset's expression matrix">{formatNumber(currentDataset.n_genes)} genes</span>
              )}
              {currentDataset.large?.matrices_on_disk && <LargeDatasetNote info={currentDataset.large} />}
              <span
                data-testid="dataset-status"
                title={held ? (chipTitle(activity) ?? undefined) : undefined}
                className={`rounded-full px-2 py-0.5 text-xs font-medium ${
                  held
                    ? "bg-amber-100 text-amber-700"
                    : currentDataset.status === "ready"
                    ? "bg-emerald-100 text-emerald-700"
                    : currentDataset.status === "converting"
                      ? "bg-amber-100 text-amber-700"
                      : currentDataset.status === "error"
                        ? "bg-red-100 text-red-700"
                        : "bg-slate-100 text-slate-600"
                }`}
              >
                {held ?? currentDataset.status}
              </span>
            </div>
          </>
        ) : (
          <h1 className="text-sm text-slate-400">No dataset loaded</h1>
        )}
      </div>
      <div className="flex items-center gap-2">
        <SessionMenu />
        <ShareLinkButton />
        {currentDataset?.status === "ready" && <DatasetDownloadMenu datasetId={currentDataset.id} />}
      </div>
    </header>
  );
}
