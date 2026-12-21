# scView

**A Docker-based, browser-native workspace for single-cell RNA-seq, with an AI co-pilot and built-in provenance.**

scView pairs interactive, linked visualizations (UMAP/t-SNE/PCA, gene expression, clusters,
markers, gene sets, pathway enrichment) with two things most single-cell tools lack: an **AI
assistant that interprets your data and coaches the next analysis step**, and **built-in
provenance**, "git for the h5ad", so you can always answer *"what was done to this data, and
why?"* Wet-lab and dry-lab users go from a raw matrix to annotated, reproducible figures without
writing code.

https://github.com/user-attachments/assets/486aaf9d-bf77-4a20-9f1f-28bc3bf81e8c

*A full run-through with an on-screen real-time clock: load a dataset, AI-assisted assessment, Unified View, cluster colors, marker-gene expression, 3D embedding, enrichment. Fast-forwarded sections visibly race the clock.*

## Contents

- [Why scView](#why-scview)
- [Screenshots](#screenshots)
  - [Unified View](#unified-view)
  - [Differential expression (volcano)](#differential-expression-volcano)
  - [Pathway enrichment: programs, not a wall of terms](#pathway-enrichment-programs-not-a-wall-of-terms)
  - [Joint embedding across datasets](#joint-embedding-across-datasets)
  - [Compare datasets](#compare-datasets)
  - [AI co-pilot](#ai-co-pilot)
  - [Literature-grounded answers](#literature-grounded-answers)
  - [Methods from provenance](#methods-from-provenance)
  - [AI-assisted Data Assessment](#ai-assisted-data-assessment)
  - [Proactive insight on open](#proactive-insight-on-open)
  - [History / provenance](#history--provenance)
  - [Forgiving data import](#forgiving-data-import)
- [Installation and usage](#installation-and-usage)
  - [Requirements](#requirements)
  - [Windows, step by step](#windows-step-by-step)
  - [Windows troubleshooting](#windows-troubleshooting)
  - [macOS and Linux](#macos-and-linux)
  - [Other ways to start](#other-ways-to-start)
  - [Using Podman instead of Docker](#using-podman-instead-of-docker)
  - [Once it's running](#once-its-running)
  - [First steps](#first-steps)
  - [Optional: enable the AI features](#optional-enable-the-ai-features)
  - [Use scView from your AI agent (MCP)](#use-scview-from-your-ai-agent-mcp)
  - [Updating](#updating)
- [Architecture](#architecture)
- [Development](#development)
- [Status](#status)
- [License](#license)

---

## Why scView

Single-cell analysis forces a split: code-first pipelines (Scanpy/Seurat) are powerful but
inaccessible; point-and-click viewers (cellxgene, Loupe) mostly *display precomputed results*.
Neither **interprets** the data for you nor **records** what was done in a way a collaborator or
reviewer can audit. scView closes both gaps:

- **AI co-pilot (grounded and cited).** Ask about your data in plain language. Answers are grounded
  in your dataset's results plus provenance **and** a scRNA-seq methods/literature corpus (with
  cross-encoder reranking for sharper citations), linked to PubMed or jump-to-cluster. A cheap intent
  classifier routes each question so it only spends what it needs, and it's available even before a
  dataset is loaded. The co-pilot also **drives the UI** ("color by cell type", "run clustering at
  resolution 1.0") via confirm-gated, allow-listed actions, **answers "what is this?"** from a ✦ on any
  cluster, gene, marker, or pathway, and can **write a methods paragraph** from the provenance recipe.
- **Drive it from your own AI agent (MCP).** Claude Code or any MCP client connects to `/mcp` and gets
  87 tools over the same code the UI runs: import, processing, donor-aware statistics, enrichment,
  spatial analysis and plots ([how](#use-scview-from-your-ai-agent-mcp)).
- **AI-assisted assessment.** A deterministic assessor reports the state of ~15 preprocessing
  steps; an LLM advisor recommends the next steps with reasons and sized parameters; *you* always
  approve before anything runs. A one-line "I notice…" insight on open points you at the right next step.
  **Cluster QC** flags clusters that look low quality, doublet-rich, very small or driven by
  dissociation stress against the typical cluster; QC plots split by sample, batch or cluster; a
  batch that coincides with the condition is flagged before it can mislead DE; and **Explain this data** writes a short, cited QC report from the same numbers
  (saved per dataset, so reopening it costs nothing). **QC thresholds** are set on the histograms
  with a live count of the cells each would remove per sample and cluster, and the **doublet
  threshold** on a score histogram beside the rate expected from each sample's size.
  Normalisation can use **analytic Pearson residuals** instead of the shifted log, with a
  mean–variance plot to compare them. **Annotation confidence** gives every cell a calibrated
  label-fit flag (conformal prediction sets), and a **variable-gene check** re-clusters under
  other gene selections to show which clusters are robust.
- **Provenance: "git for the h5ad".** Every step is recorded into the data as a commit-style,
  replayable recipe with dependency-aware *edit and re-run from here*. Originals stay immutable.
- **Cell-type annotation, three ways.** Tissue-agnostic LLM-from-markers (default, no reference model
  to pick), reference-based CellTypist, or an offline marker-score method; labels are editable inline.
- **Forgiving multi-format ingestion.** h5ad, 10x MEX/HDF5, loom, zarr, dense CSV, Seurat `.rds`,
  and nf-core/scrnaseq outputs, via a guided "Add Data" flow. Human or mouse is detected from the
  gene names, and cell-cycle scoring works on both.
- **RNA velocity and 10x Multiome ATAC.** Velocity (steady-state and stochastic, matching scVelo 0.3.3 arrow for
  arrow) from spliced and unspliced counts, drawn on the plot with phase portraits. Multiome peaks stay on disk:
  LSI as Signac runs it, ATAC UMAP and clusters, WNN on RNA + ATAC, gene activity, differential peaks with a depth covariate, peak-gene links as Signac runs them, JASPAR motifs in peaks with enrichment and chromVAR, and from the
  fragments file TSS enrichment, nucleosome signal and coverage tracks.
- **Spatial data on its own terms.** Visium (Space Ranger `outs/`), Visium HD (16 or 8 um bins, or Space
  Ranger 4's segmented cells) and Xenium output folders open on the tissue image, with cell and nucleus outlines
  once you zoom in and, on Xenium, transcripts as dots. Find spatially variable genes (Moran's I), spatial domains
  (CellCharter's method), neighbourhood enrichment, co-occurrence and composition niches, with the QC rules
  adapted: no % mito cut on spots and bins, panel settings on targeted panels.
- **Unified, linked, server-backed exploration.** A Kana-style single screen: scatter plus tabbed
  Markers/Expression/Gene Sets/Enrichment/DE plus violin, served by a FastAPI backend over Apache
  Arrow and drawn with deck.gl. Datasets too big for memory run and open with their matrices on disk
  (a 1.3M-cell mouse brain ran end to end, peaking at about 17 GB). Lasso (or click) a population for a **volcano of differential
  expression**, and export any table to CSV. **Compare two datasets'** cell-type composition side by
  side, gauge **batch-integration quality**, and your workspace is **restored across reloads**.
  **Split the plot by a condition** into linked panels that share one camera and one expression
  scale, **compare 2-4 colourings** side by side, **label cells by hand** from a selection (with
  undo), **split one cluster into sub-clusters** on its own graph, **compare clustering
  resolutions** before keeping one, and compute **diffusion pseudotime** from a start cluster you
  pick, with a **PAGA** graph of the groups and the **genes that change along it** (per branch). Datasets open coloured by their cell types, with each group's name on the plot.
  **Filter cells** by gene expression and metadata with AND/OR conditions into a selection, and
  **save the whole workspace as a session file** to open again later or send to a colleague.
- **Donor-aware statistics.** Between-groups DE can run as **pseudobulk** (each donor's counts
  summed and tested with DESeq2, paired when every donor is in both groups), and the cell-level
  test reports how many donors stand behind each side, so a condition effect isn't confused with
  one donor. Per-donor plots test patients against controls on donor values, and DE warns when the
  two sides differ in sex.
- **Figures and data out.** Every chart downloads as a high-resolution PNG or an SVG, the embedding
  as a PNG with its legend, and the dataset as its processed `.h5ad`, cell metadata or marker tables.
- **Joint embedding across datasets.** Pick two or more datasets and scView merges their raw counts
  on the shared genes (recovering counts from the original upload if processing replaced them),
  then processes them together with Harmony: one UMAP, one clustering and one marker set, with a
  `dataset` column for each cell's origin and the uncorrected UMAP kept for a before/after check,
  plus mixing (iLISI) and cell-type conservation before and after correction, a warning when
  correction looks like it merged real cell types, and each cluster's make-up by dataset.
  The DE tab's **Between groups** mode then compares datasets or conditions within a single cell
  type or cluster. The source datasets are never modified. **Composition** between conditions is
  tested with donors or samples as replicates (propeller-style), not cells.
- **Pathway enrichment that stays readable.** Over-representation analysis against MSigDB
  collections (downloaded from the Broad Institute on first start) (Hallmark, GO, Reactome, KEGG, cell-type signatures), scored against the genes your
  experiment actually measured. A **Programs view** then collapses the usual wall of near-duplicate
  terms into a few biological programs (clustered on their shared genes and ranked by significance),
  and ribosomal/mitochondrial genes are filtered from the query by default, so cell-type and pathway
  labels stay tissue-appropriate instead of drowning in a generic "translation" signal. Click any
  term or program to score its genes on the embedding, or send any **DE result's up and down
  genes** straight to enrichment, or run **GSEA** on the whole ranked list with its leading-edge
  genes. **TF and pathway activity** (CollecTRI, PROGENy) is scored per cell and on any DE result,
  and marker tables say how **specific** each marker is (tau, detection in the next-best group).
  **Upload your own gene-set collections**
  (`.gmt`, or a gene_set,gene CSV) to use alongside MSigDB, or without it.

> Trust by design: the *facts* about your data are computed deterministically and reproducibly; the
> *LLM only advises*, and every action it suggests is approved by you and recorded in provenance.

---

## Screenshots

### Unified View
![Unified View](docs/images/unified-view.png)
*One linked screen: a UMAP colored by cell type, a camera-linked cluster reference map, a summary
card, and a sortable markers table; recoloring, violins, and cluster highlighting all linked.*

### Differential expression (volcano)
![Differential expression volcano](docs/images/de-volcano.png)
*Lasso a region or click a population (here Monocytes, 5,199 cells), then compute one-vs-rest
differential expression over all genes as an interactive volcano plus a significant-gene table;
click a point to overlay that gene, and export the table to CSV.*

### Pathway enrichment: programs, not a wall of terms
![Enrichment Programs](docs/images/enrichment-programs.png)
*The same over-representation result two ways: a familiar ranked bar chart (left), and a **Programs**
view (right) that clusters the redundant terms on their shared genes into a few labeled programs,
with a similarity graph. Ribosomal and mitochondrial genes are filtered from the query by default,
so an ovary sample resolves to ovary cell types (stromal, granulosa, follicle) rather than a generic
"translation" signal. Click any term or program to score its genes on the embedding.*

### Joint embedding across datasets
![Joint embedding](docs/images/joint-embedding.png)
*The Kang et al. (2018) PBMCs imported as two datasets, control and IFN-β stimulated, then
integrated from the Compare tab. Before correction the interferon response splits every cell type by
condition (left); in the joint UMAP the conditions overlay while cell types stay apart (right). Each
joint cluster holds 42-58% of each condition. Between-groups DE of STIM vs CTRL within monocytes
then recovers the expected interferon-stimulated genes (CXCL10, ISG15, IFIT1-3, RSAD2, MX1).*

### Compare datasets
![Compare datasets](docs/images/compare-datasets.png)
*On the Composition tab, pick a second dataset and a shared categorical column (cell type / cluster)
to compare their composition side by side — grouped proportions plus a Δ table, with one click to
ask the co-pilot what the differences mean.*

### AI co-pilot
![AI co-pilot](docs/images/ai-copilot.png)
*Ask about your data and get a grounded, cited answer: here the cell types and NK-cell markers,
with a "via" route badge, expandable grounding sources, and suggested follow-ups. Citation chips
link to PubMed or jump to the cluster in the app.*

### Literature-grounded answers
![Co-pilot literature](docs/images/copilot-literature.png)
*Methods questions ("what does the literature say about batch integration?") route to the scRNA-seq
literature/tutorial corpus and come back with cited, reranked sources and suggested follow-ups,
while in-app facts stay grounded in your dataset.*

### Methods from provenance
![Write methods](docs/images/copilot-methods.png)
*One click turns the recorded provenance recipe into a methods-section paragraph, grounded strictly
in the steps, tools, and parameters that actually ran. Every answer shows which model produced it
with an "AI-generated, verify" note and a thumbs up/down.*

### AI-assisted Data Assessment
![Data Assessment](docs/images/data-assessment.png)
*QC distribution plots plus a preprocessing step list. "Get AI Suggestions" returns recommended
next steps with reasoning and parameters; one click to apply, you decide whether to run.*

### Proactive insight on open
![Insight banner](docs/images/insight-banner.png)
*When a dataset opens, a one-line "I notice…" banner names the most useful next step (chosen from the
preprocessing state, including QC anomalies) with a click-to-ask follow-up the co-pilot answers or runs.*

### History / provenance
![History](docs/images/history.png)
*Every recorded step as a timeline ("git for the h5ad"), with dependency-aware edit-and-re-run and
an exportable, replayable recipe.*

### Forgiving data import
![Data import](docs/images/data-import.png)
*Drop almost any format: 10x matrix/HDF5, h5ad, loom, CSV, Seurat `.rds`, or nf-core outputs;
reopen or manage previously loaded datasets.*

---

## Installation and usage

scView runs entirely in Docker, so there is no Python, Node, or R to install. **On Windows, follow
[Windows, step by step](#windows-step-by-step)**: no command line needed.

### Requirements

- **Docker:** Docker Desktop on Windows and macOS, Docker Engine on Linux, with **Docker Compose
  v2.24 or newer** (current Docker Desktop includes it). Podman works too: see
  [Using Podman instead of Docker](#using-podman-instead-of-docker).
- **RAM:** processing a dataset needs roughly **3.5 GB for 14,000 cells** (the Kang PBMC
  example) and grows with cells × genes. On Linux that is the computer's memory; on **Windows
  and macOS, Docker and Podman get only part of it** (on Windows half by default), so an 8 GB
  PC leaves about 4 GB, enough for ~10,000 cells. **16 GB is recommended**, and more for large
  datasets (100k+ cells), the Seurat `.rds` converter, or Harmony. On Windows you can give it
  more: see *A large dataset fails* under [Windows troubleshooting](#windows-troubleshooting).
  The start scripts also set a memory limit for scView (`SCVIEW_MEMORY_GB` in `.env`), so a
  dataset too big for the computer stops scView rather than freezing the machine; on Linux
  nothing else does. The sidebar shows the use against that limit.
- **Disk:** about 4 GB for the images; have **10 GB free** for the first start.
- **Internet on the first start**, to download the images and the MSigDB gene sets.
- A modern browser.

### Windows, step by step

You install Docker Desktop once, then start and stop scView by double-clicking. Allow about half
an hour the first time, most of it waiting for downloads.

1. **Make sure you can install software.** Docker Desktop needs administrator rights, so on a work
   or university PC you may need to ask IT to install it.
2. **Install [Docker Desktop](https://www.docker.com/products/docker-desktop/).** Keep the default
   **Use WSL 2** setting and restart the computer when asked.
3. **Open Docker Desktop** from the Start menu. On a PC that hasn't used WSL before, two windows can
   appear at once: a black `wsl.exe` window saying WSL must be updated, and a **WSL not installed**
   dialog.

   <img src="docs/images/windows/1-wsl-prompts.png" width="720" alt="The wsl.exe update prompt and Docker Desktop's WSL not installed dialog">

   - In the black window, press any key. It installs WSL and closes by itself.
   - If the **WSL not installed** dialog is still there, click **Quit**. Then right-click the
     **Start** button, choose **Terminal (Admin)**, and click **Yes**.

     <img src="docs/images/windows/2-terminal-admin.png" width="200" alt="Right-click menu of the Start button with Terminal (Admin) highlighted">

     In the window that opens, type this line and press Enter:
     ```
     wsl --install --no-distribution
     ```

     When it finishes, restart the computer and open Docker Desktop again. A "Welcome to WSL"
     window may also open; you can close it.
4. **Wait until Docker Desktop shows "Engine running"** in small green text at the bottom left of
   its window. The first start can take several minutes. You can skip signing in.

   <img src="docs/images/windows/3-engine-running.png" width="720" alt="Docker Desktop with Engine running highlighted at the bottom left">
5. **Download scView:** at the top of this GitHub page, click **Code → Download ZIP**. In your
   Downloads folder, right-click the ZIP, choose **Extract All**, and open the extracted
   `scView-main` folder. Running the files from inside the ZIP without extracting will not work.
6. **Double-click `start-windows.bat`** (it may show as `start-windows`, type *Windows Batch
   File*). If Windows shows a security warning, choose **Run**, or **More info → Run anyway**.
   A window opens that:
   - asks for an optional DeepInfra API key for the AI features. Paste it (right-click pastes)
     and press Enter, or just press Enter to skip. The key stays visible in the window, so don't
     share a screenshot of it. You can add or change it later: see
     [Optional: enable the AI features](#optional-enable-the-ai-features).

     <img src="docs/images/windows/4-key-prompt.png" width="720" alt="start-windows.bat asking for an optional DeepInfra API key">
   - asks how much memory scView may use, suggesting your free memory minus 3 GB. Press Enter
     to accept. A dataset that needs more then stops scView instead of slowing the whole
     computer; the sidebar shows how much of it is in use. Change it later in the `.env` file
     (`SCVIEW_MEMORY_GB`) and start scView again.
   - downloads and starts scView. **The first run downloads about 1 GB**, a few minutes on a
     typical connection; later starts take about a minute. Near the end the progress can sit
     still for several minutes while Docker unpacks the download: leave the window open. If a
     prebuilt part isn't available, it is built on your computer instead, which can take tens of
     minutes (a "must be built from source" warning means just that).
   - opens scView in your browser at **http://localhost:3000** when it says *scView is running*.
     You can then close the window: scView keeps running in Docker Desktop.

     <img src="docs/images/windows/5-running.png" width="600" alt="start-windows.bat after a successful start: scView is running at http://localhost:3000">

     <img src="docs/images/windows/6-scview-open.png" width="720" alt="scView open in the browser, ready to import data">
7. **Load some data:** see [First steps](#first-steps).

**To stop scView**, double-click `stop-windows.bat`. **To start it again later**, open Docker
Desktop and double-click `start-windows.bat`, or in Docker Desktop open **Containers**, press ▶
next to **scview**, and go to http://localhost:3000. Your datasets are stored inside Docker, not
in the scView folder, so stopping, restarting, and [updating](#updating) all keep them.

### Windows troubleshooting

| What you see | What to do |
| --- | --- |
| `start-windows.bat` says Docker Desktop is not installed, but you installed it | Restart the computer so Windows finds Docker's commands. |
| Docker Desktop says virtualization is not enabled, or shows a WSL error | Virtualization has to be switched on in the PC's BIOS/UEFI settings (called Intel VT-x, or AMD-V / SVM). Then run `wsl --update` in PowerShell and restart. On a managed PC, ask IT. |
| "Docker Desktop did not start" | Open Docker Desktop yourself, wait for **Engine running**, and run `start-windows.bat` again. |
| Docker Desktop keeps saying WSL is not installed | Follow step 3 above: in an administrator Terminal run `wsl --install --no-distribution`, then restart. |
| The window says a container "is unhealthy" or "failed to start" | scView took longer than usual to start. Run `start-windows.bat` again. |
| The download seems stuck near the end | Docker is unpacking what it downloaded, which can take several minutes. Leave the window open. |
| "port is already allocated" | Another program is using port 3000, 8080, or 8001. Close it or restart the computer, then try again. |
| A large dataset fails, the app becomes very slow, or processing ends in "network error" | Docker and Podman on Windows can use only half of the computer's memory by default, and running out stops the backend (it restarts by itself; run the processing again). To give it more, see below. |
| Gene sets or pathway enrichment are empty | On the first start scView downloads the MSigDB gene sets (~45 MB) in the background. Wait a minute and reload the page. This needs internet access to `data.broadinstitute.org`; if the download failed, it is retried on the next start. |
| Something else | Copy the last lines of the window's text into an [issue](https://github.com/thirtysix/scView/issues). |

To give Docker or Podman more memory, create a file named `.wslconfig` in your user folder
(`C:\Users\<your name>`) containing these two lines, adjusting the number to leave a few GB for
Windows itself:
```ini
[wsl2]
memory=12GB
```
Then run `wsl --shutdown` in PowerShell and reopen Docker Desktop (or Podman Desktop).

### macOS and Linux

1. **Install Docker.**
   - **macOS:** install and open **[Docker Desktop](https://www.docker.com/products/docker-desktop/)**.
   - **Linux:** install **Docker Engine** plus the Compose plugin:
     ```bash
     # Ubuntu/Debian
     sudo apt install docker.io docker-compose-v2
     # Fedora/RHEL
     sudo dnf install docker docker-compose-plugin
     # Arch
     sudo pacman -S docker docker-compose
     # then enable the daemon and allow your user to run Docker:
     sudo systemctl enable --now docker
     sudo usermod -aG docker "$USER"     # log out/in afterward
     ```
     If `docker compose version` reports a version older than 2.24 (older distribution
     releases), install from [Docker's own repository](https://docs.docker.com/engine/install/)
     instead.

   Confirm Docker is ready:
   ```bash
   docker --version && docker compose version && docker info
   ```
2. **Get the code**, with Git or via **Code → Download ZIP** on this page:
   ```bash
   git clone https://github.com/thirtysix/scView.git
   cd scView
   ```
3. **Start scView** with the guided script:
   ```bash
   ./start.sh --prod           # recommended: prebuilt images  -> http://localhost:3000
   ./start.sh --prod --build   # same, built from source
   ./start.sh                  # development stack, hot-reload -> http://localhost:5173
   ./start.sh --stop    # stop all services (datasets are kept)
   ./start.sh --clean   # remove containers, images AND all uploaded datasets (asks first)
   ```
   `start.sh` checks prerequisites, creates `.env` (asking for an optional API key and how much
   memory scView may use: free memory minus 3 GB is suggested, stored as `SCVIEW_MEMORY_GB`), downloads
   the prebuilt images (or builds them: the development stack and `--build` always do, and the
   first build can take tens of minutes), waits for health checks, and opens the app.

### Other ways to start

On any platform, Compose works directly. A `.env` file is optional; copy `.env.example` to `.env`
to change settings.
```bash
docker compose up -d                                   # prod, prebuilt images -> http://localhost:3000
docker compose up -d --build                           # prod, built from source
docker compose -f docker-compose.dev.yml up --build    # dev                   -> http://localhost:5173
docker compose down                                    # stop (datasets are kept)
```
The production images are published to GitHub's container registry for each release, for both
Intel/AMD and ARM machines: `ghcr.io/thirtysix/scview-backend`, `scview-frontend` and
`scview-converter`. `docker-compose.yml` pins them to the release version and builds any image
that isn't published; set `SCVIEW_VERSION` in `.env` to use another tag.
Or with `make`:
```bash
make up      # prod stack -> http://localhost:3000
make dev     # dev stack  -> http://localhost:5173
make down    # stop
```

### Using Podman instead of Docker

The launchers use Podman when Docker isn't running, so with Podman installed the steps above are
the same: double-click `start-windows.bat`, or run `./start.sh --prod`.

- **Windows and macOS:** install [Podman Desktop](https://podman-desktop.io/) and let it set up
  Podman **and Compose** when it asks. The launcher starts the Podman machine (or creates it the
  first time). If it says Compose is missing, open Podman Desktop, then **Settings → Resources →
  Compose → Setup**.
- **Linux:** install `podman` plus a compose tool that can read scView's compose files: Docker
  Compose v2.24 or newer, or **podman-compose 1.3 or newer** (`pip install --user
  'podman-compose>=1.3'`). The podman-compose in Ubuntu 24.04 (1.0.6) is too old, and so is a
  `docker-compose` 1.x, which `podman compose` would otherwise pick first; `start.sh` chooses a
  tool that works and tells you which.
- Set `SCVIEW_ENGINE=podman` (or `docker`) to choose when both are installed. To run Compose by
  hand, export the `PODMAN_COMPOSE_PROVIDER` line `start.sh` prints, then use `podman compose`
  as `docker compose` above.

Processing runs at much the same speed: about 7% slower under rootless Podman than under Docker
on the same Linux laptop.

### Once it's running

| Service | URL |
| --- | --- |
| **App** (prod / dev) | http://localhost:3000 , http://localhost:5173 |
| **Backend API plus interactive docs** | http://localhost:8080 , http://localhost:8080/docs |
| **R converter** (Seurat `.rds` to h5ad) | http://localhost:8001 |

> **Running on localhost is safe by default.** scView assumes a single trusted user and ships
> unauthenticated. **Do not expose it to the internet as-is** — every endpoint (AI co-pilot + compute)
> is open, so anyone who can reach the port spends your LLM budget and CPU. Before exposing it, read
> [`SECURITY.md`](SECURITY.md): set `DEPLOYMENT_MODE=public` (enables input hardening + a startup
> self-check), set an `ACCESS_TOKEN`, and put real auth + rate limiting in front.

### First steps
1. Open the app and use **Add Data** (the **Data** tab).
2. Drop in a dataset: `.h5ad`, a 10x matrix (MEX or HDF5), `.loom`, `.zarr`, a dense `.csv`, a
   Seurat `.rds`, an nf-core/scrnaseq output, or a Visium, Visium HD or Xenium output folder.
   *(No data handy? Download 10x Genomics' 1k PBMC
   sample,
   [`pbmc_1k_v3_filtered_feature_bc_matrix.h5`](https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_1k_v3/pbmc_1k_v3_filtered_feature_bc_matrix.h5)
   (5 MB), and drop it in as it is.)*
3. Open **Data Assessment** for QC plots plus AI-suggested next steps, then explore in **Unified
   View** and ask the **AI Co-pilot**.

Pathway enrichment and gene-set scoring use the
[MSigDB](https://www.gsea-msigdb.org/gsea/msigdb/) collections. scView does not ship them: on the
first start the backend downloads them (~45 MB) from the Broad Institute in the background, and
they are subject to [MSigDB's terms](https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp).
Set `MSIGDB_AUTO_DOWNLOAD=false` in `.env` to skip the download.

The annotation cross-check's marker database check and the offline marker-score annotator use
three cell-type marker databases, which scView does not ship either: the first time you use them,
the backend downloads them (~73 MB) from the databases' own sites into the data volume:
[PanglaoDB](https://panglaodb.se/) (Franzén et al. 2019,
[doi:10.1093/database/baz046](https://doi.org/10.1093/database/baz046)),
[CellMarker 3.0](https://bio-bigdata.hrbmu.edu.cn/CellMarker/) (2026-07-22 release, unpublished; until
its paper appears, cite CellMarker 2.0: Hu et al. 2023,
[doi:10.1093/nar/gkac947](https://doi.org/10.1093/nar/gkac947)) and
[ACT](http://xteam.xbio.top/ACT/) (Quan et al. 2023,
[doi:10.1186/s13073-023-01249-5](https://doi.org/10.1186/s13073-023-01249-5)). If CellMarker 3.0
cannot be downloaded or is not the release scView checks for,
[CellMarker 2.0](http://117.50.127.228/CellMarker/) (10 MB) is used instead. None of them states
a licence for the data, so check the reuse terms with the providers for your purpose. Set
`MARKER_DB_AUTO_DOWNLOAD=false` in `.env` to skip the download (the annotator then falls back to
its built-in marker sets).

### Optional: enable the AI features
Add a [DeepInfra](https://deepinfra.com/dash/api_keys) API key. The start scripts ask for one on
the first run; to add or change it later, open the `.env` file in the scView folder in a text
editor (on Windows: right-click → **Open with** → **Notepad**), set this line, save, and start
scView again:
```bash
DEEPINFRA_API_KEY=your-key-here
```
Without a key the assistant degrades gracefully to deterministic, rule-based guidance. The RAG
co-pilot's literature/tutorial corpora additionally require a Postgres/pgvector connection string
(`RAG_DATABASE_URL`); see [`docs/AI_ASSISTANT.md`](docs/AI_ASSISTANT.md).

The AI features send the language model your questions and summaries of your dataset (cluster
sizes, marker gene lists, QC numbers, column names), never the expression matrix. To use another
OpenAI-compatible provider instead of DeepInfra, for example
[Privatemode](https://www.privatemode.ai) (models run in confidential-computing enclaves, reached
through Edgeless's `privatemode-proxy`), set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_CHAT_MODEL`;
literature search then turns off, because its embeddings run on DeepInfra. A compose example for
the proxy is in [`docs/AI_ASSISTANT.md`](docs/AI_ASSISTANT.md#1f-the-language-model-provider).

AI cell-type annotation is benchmarked on the default model. With DeepSeek-V4-Pro as the annotator,
some doublet clusters come back as "Doublet" or "Low-quality cells" instead of naming both cell
types; check doublet-like clusters by hand if you use it.

### Use scView from your AI agent (MCP)
scView's backend serves an [MCP](https://modelcontextprotocol.io) server at `/mcp`, so an agent
such as Claude Code can open datasets, run the processing and do the statistics with the same
code the browser uses (its results also show in the open UI). With scView running, in Claude Code:
```bash
claude mcp add --transport http scview http://127.0.0.1:8080/mcp
```
If you set `ACCESS_TOKEN` in `.env`, pass it as a header:
```bash
claude mcp add --transport http scview http://127.0.0.1:8080/mcp --header "Authorization: Bearer <your-token>"
```
**Claude Desktop** starts MCP servers from its config file as local programs rather than calling
an HTTP address, so it reaches scView through the [`mcp-remote`](https://www.npmjs.com/package/mcp-remote)
bridge (needs Node.js). In `claude_desktop_config.json` (not tested by us; add
`"--header", "Authorization: Bearer <your-token>"` to `args` when a token is set):
```json
{
  "mcpServers": {
    "scview": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "http://127.0.0.1:8080/mcp", "--transport", "http-only"]
    }
  }
}
```
The tools: `list_datasets`, `get_dataset`, `describe_column`, `crosstab`, `memory_status`,
`search_public_datasets`, `check_public_dataset` (memory before download) and `import_public_dataset` (CELLxGENE Discover), `assess_dataset`,
`qc_filter_preview`, `sex_check`, `preflight`, `run_pipeline`, `get_recipe`, `get_replay_script`, `get_markers`,
`annotate_celltypist`, `set_labels` (label the cells a filter selects), `subcluster`,
`differential_expression` (cell-level or donor-aware pseudobulk), `compare_de_results`,
`per_donor_expression`,
`composition_test`, `milo`, `expression_by_group`, `enrichment` (ORA or GSEA), `score_gene_set`,
`coexpression`, `rename_category`, `cnv` / `get_cnv` (copy number), the `count_split_check`, `merge_check` and
`variable_gene_check` cluster checks, `deconvolution` / `deconvolution_check` / `get_deconvolution` (bulk),
`list_results`, `get_result`, `plot` (a PNG; tissue sections side by side or one at a time), and
`job_status` / `cancel_job` for the long runs. For spatial data: `spatial_autocorr` / `get_spatial_autocorr`
(Moran's I), `spatial_domains`, `nhood_enrichment`, `cooccurrence` / `get_cooccurrence`, `spatial_niches`,
`spot_composition_reference` and `spot_composition`; `joint_embedding_plan` and `joint_embedding` pool
datasets (one file per slide) into one.
No tool deletes anything. The server runs in a container and cannot read files on your computer:
upload a file in the UI, or with
`curl -F "file=@/path/to/data.h5ad" http://127.0.0.1:8080/api/v1/datasets/upload`.
The MCP server is on by default and off in public mode (`MCP_ENABLED` in `.env`). It answers
requests addressed to `localhost` / `127.0.0.1` and refuses web pages from other sites, unless
`MCP_ALLOWED_ORIGINS` names another address (e.g. `http://192.168.1.5:8080`).

### Updating
The bottom of the sidebar shows the version you run. When a newer release is out, click
**x.y.z available** there for these steps with a direct download of the new ZIP (the backend
asks GitHub once a day; set `UPDATE_CHECK=false` in `.env` to turn that off).

- **Downloaded ZIP:** download and extract the new ZIP, copy your `.env` file across from the old
  folder if you set an API key, and start scView from the new folder as before. The version
  scView runs comes from the ZIP, so starting the old folder again keeps the old version. If you
  added a `SCVIEW_VERSION` line to `.env`, remove it, or it keeps that version.
- **Git:** run `git pull`, then start scView as before.

Your datasets live in a Docker volume (`scview_dataset_data`), not in the scView folder, so they
carry over. Only `./start.sh --clean`, `make clean`, or deleting that volume in Docker Desktop
removes them.

---

## Architecture

Three Docker services:

- **backend**: FastAPI (`backend/src/scview`): AnnData I/O with lazy loading plus LRU cache, an
  on-demand analysis pipeline (scanpy / harmonypy / gseapy / Scrublet), the AI assessor plus advisor
  plus RAG co-pilot, and Apache Arrow IPC serialization.
- **frontend**: React 18 plus Vite plus TypeScript plus deck.gl, with Web Workers for Arrow decoding.
- **converter**: an R service (sceasy) that converts Seurat `.rds` to h5ad.

More detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) ,
AI assistant design: [`docs/AI_ASSISTANT.md`](docs/AI_ASSISTANT.md).

## Development

```bash
make test          # backend test suite (pytest)
ruff check backend/src
( cd frontend && npm run build )   # strict type-check plus production build
```

## Status

Under active development, with frequent releases: see [`CHANGELOG.md`](CHANGELOG.md)
for what changed in each version and [GitHub releases](https://github.com/thirtysix/scView/releases)
for downloads. Methods checked against a reference tool are listed in
[`docs/validation/`](docs/validation/).

## License

Released under the **[MIT License](LICENSE)**, (c) 2026 Harlan Barker.

Parts of the code follow other projects' source; their licence notices are in [NOTICE](NOTICE).
