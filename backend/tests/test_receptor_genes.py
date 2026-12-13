"""Immune receptor V/D/J genes left out of the variable genes (QA round 13: B cells split by V gene)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc

from scview.core import provenance, receptor_genes as rg
from scview.core.cellxgene_export import SYMBOL_COLUMNS
from scview.core.pipeline import PipelineParams, _record_pipeline_step, _run_hvg

SEGMENTS = ["IGHV3-23", "IGHV1OR15-1", "IGKV1D-13", "IGHVII-1-1", "IGLV2-14", "IGHD3-10", "IGHJ4",
            "IGKJ1", "IGLJ2", "TRAV1-2", "TRBV20-1", "TRGV9", "TRDV2", "TRBD1", "TRDD3", "TRAJ33",
            "TRBJ2-7", "TRDJ1", "TRGJP1", "Ighv1-72", "Igkv3-2", "Iglv1", "Ighd1-1", "Ighj2",
            "Trbv13-2", "Trav14d-1", "Trdv4", "Trgv2"]
CONSTANT = ["IGHM", "IGHD", "IGHG1", "IGHG4", "IGHA1", "IGHA2", "IGHE", "IGKC", "IGLC2", "IGLC7",
            "TRAC", "TRBC1", "TRBC2", "TRDC", "TRGC1", "Ighm", "Ighd", "Ighg2c", "Ighg2b", "Igha",
            "Igkc", "Iglc1", "Trac", "Trbc2", "Trgc4"]
NEITHER = ["IGLL5", "IGLL1", "IGHMBP2", "TRDN", "TRDMT1", "IGLON5", "JCHAIN", "TRAT1", "TRAF1",
           "CD79A", "MS4A1", "IGF1", "IGFBP7", "TRBV", "Tgfb1", "IGHEP1"]


def _var(names):
    return pd.DataFrame(index=names)


def test_segment_genes_match_and_constant_genes_and_others_do_not():
    names = SEGMENTS + CONSTANT + NEITHER
    got = rg.receptor_gene_names([_var(names)], rg.VDJ)
    # "TRBV" alone (no suffix) counts too: a V prefix with any suffix is the rule
    assert got == set(SEGMENTS) | {"TRBV"}
    assert all(rg.is_segment(g) for g in SEGMENTS)
    assert not any(rg.is_segment(g) for g in CONSTANT)


def test_vdj_constant_adds_the_constant_genes_only():
    names = SEGMENTS + CONSTANT + NEITHER
    got = rg.receptor_gene_names([_var(names)], rg.VDJ_CONSTANT)
    assert got == set(SEGMENTS) | set(CONSTANT) | {"TRBV"}
    assert rg.receptor_gene_names([_var(names)], rg.OFF) == set()


def test_ensembl_id_names_are_matched_by_their_symbol_column():
    var = pd.DataFrame({"feature_name": ["IGHV3-23", "IGKC", "CD79A"]},
                       index=["ENSG00000211949", "ENSG00000211592", "ENSG00000105369"])
    assert rg.receptor_gene_names([var], rg.VDJ) == {"ENSG00000211949"}
    assert rg.receptor_gene_names([var], rg.VDJ_CONSTANT) == {"ENSG00000211949", "ENSG00000211592"}
    # symbols in raw.var only (var cut to the variable genes) are read too
    raw = var.copy()
    assert rg.receptor_gene_names([pd.DataFrame(index=var.index), raw], rg.VDJ) == {"ENSG00000211949"}


def test_symbol_columns_are_cellxgene_exports():
    # The replayed copy must list the same columns the app reads symbols from.
    assert rg.RECEPTOR_SYMBOL_COLUMNS == SYMBOL_COLUMNS


@pytest.mark.parametrize("value,mode", [(None, "vdj"), (True, "vdj"), (False, "off"), ("OFF", "off"),
                                        (" vdj_constant ", "vdj_constant")])
def test_check_mode(value, mode):
    assert rg.check_mode(value) == mode


def test_check_mode_names_the_choices():
    with pytest.raises(rg.ReceptorModeError, match="off, vdj, vdj_constant"):
        rg.check_mode("v_only")


def test_a_record_without_the_rule_reads_as_off():
    # Runs recorded before 1.01 chose among every gene.
    assert rg.recorded_mode({"hvg_flavor": "seurat", "n_top_genes": 2000}) == "off"
    assert rg.recorded_mode(None) == "off"
    assert rg.recorded_mode({"hvg_exclude_receptor": "vdj"}) == "vdj"


# ---------------------------------------------------------------------------
# The variable-gene step


def _bcells(n: int = 400, g: int = 120, seed: int = 0) -> ad.AnnData:
    """Counts where 8 V genes and IGKC are on in about 15% of the cells each (as a clone's receptor
    is) over genes of spread-out means: the V genes are among the most variable."""
    rng = np.random.default_rng(seed)
    v = ["IGHV3-23", "IGHV1-69", "IGKV3-15", "IGKV1-5", "IGLV2-14", "TRBV20-1", "IGHV4-34", "IGLV3-21"]
    names = v + ["IGKC", "IGHM"] + [f"G{i}" for i in range(g - len(v) - 2)]
    lam = np.exp(rng.uniform(np.log(0.2), np.log(10), size=g))
    counts = rng.poisson(lam, size=(n, g)).astype(np.float32)
    for j in range(len(v) + 1):
        on = rng.random(n) < 0.15
        counts[:, j] = rng.poisson(0.3, size=n)
        counts[on, j] += rng.poisson(5 + 5 * j, size=int(on.sum()))
    a = ad.AnnData(counts.copy())
    a.var_names, a.obs_names = names, [f"c{i}" for i in range(n)]
    a.obs["batch"] = np.where(np.arange(n) % 2 == 0, "A", "B")
    a.layers["counts"] = counts
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    return a


V8 = {"IGHV3-23", "IGHV1-69", "IGKV3-15", "IGKV1-5", "IGLV2-14", "TRBV20-1", "IGHV4-34", "IGLV3-21"}


@pytest.mark.parametrize("flavor,norm", [("seurat", "log"), ("cell_ranger", "log"), ("seurat_v3", "log"),
                                         ("seurat", "pearson_residuals")])
@pytest.mark.parametrize("batch", ["", "batch"])
def test_every_flavour_leaves_the_v_genes_out_and_keeps_the_rest(flavor, norm, batch):
    def run(mode):
        a = _bcells()
        ret = _run_hvg(a, PipelineParams(n_top_genes=30, hvg_flavor=flavor, normalization_method=norm,
                                         hvg_batch_key=batch, hvg_exclude_receptor=mode))
        return a, ret

    off, ret_off = run("off")
    on, ret_on = run("vdj")
    hv_off = off.var["highly_variable"].to_numpy(dtype=bool)
    hv_on = on.var["highly_variable"].to_numpy(dtype=bool)
    chosen_v = set(off.var_names[hv_off]) & V8
    assert chosen_v  # the fixture's V genes are variable with the rule off
    assert not set(on.var_names[hv_on]) & V8
    # every other gene as the run with the rule off (left out after the flavour chose)
    other = ~off.var_names.isin(sorted(V8))
    assert np.array_equal(hv_off[other], hv_on[other])
    assert ret_on["hvg_exclude_receptor"] == "vdj"
    assert ret_on["n_receptor_genes_left_out"] == len(chosen_v)
    assert set(ret_on["receptor_genes_left_out"]) == chosen_v
    assert ret_on["n_variable_genes"] == int(hv_on.sum()) == int(hv_off.sum()) - len(chosen_v)
    assert ret_off["hvg_exclude_receptor"] == "off"
    assert ret_off["receptor_genes_variable"] == len(chosen_v)


def test_default_run_leaves_v_genes_out_and_vdj_constant_takes_igkc_too():
    a = _bcells()
    _run_hvg(a, PipelineParams(n_top_genes=30))
    assert not set(a.var_names[a.var["highly_variable"].to_numpy(dtype=bool)]) & V8
    assert "IGKC" in set(a.var_names[a.var["highly_variable"].to_numpy(dtype=bool)])
    b = _bcells()
    ret = _run_hvg(b, PipelineParams(n_top_genes=30, hvg_exclude_receptor="vdj_constant"))
    assert "IGKC" in ret["receptor_genes_left_out"]
    assert not {"IGKC"} & set(b.var_names[b.var["highly_variable"].to_numpy(dtype=bool)])


def test_the_rule_is_recorded_in_provenance_with_the_genes():
    a = _bcells()
    params = PipelineParams(n_top_genes=30)
    ret = _run_hvg(a, params)
    _record_pipeline_step(a, "highly_variable_genes", params, ret)
    p = provenance.read_provenance(a)["history"][-1]["params"]
    assert p["hvg_exclude_receptor"] == "vdj"
    assert p["n_receptor_genes_left_out"] == len(p["receptor_genes_left_out"]) > 0
    text = rg.step_text(p)
    assert text.startswith("Immune receptor V, D and J genes left out of the variable genes: ")
    assert "variable genes kept" in text


def test_all_genes_panel_is_not_touched():
    a = _bcells()
    ret = _run_hvg(a, PipelineParams(hvg_all_genes=True))
    assert bool(a.var["highly_variable"].all()) and "hvg_exclude_receptor" not in ret


def test_off_with_v_genes_chosen_is_a_run_caution():
    from scview.core.pipeline import PipelineResult, _note_caution

    a = _bcells()
    ret = _run_hvg(a, PipelineParams(n_top_genes=30, hvg_exclude_receptor="off"))
    result = PipelineResult()
    _note_caution(result, "highly_variable_genes", ret)
    assert "among the variable genes" in result.cautions["highly_variable_genes"]
    quiet = PipelineResult()
    _note_caution(quiet, "highly_variable_genes", _run_hvg(_bcells(), PipelineParams(n_top_genes=30)))
    assert "highly_variable_genes" not in quiet.cautions


def test_step_text_for_old_and_empty_records():
    assert rg.step_text({"hvg_flavor": "seurat"}) == ""
    assert "none was chosen" in rg.step_text({"hvg_exclude_receptor": "vdj", "n_receptor_genes_left_out": 0})
    assert "none was among" in rg.step_text({"hvg_exclude_receptor": "off", "receptor_genes_variable": 0})


def test_run_route_refuses_an_unknown_mode():
    from fastapi import HTTPException

    from scview.api.v1.assessment import _run_params

    assert _run_params({"hvg_exclude_receptor": False}).hvg_exclude_receptor == "off"
    assert _run_params({}).hvg_exclude_receptor == "vdj"
    with pytest.raises(HTTPException) as e:
        _run_params({"hvg_exclude_receptor": "maybe"})
    assert e.value.status_code == 422


def test_mcp_run_pipeline_describes_the_rule():
    from scview.mcp import params as mcp_params

    field = mcp_params.PipelineParamsInput.model_fields["hvg_exclude_receptor"]
    assert "V, D and J" in field.description and "vdj_constant" in field.description
    assert "Default: 'vdj'" in field.description
