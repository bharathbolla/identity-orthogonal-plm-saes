#!/usr/bin/env python3
"""
Paper 2 — Experiment P0: Zero-Training Go/No-Go Feasibility Gate (~10-15 min on GTX 1080 8GB).

Implements all three Hostile Red-Team Gates across 10 strictly non-homologous ProteinGym v1.3
folds (GB1 capped at 1/10 weight!) + 3 length-matched random gibberish sequences, on BOTH
ESM-2 35M (L6) and ESM-2 150M (L15), plus a dense depth trajectory check on 150M (L15 / L23 / L27):

  - Gate A: Build exact orthonormal P_AA (rank 19) and full nuisance subspace
            P_nuis = span(P_AA[i], P_AA[i-2..i+2], P_pos_len) across all 150 Swiss-Prot proteins.
  - Gate B: Measure conditional causal interaction Delta_ctx = Rec(dh) - Rec(P_nuis dh)
            (capturing downstream nonlinear coupling!) + off-site 3D contact patching
            (|j-m| >= 6, d_Cb < 8A from AlphaFold2 PDBs) + 150M depth sweep (L15/L23/L27).
  - Gate C: Filter existing 5-seed Matryoshka/TopK SAE latents to ||P_nuis w_dec||^2 < 0.25,
            measure 10-fold cross-protein Jaccard vs. gibberish Jaccard, and benchmark
            nuisance-orthogonal Top-24 SAE vs. rank-24 residual PCA when coupled with P_nuis dh!

Outputs:
  Paper2_Beyond_Alphabet_Contextual_PLM_SAEs/results/p0_go_nogo_summary.json
  Paper2_Beyond_Alphabet_Contextual_PLM_SAEs/results/p0_per_fold_metrics.csv
"""
from __future__ import annotations

import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, EsmForMaskedLM

ROOT = Path(r"H:\Projects\Research\Mech Interpretabil;ity of Biological FM\Papers and Submissions\BICOB-2027")
P1_SCRIPTS = ROOT / "BICOB_2027_Final_Experiments" / "scripts"
sys.path.insert(0, str(P1_SCRIPTS))
import exp_round2_reviewer_repairs as r2

P2_ROOT = ROOT / "Paper2_Beyond_Alphabet_Contextual_PLM_SAEs"
P2_RES = P2_ROOT / "results"
P2_RES.mkdir(parents=True, exist_ok=True)

PG_DMS_ZIP = Path(
    r"H:\Projects\Research\Mech Interpretabil;ity of Biological FM\Gemini Notebooks\Stage-1\Stage-2 Results\Stag-2 Fixed\stage2b_complete_20261029_165352\Stage-2B Ablation Results\cache\DMS_ProteinGym_substitutions.zip"
)
PG_AF2_ZIP = Path(
    r"H:\Projects\Research\Mech Interpretabil;ity of Biological FM\Gemini Notebooks\Stage-1\Stage-2 Results\Stag-2 Fixed\stage2b_complete_20261029_165352\Stage-2B Ablation Results\cache\ProteinGym_AF2_structures.zip"
)

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {a: i for i, a in enumerate(AA_LIST)}

# 10 strictly distinct, non-homologous folds (1 assay per UniProt; GB1 = 10% weight max)
TEN_FOLDS = [
    ("SPG1_STRSG_Olson_2014", "GB1_alpha_beta"),
    ("BLAT_ECOLX_Firnberg_2014", "TEM1_hydrolase"),
    ("GFP_AEQVI_Sarkisyan_2016", "GFP_beta_barrel"),
    ("CALM1_HUMAN_Weile_2017", "CALM1_all_alpha_EF"),
    ("CASP3_HUMAN_Roychowdhury_2020", "CASP3_protease"),
    ("DYR_ECOLI_Nguyen_2023", "DHFR_Rossmann"),
    ("CCDB_ECOLI_Tripathi_2016", "CCDB_SH3_beta"),
    ("ESTA_BACSU_Nutschel_2020", "ESTA_lipase"),
    ("GRB2_HUMAN_Faure_2021", "GRB2_SH2_SH3"),
    ("IF1_ECOLI_Kelsic_2016", "IF1_OB_fold"),
]


def load_pg_folds(n_disc: int = 20, n_eval: int = 20, seed: int = 2027) -> Dict[str, dict]:
    """Load WT sequence, strictly disjoint single-mutant discovery/eval sets, and AF2 3D C-beta coords."""
    rng = np.random.default_rng(seed)
    z_ref = zipfile.ZipFile(r2.STAGE2B_ZIP)
    ref_df = pd.read_csv(z_ref.open("Stage-2B Ablation Results/cache/DMS_substitutions_reference.csv"))
    ref_map = {row["DMS_id"]: row for _, row in ref_df.iterrows()}

    z_dms = zipfile.ZipFile(PG_DMS_ZIP)
    dms_names = {Path(n).name: n for n in z_dms.namelist() if n.endswith(".csv")}
    z_af2 = zipfile.ZipFile(PG_AF2_ZIP)
    af2_names = {Path(n).name: n for n in z_af2.namelist() if n.endswith(".pdb")}

    folds = {}
    for dms_id, short_label in TEN_FOLDS:
        row = ref_map[dms_id]
        wt_seq = str(row["target_seq"]).strip()
        fname = str(row["DMS_filename"])
        z_entry = dms_names.get(fname)
        if z_entry is None:
            raise FileNotFoundError(f"Missing {fname} in {PG_DMS_ZIP}")
        df = pd.read_csv(z_dms.open(z_entry))
        # Filter strictly single-substitution mutants matching WT sequence
        singles = df[~df["mutant"].astype(str).str.contains(":", na=False)].copy()
        valid = []
        for _, mrow in singles.iterrows():
            mstr = str(mrow["mutant"]).strip()
            if len(mstr) < 3:
                continue
            wt_aa, mut_aa = mstr[0], mstr[-1]
            try:
                pos1 = int(mstr[1:-1])
            except ValueError:
                continue
            pos0 = pos1 - 1
            if 0 <= pos0 < len(wt_seq) and wt_seq[pos0] == wt_aa and mut_aa in AA_TO_IDX and mut_aa != wt_aa:
                mseq = wt_seq[:pos0] + mut_aa + wt_seq[pos0 + 1 :]
                valid.append((mstr, pos0, wt_aa, mut_aa, mseq, float(mrow["DMS_score"])))
        if len(valid) < n_disc + n_eval:
            raise RuntimeError(f"Fold {dms_id} only has {len(valid)} valid singles!")
        idx = rng.choice(len(valid), size=n_disc + n_eval, replace=False)
        chosen = [valid[i] for i in idx]
        disc = chosen[:n_disc]
        ev = chosen[n_disc:]

        # Parse C-beta (or C-alpha for Gly) 3D coordinates from ProteinGym AF2 PDB if available
        pdb_file = str(row.get("pdb_file", "")).strip()
        cb_coords = None
        if pdb_file and pdb_file in af2_names:
            raw_pdb = z_af2.read(af2_names[pdb_file]).decode("utf-8", errors="ignore")
            coords_cb = {}
            coords_ca = {}
            for ln in raw_pdb.splitlines():
                if not ln.startswith("ATOM  "):
                    continue
                atom = ln[12:16].strip()
                resseq = int(ln[22:26].strip()) - 1
                xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float32)
                if atom == "CB":
                    coords_cb[resseq] = xyz
                elif atom == "CA":
                    coords_ca[resseq] = xyz
            arr = np.full((len(wt_seq), 3), np.nan, dtype=np.float32)
            for p0 in range(len(wt_seq)):
                if p0 in coords_cb:
                    arr[p0] = coords_cb[p0]
                elif p0 in coords_ca:
                    arr[p0] = coords_ca[p0]
            if np.isfinite(arr[:, 0]).mean() > 0.8:
                cb_coords = arr

        folds[dms_id] = {
            "short": short_label,
            "wt_seq": wt_seq,
            "seq_len": len(wt_seq),
            "disc": disc,
            "eval": ev,
            "cb_coords": cb_coords,
        }

    # Add 3 length-matched random non-folding gibberish sequences
    for g_idx, g_len in enumerate([72, 159, 238]):
        g_seq = "".join(rng.choice(AA_LIST, size=g_len))
        g_muts = []
        used = set()
        while len(g_muts) < n_disc + n_eval:
            p0 = int(rng.integers(0, g_len))
            wt_aa = g_seq[p0]
            mut_aa = str(rng.choice([a for a in AA_LIST if a != wt_aa]))
            key = (p0, mut_aa)
            if key in used:
                continue
            used.add(key)
            mseq = g_seq[:p0] + mut_aa + g_seq[p0 + 1 :]
            g_muts.append((f"{wt_aa}{p0+1}{mut_aa}", p0, wt_aa, mut_aa, mseq, 0.0))
        folds[f"GIBBERISH_{g_len}"] = {
            "short": f"Gibberish_{g_len}",
            "wt_seq": g_seq,
            "seq_len": g_len,
            "disc": g_muts[:n_disc],
            "eval": g_muts[n_disc:],
            "cb_coords": None,
            "is_gibberish": True,
        }
    return folds


def build_nuisance_projectors(
    H_sp: np.ndarray, meta: List[Tuple[int, int, int, str, str, str, str, str]]
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Build exact orthonormal bases Q_AA (rank 19) and Q_nuis (rank ~105):
      - Q_AA: centered single-AA mean subspace at center position i
      - Q_nuis: column-space of linear Ridge/OLS regression predicting centered H_sp from
                one-hot AA[i], AA[i-1], AA[i+1], AA[i-2], AA[i+2], fractional position,
                N/C-terminal indicators (<=8 aa), and log(seq_len).
    Returns orthonormal matrices Q_AA [d, r1] and Q_nuis [d, r2] plus variance-explained diagnostics.
    """
    N, d = H_sp.shape
    H_c = H_sp - H_sp.mean(axis=0, keepdims=True)

    # 1. Exact rank-19 P_AA basis
    aa_means = np.zeros((20, d), dtype=np.float64)
    aa_idx = np.array([AA_TO_IDX.get(m[3], -1) for m in meta])
    for a in range(20):
        mask = aa_idx == a
        if mask.any():
            aa_means[a] = H_c[mask].mean(axis=0)
    U_aa, S_aa, Vt_aa = np.linalg.svd(aa_means - aa_means.mean(axis=0, keepdims=True), full_matrices=False)
    Q_aa = Vt_aa[:19].T.astype(np.float32)  # [d, 19]

    # 2. Full nuisance design matrix X_nuis: center AA (20) + 4 flanking positions (4*21) + 6 pos/len features
    # Total ~110 features -> OLS fitted predictions Y_hat = X (X^T X + eps I)^-1 X^T H_c -> SVD for exact orthonormal Q_nuis!
    feats = np.zeros((N, 20 + 4 * 21 + 6), dtype=np.float64)
    for row_i, (_pi, pos0, L, aa0, am2, am1, ap1, ap2) in enumerate(meta):
        if aa0 in AA_TO_IDX:
            feats[row_i, AA_TO_IDX[aa0]] = 1.0
        for slot, ch in enumerate((am2, am1, ap1, ap2)):
            base = 20 + slot * 21
            if ch in AA_TO_IDX:
                feats[row_i, base + AA_TO_IDX[ch]] = 1.0
            else:
                feats[row_i, base + 20] = 1.0  # boundary/pad indicator
        p_base = 20 + 4 * 21
        frac = pos0 / max(L - 1, 1)
        feats[row_i, p_base + 0] = frac
        feats[row_i, p_base + 1] = frac * frac
        feats[row_i, p_base + 2] = 1.0 if pos0 < 8 else 0.0
        feats[row_i, p_base + 3] = 1.0 if (L - 1 - pos0) < 8 else 0.0
        feats[row_i, p_base + 4] = math.log(max(L, 2))
        feats[row_i, p_base + 5] = 1.0 / max(L, 1)

    feats -= feats.mean(axis=0, keepdims=True)
    # Solve ridge-stabilized least squares (eps=1e-4) to get the linear nuisance image
    XtX = feats.T @ feats + 1e-4 * np.eye(feats.shape[1])
    B = np.linalg.solve(XtX, feats.T @ H_c)  # [p, d]
    # Ensure Q_aa is strictly contained inside span(Q_nuis)
    combined = np.vstack([Q_aa.T.astype(np.float64), B])
    _, S_n, Vt_n = np.linalg.svd(combined, full_matrices=False)
    rank_n = int((S_n > 1e-6 * S_n[0]).sum())
    Q_nuis = Vt_n[:rank_n].T.astype(np.float32)  # [d, rank_n]

    tot_var = float((H_c ** 2).sum())
    aa_var_pct = 100.0 * float(((H_c @ Q_aa) ** 2).sum()) / tot_var
    nuis_var_pct = 100.0 * float(((H_c @ Q_nuis) ** 2).sum()) / tot_var
    info = {
        "d_model": int(d),
        "rank_P_AA": int(Q_aa.shape[1]),
        "rank_P_nuis": int(Q_nuis.shape[1]),
        "swissprot_var_explained_P_AA_pct": round(aa_var_pct, 3),
        "swissprot_var_explained_P_nuis_pct": round(nuis_var_pct, 3),
    }
    return Q_aa, Q_nuis, info


@torch.no_grad()
def run_scale_probe(
    model_name: str,
    layer_idx: int,
    ckpt_path: Path | None,
    folds: Dict[str, dict],
    eval_seqs: List[str],
    device: torch.device,
    run_sae_gate: bool = True,
) -> dict:
    t0 = time.time()
    print(f"\n==================== P0 PROBE: {model_name} Layer {layer_idx} ====================")
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, torch_dtype=torch.float32, local_files_only=True).to(device).eval()
    esm = model.esm
    n_layers = len(esm.encoder.layer)
    layer = esm.encoder.layer[layer_idx]
    aa_tok_ids = torch.tensor([tokenizer.convert_tokens_to_ids(a) for a in AA_LIST], device=device)

    def capture_batch(seqs: List[str]):
        tok = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=514).to(device)
        cache = {}
        def hook(_m, _i, o):
            cache["h"] = (o[0] if isinstance(o, tuple) else o).detach().float()
        hnd = layer.register_forward_hook(hook)
        try:
            lg = model(input_ids=tok.input_ids, attention_mask=tok.attention_mask).logits.detach().float()
        finally:
            hnd.remove()
        return tok.attention_mask, lg, cache["h"]

    def forward_tail(h: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        ext_mask, _ = esm._create_attention_masks(
            attention_mask=attn, encoder_attention_mask=None, embedding_output=h,
            encoder_hidden_states=None, past_key_values=None,
        )
        pos_ids = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
        pos_emb = esm.rotary_embeddings(h, pos_ids)
        x = h
        for lyr in esm.encoder.layer[layer_idx + 1 :]:
            out = lyr(x, attention_mask=ext_mask, position_embeddings=pos_emb)
            x = out[0] if isinstance(out, tuple) else out
        if esm.encoder.emb_layer_norm_after is not None:
            x = esm.encoder.emb_layer_norm_after(x)
        return model.lm_head(x)

    # ---- GATE A: Extract Swiss-Prot eval activations & build P_AA and P_nuis ----
    H_list, meta = [], []
    for pi, seq in enumerate(eval_seqs):
        attn, _lg, h = capture_batch([seq])
        L = int(attn[0].sum().item()) - 2
        H_list.append(h[0, 1 : 1 + L].cpu().numpy())
        for pos0 in range(L):
            am2 = seq[pos0 - 2] if pos0 - 2 >= 0 else "<BOS>"
            am1 = seq[pos0 - 1] if pos0 - 1 >= 0 else "<BOS>"
            ap1 = seq[pos0 + 1] if pos0 + 1 < L else "<EOS>"
            ap2 = seq[pos0 + 2] if pos0 + 2 < L else "<EOS>"
            meta.append((pi, pos0, L, seq[pos0], am2, am1, ap1, ap2))
    H_sp = np.concatenate(H_list, axis=0)
    Q_aa_np, Q_nuis_np, gate_a_info = build_nuisance_projectors(H_sp, meta)
    Q_aa = torch.tensor(Q_aa_np, device=device)      # [d, 19]
    Q_nuis = torch.tensor(Q_nuis_np, device=device)  # [d, r]
    print(f"  Gate A: {gate_a_info}")

    # Load SAE checkpoints if run_sae_gate
    mat_sae = topk_sae = None
    norm_scale = 1.0
    orth_mat_mask = orth_topk_mask = None
    sae_nuis_stats = {}
    if run_sae_gate and ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        seeds = tuple(map(int, ckpt["config"]["seeds"]))
        d_model = int(ckpt["summary"]["d_model"])
        d_sae = int(ckpt["summary"]["d_sae"])
        top_k = int(ckpt["config"]["top_k"])
        norm_scale = float(ckpt["norm_scale"])
        mat_sae = r2.FusedMultiSeedSAE(d_model, d_sae, top_k, seeds).to(device).eval()
        mat_sae.load_state_dict(ckpt["matryoshka_state_dict"], strict=True)
        topk_sae = r2.FusedMultiSeedSAE(d_model, d_sae, top_k, seeds).to(device).eval()
        topk_sae.load_state_dict(ckpt["topk_state_dict"], strict=True)

        # Compute nuisance energy ||P_nuis w_dec||^2 for every latent in seed 0
        # W_dec shape: [S, d_sae, d_in] (unit-normalized rows)
        w_m0 = mat_sae.W_dec[0]  # [d_sae, d]
        w_m0 = w_m0 / (w_m0.norm(dim=-1, keepdim=True) + 1e-8)
        e_nuis_m = ((w_m0 @ Q_nuis) ** 2).sum(dim=-1)  # [d_sae]
        e_aa_m = ((w_m0 @ Q_aa) ** 2).sum(dim=-1)
        orth_mat_mask = e_nuis_m < 0.25

        w_t0 = topk_sae.W_dec[0]
        w_t0 = w_t0 / (w_t0.norm(dim=-1, keepdim=True) + 1e-8)
        e_nuis_t = ((w_t0 @ Q_nuis) ** 2).sum(dim=-1)
        orth_topk_mask = e_nuis_t < 0.25

        sae_nuis_stats = {
            "mat_s0_frac_orth_lt25": round(float(orth_mat_mask.float().mean().item()), 4),
            "mat_s0_mean_nuis_energy": round(float(e_nuis_m.mean().item()), 4),
            "mat_s0_mean_aa_energy": round(float(e_aa_m.mean().item()), 4),
            "topk_s0_frac_orth_lt25": round(float(orth_topk_mask.float().mean().item()), 4),
            "topk_s0_mean_nuis_energy": round(float(e_nuis_t.mean().item()), 4),
        }
        print(f"  SAE nuisance stats: {sae_nuis_stats}")

    def proj_pct(d_eff: torch.Tensor, d_tgt: torch.Tensor) -> float:
        denom = float((d_tgt * d_tgt).sum().item())
        if denom < 1e-12:
            return 0.0
        return 100.0 * float((d_eff * d_tgt).sum().item()) / denom

    # ---- GATE B & GATE C across all 10 real folds + 3 gibberish controls ----
    per_fold_rows = []
    orth_mat_top24_sets = {}
    orth_topk_top24_sets = {}
    raw_mat_top24_sets = {}

    for dms_id, fdata in folds.items():
        wt_seq = fdata["wt_seq"]
        L = fdata["seq_len"]
        is_gib = bool(fdata.get("is_gibberish", False))
        attn_wt, lg_wt, h_wt = capture_batch([wt_seq])  # [1, L+2, d]
        lg_wt_body = lg_wt[0, 1 : 1 + L, :][:, aa_tok_ids]  # [L, 20]

        # Capture discovery and eval mutant batches in chunks of 10
        def get_mut_tensors(mut_list):
            dh_sites, h_mut_all, lg_mut_all = [], [], []
            for start in range(0, len(mut_list), 10):
                chunk = mut_list[start : start + 10]
                seqs = [x[4] for x in chunk]
                _a, lg_b, h_b = capture_batch(seqs)
                for bi, item in enumerate(chunk):
                    p0 = item[1]
                    dh_sites.append((h_b[bi, 1 + p0] - h_wt[0, 1 + p0]).detach())
                    h_mut_all.append(h_b[bi, 1 : 1 + L].detach())
                    lg_mut_all.append(lg_b[bi, 1 : 1 + L, :][:, aa_tok_ids].detach())
            return torch.stack(dh_sites), h_mut_all, lg_mut_all

        dh_disc, _, _ = get_mut_tensors(fdata["disc"])
        dh_eval, h_eval_all, lg_eval_all = get_mut_tensors(fdata["eval"])

        # Fit discovery residual PCA-24 on (I - P_nuis) dh_disc
        dh_disc_orth = dh_disc - (dh_disc @ Q_nuis) @ Q_nuis.T  # [n_disc, d]
        _, _, Vt_pca = torch.linalg.svd(dh_disc_orth, full_matrices=False)
        k_pca = min(24, Vt_pca.shape[0])
        V_pca = Vt_pca[:k_pca].T  # [d, k_pca]

        # Discover Top-24 orthogonal SAE latents (seed 0) on discovery split
        top24_mat_orth = top24_topk_orth = None
        if mat_sae is not None:
            x_w_disc = torch.stack([h_wt[0, 1 + item[1]] for item in fdata["disc"]]) / norm_scale  # [n_disc, d]
            x_m_disc = (torch.stack([h_wt[0, 1 + item[1]] for item in fdata["disc"]]) + dh_disc) / norm_scale
            zm_disc = (mat_sae.encode_seed0(x_m_disc) - mat_sae.encode_seed0(x_w_disc)).abs()   # [n_disc, d_sae]
            zt_disc = (topk_sae.encode_seed0(x_m_disc) - topk_sae.encode_seed0(x_w_disc)).abs()
            score_m = zm_disc.mean(dim=0)  # [d_sae]
            score_t = zt_disc.mean(dim=0)
            raw_mat_top24_sets[dms_id] = set(torch.topk(score_m, 24).indices.tolist())

            score_m_orth = score_m.clone()
            score_m_orth[~orth_mat_mask] = -1.0
            top24_mat_orth = torch.topk(score_m_orth, 24).indices
            orth_mat_top24_sets[dms_id] = set(top24_mat_orth.tolist())

            score_t_orth = score_t.clone()
            score_t_orth[~orth_topk_mask] = -1.0
            top24_topk_orth = torch.topk(score_t_orth, 24).indices
            orth_topk_top24_sets[dms_id] = set(top24_topk_orth.tolist())

        # Evaluate Gate B & Gate C on the strictly disjoint eval split (20 variants)
        recs = {k: [] for k in [
            "native_dense", "P_AA_only", "P_nuis_only", "orth_standalone",
            "delta_ctx_dense", "P_nuis_plus_PCA24", "P_nuis_plus_MatOrth24", "P_nuis_plus_TopKOrth24",
            "offsite_3d_contacts", "offsite_dist_matched_noncontacts",
            "dms_native", "dms_P_nuis", "dms_delta_ctx",
        ]}
        cb = fdata["cb_coords"]

        for ei, item in enumerate(fdata["eval"]):
            _, p0, wt_aa, mut_aa, _mseq, _score = item
            d_tgt = lg_eval_all[ei] - lg_wt_body  # [L, 20]
            dh = dh_eval[ei]  # [d]
            dh_aa = (dh @ Q_aa) @ Q_aa.T
            dh_nuis = (dh @ Q_nuis) @ Q_nuis.T
            dh_orth = dh - dh_nuis
            dh_pca = (dh_orth @ V_pca) @ V_pca.T

            # Build patched hidden states batch for one fast forward_tail call!
            patch_vecs = [dh, dh_aa, dh_nuis, dh_orth, dh_nuis + dh_pca]
            patch_names = ["native_dense", "P_AA_only", "P_nuis_only", "orth_standalone", "P_nuis_plus_PCA24"]

            if mat_sae is not None:
                x_w = (h_wt[0, 1 + p0] / norm_scale).unsqueeze(0)
                x_m = ((h_wt[0, 1 + p0] + dh) / norm_scale).unsqueeze(0)
                dz_m = (mat_sae.encode_seed0(x_m) - mat_sae.encode_seed0(x_w))[0]
                dh_m24 = (dz_m[top24_mat_orth] @ mat_sae.W_dec[0, top24_mat_orth]) * norm_scale
                # Keep strictly orthogonal component on top of P_nuis
                dh_m24_orth = dh_m24 - (dh_m24 @ Q_nuis) @ Q_nuis.T
                dz_t = (topk_sae.encode_seed0(x_m) - topk_sae.encode_seed0(x_w))[0]
                dh_t24 = (dz_t[top24_topk_orth] @ topk_sae.W_dec[0, top24_topk_orth]) * norm_scale
                dh_t24_orth = dh_t24 - (dh_t24 @ Q_nuis) @ Q_nuis.T
                patch_vecs.extend([dh_nuis + dh_m24_orth, dh_nuis + dh_t24_orth])
                patch_names.extend(["P_nuis_plus_MatOrth24", "P_nuis_plus_TopKOrth24"])

            B_p = len(patch_vecs)
            h_batch = h_wt.repeat(B_p, 1, 1)
            for bi, pv in enumerate(patch_vecs):
                h_batch[bi, 1 + p0] = h_wt[0, 1 + p0] + pv
            lg_batch = forward_tail(h_batch, attn_wt.repeat(B_p, 1))[:, 1 : 1 + L, :][:, :, aa_tok_ids]

            wt_i, mut_i = AA_TO_IDX[wt_aa], AA_TO_IDX[mut_aa]
            tgt_lo = float((d_tgt[p0, mut_i] - d_tgt[p0, wt_i]).item())

            cur_vals = {}
            for bi, nm in enumerate(patch_names):
                d_eff = lg_batch[bi] - lg_wt_body
                val = proj_pct(d_eff, d_tgt)
                recs[nm].append(val)
                cur_vals[nm] = val
                if nm in ("native_dense", "P_nuis_only") and abs(tgt_lo) > 1e-4:
                    eff_lo = float((d_eff[p0, mut_i] - d_eff[p0, wt_i]).item())
                    lo_rec = 100.0 * eff_lo / tgt_lo
                    if nm == "native_dense":
                        recs["dms_native"].append(lo_rec)
                    else:
                        recs["dms_P_nuis"].append(lo_rec)

            recs["delta_ctx_dense"].append(cur_vals["native_dense"] - cur_vals["P_nuis_only"])
            if recs["dms_native"] and recs["dms_P_nuis"] and len(recs["dms_native"]) == len(recs["dms_P_nuis"]):
                recs["dms_delta_ctx"].append(recs["dms_native"][-1] - recs["dms_P_nuis"][-1])

            # Off-site 3D contact patching (strictly j != p0, |j - p0| >= 6, d_Cb < 8A — ZERO center token!)
            if cb is not None and np.isfinite(cb[p0, 0]):
                dists = np.linalg.norm(cb - cb[p0], axis=-1)
                seq_sep = np.abs(np.arange(L) - p0)
                contacts = np.where((seq_sep >= 6) & (dists < 8.0))[0]
                non_contacts = np.where((seq_sep >= 6) & (dists > 14.0))[0]
                if len(contacts) >= 2 and len(non_contacts) >= len(contacts):
                    nc_sel = non_contacts[: len(contacts)]
                    h_off = h_wt.repeat(2, 1, 1)
                    h_off[0, 1 + contacts] = h_eval_all[ei][contacts]
                    h_off[1, 1 + nc_sel] = h_eval_all[ei][nc_sel]
                    lg_off = forward_tail(h_off, attn_wt.repeat(2, 1))[:, 1 : 1 + L, :][:, :, aa_tok_ids]
                    recs["offsite_3d_contacts"].append(proj_pct(lg_off[0] - lg_wt_body, d_tgt))
                    recs["offsite_dist_matched_noncontacts"].append(proj_pct(lg_off[1] - lg_wt_body, d_tgt))

        def med(xs):
            return round(float(np.median(xs)), 3) if xs else None

        row_out = {
            "model": model_name,
            "layer": layer_idx,
            "dms_id": dms_id,
            "short": fdata["short"],
            "seq_len": L,
            "is_gibberish": is_gib,
            "native_dense_pct": med(recs["native_dense"]),
            "P_AA_only_pct": med(recs["P_AA_only"]),
            "P_nuis_only_pct": med(recs["P_nuis_only"]),
            "orth_standalone_pct": med(recs["orth_standalone"]),
            "delta_ctx_dense_pp": med(recs["delta_ctx_dense"]),
            "P_nuis_plus_PCA24_pct": med(recs["P_nuis_plus_PCA24"]),
            "delta_ctx_PCA24_pp": round(med(recs["P_nuis_plus_PCA24"]) - med(recs["P_nuis_only"]), 3),
            "P_nuis_plus_MatOrth24_pct": med(recs["P_nuis_plus_MatOrth24"]),
            "delta_ctx_MatOrth24_pp": (
                round(med(recs["P_nuis_plus_MatOrth24"]) - med(recs["P_nuis_only"]), 3)
                if recs["P_nuis_plus_MatOrth24"] else None
            ),
            "P_nuis_plus_TopKOrth24_pct": med(recs["P_nuis_plus_TopKOrth24"]),
            "delta_ctx_TopKOrth24_pp": (
                round(med(recs["P_nuis_plus_TopKOrth24"]) - med(recs["P_nuis_only"]), 3)
                if recs["P_nuis_plus_TopKOrth24"] else None
            ),
            "offsite_3d_contacts_pct": med(recs["offsite_3d_contacts"]),
            "offsite_noncontacts_pct": med(recs["offsite_dist_matched_noncontacts"]),
            "dms_delta_ctx_pp": med(recs["dms_delta_ctx"]),
        }
        per_fold_rows.append(row_out)
        print(
            f"  {fdata['short']:20s} | dense={row_out['native_dense_pct']:5.1f}% | P_AA={row_out['P_AA_only_pct']:5.1f}% | "
            f"P_nuis={row_out['P_nuis_only_pct']:5.1f}% | Δ_ctx={row_out['delta_ctx_dense_pp']:+5.2f}pp | "
            f"PCA24={row_out['delta_ctx_PCA24_pp']:+5.2f}pp | "
            f"MatOrth={str(row_out['delta_ctx_MatOrth24_pp']):>6s} | "
            f"off3D={str(row_out['offsite_3d_contacts_pct']):>5s}%"
        )

    # Compute 10-fold vs gibberish pairwise Jaccard
    jaccard_stats = {}
    if run_sae_gate and orth_mat_top24_sets:
        real_ids = [d for d, _ in TEN_FOLDS]
        non_gb1_ids = [d for d, _ in TEN_FOLDS if not d.startswith("SPG1")]
        gib_ids = [k for k in folds if k.startswith("GIBBERISH_")]

        def mean_pw_jacc(sets_dict, ids_a, ids_b=None):
            vals = []
            if ids_b is None:
                for i in range(len(ids_a)):
                    for j in range(i + 1, len(ids_a)):
                        a, b = sets_dict[ids_a[i]], sets_dict[ids_a[j]]
                        vals.append(len(a & b) / len(a | b))
            else:
                for a_id in ids_a:
                    for b_id in ids_b:
                        a, b = sets_dict[a_id], sets_dict[b_id]
                        vals.append(len(a & b) / len(a | b))
            return round(float(np.mean(vals)), 4) if vals else 0.0

        jaccard_stats = {
            "raw_mat_real10_pw_jaccard": mean_pw_jacc(raw_mat_top24_sets, real_ids),
            "raw_mat_real_vs_gib_jaccard": mean_pw_jacc(raw_mat_top24_sets, real_ids, gib_ids),
            "orth_mat_real10_pw_jaccard": mean_pw_jacc(orth_mat_top24_sets, real_ids),
            "orth_mat_non_gb1_pw_jaccard": mean_pw_jacc(orth_mat_top24_sets, non_gb1_ids),
            "orth_mat_real_vs_gib_jaccard": mean_pw_jacc(orth_mat_top24_sets, real_ids, gib_ids),
            "orth_topk_real10_pw_jaccard": mean_pw_jacc(orth_topk_top24_sets, real_ids),
            "orth_topk_real_vs_gib_jaccard": mean_pw_jacc(orth_topk_top24_sets, real_ids, gib_ids),
        }
        print(f"  Gate C Jaccard: {jaccard_stats}")

    real_rows = [r for r in per_fold_rows if not r["is_gibberish"]]
    non_gb1_rows = [r for r in real_rows if not r["dms_id"].startswith("SPG1")]
    summary = {
        "model": model_name,
        "layer": layer_idx,
        "elapsed_sec": round(time.time() - t0, 1),
        "gate_a_nuisance": gate_a_info,
        "sae_nuis_stats": sae_nuis_stats,
        "non_gb1_9fold_median_delta_ctx_dense_pp": round(float(np.median([r["delta_ctx_dense_pp"] for r in non_gb1_rows])), 3),
        "non_gb1_9fold_median_delta_ctx_PCA24_pp": round(float(np.median([r["delta_ctx_PCA24_pp"] for r in non_gb1_rows])), 3),
        "non_gb1_9fold_median_delta_ctx_MatOrth24_pp": (
            round(float(np.median([r["delta_ctx_MatOrth24_pp"] for r in non_gb1_rows])), 3)
            if run_sae_gate else None
        ),
        "non_gb1_9fold_median_offsite_3d_pct": round(
            float(np.median([r["offsite_3d_contacts_pct"] for r in non_gb1_rows if r["offsite_3d_contacts_pct"] is not None])), 3
        ),
        "non_gb1_9fold_median_offsite_noncontact_pct": round(
            float(np.median([r["offsite_noncontacts_pct"] for r in non_gb1_rows if r["offsite_noncontacts_pct"] is not None])), 3
        ),
        "jaccard_stats": jaccard_stats,
        "per_fold": per_fold_rows,
    }
    del model
    torch.cuda.empty_cache()
    return summary


def main():
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Paper 2 P0 Go/No-Go Feasibility Probe on {device}...")
    eval_seqs = r2.load_eval_sequences()
    folds = load_pg_folds(n_disc=20, n_eval=20, seed=2027)
    print(f"Loaded {len(TEN_FOLDS)} non-homologous folds + 3 gibberish controls.")

    out = {"device": str(device), "scales": {}}
    # 1. ESM-2 35M L6 (with 5-seed SAE checkpoint)
    out["scales"]["ESM2_35M_L6"] = run_scale_probe(
        "facebook/esm2_t12_35M_UR50D", 6,
        r2.STAGE1_DIR / "esm2_35M_L6_5seed_checkpoint.pt",
        folds, eval_seqs, device, run_sae_gate=True,
    )
    # 2. ESM-2 150M L15 (with 5-seed SAE checkpoint)
    out["scales"]["ESM2_150M_L15"] = run_scale_probe(
        "facebook/esm2_t30_150M_UR50D", 15,
        r2.STAGE1_DIR / "esm2_150M_L15_5seed_checkpoint.pt",
        folds, eval_seqs, device, run_sae_gate=True,
    )
    # 3. Fast Depth Trajectory Check on ESM-2 150M (L23 & L27, dense + P_nuis + off-site 3D)
    for lyr in (23, 27):
        out["scales"][f"ESM2_150M_L{lyr}_dense"] = run_scale_probe(
            "facebook/esm2_t30_150M_UR50D", lyr, None,
            folds, eval_seqs, device, run_sae_gate=False,
        )

    # Automatic Red-Team Decision Verdict
    s150 = out["scales"]["ESM2_150M_L15"]
    d_ctx_150 = s150["non_gb1_9fold_median_delta_ctx_dense_pp"]
    j_gap = s150["jaccard_stats"]["orth_mat_real10_pw_jaccard"] - s150["jaccard_stats"]["orth_mat_real_vs_gib_jaccard"]
    sae_vs_pca = s150["non_gb1_9fold_median_delta_ctx_MatOrth24_pp"] - s150["non_gb1_9fold_median_delta_ctx_PCA24_pp"]
    d_ctx_23 = out["scales"]["ESM2_150M_L23_dense"]["non_gb1_9fold_median_delta_ctx_dense_pp"]
    d_ctx_27 = out["scales"]["ESM2_150M_L27_dense"]["non_gb1_9fold_median_delta_ctx_dense_pp"]

    if d_ctx_150 >= 10.0 and j_gap >= 0.20 and sae_vs_pca >= 3.0:
        verdict = "GO_TRACK_A_UNIVERSAL_CONTEXTUAL_MOTIFS"
    elif d_ctx_150 >= 10.0:
        verdict = "TRACK_B_DISTRIBUTED_OR_FOLD_SPECIFIC_CONTEXT_AT_L15"
    elif max(d_ctx_23, d_ctx_27) >= 10.0:
        verdict = "DEPTH_SHIFT_TRIGGERED_LATE_LAYERS_CARRY_CONTEXT"
    else:
        verdict = "SCALE_UP_TRIGGERED_TEST_650M_AND_MASKED_PATCHING"

    out["p0_verdict"] = {
        "decision": verdict,
        "150M_L15_non_gb1_median_delta_ctx_pp": d_ctx_150,
        "150M_L23_non_gb1_median_delta_ctx_pp": d_ctx_23,
        "150M_L27_non_gb1_median_delta_ctx_pp": d_ctx_27,
        "150M_L15_orth_mat_jaccard_gap_real_minus_gib": round(j_gap, 4),
        "150M_L15_orth_mat_minus_pca24_pp": round(sae_vs_pca, 3),
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }

    (P2_RES / "p0_go_nogo_summary.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    all_rows = []
    for sc_val in out["scales"].values():
        all_rows.extend(sc_val["per_fold"])
    pd.DataFrame(all_rows).to_csv(P2_RES / "p0_per_fold_metrics.csv", index=False)

    print("\n" + "=" * 72)
    print("P0 GO/NO-GO FEASIBILITY VERDICT:", json.dumps(out["p0_verdict"], indent=2))
    print("=" * 72)


if __name__ == "__main__":
    main()
