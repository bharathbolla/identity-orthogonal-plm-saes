#!/usr/bin/env python3
"""
Paper 2 — Unified Round-2 Lab-in-the-Loop Experimental Repair Suite.

Directly resolves EVERY HIGH & MEDIUM computational/experimental finding raised
by our 3-Reviewer Adversarial Swarm Audit (Round 1):

  R1. Strictly Out-of-Sample + Random-Rank P_rand W-Curve (Stage P3):
      - Fits Q_nuis strictly on 300 Swiss-Prot train sequences (swissprot_p1_corpus.json)
        and evaluates strictly out-of-sample on ALL 150 frozen Swiss-Prot eval sequences
        across EVERY layer INCLUDING hidden_states[0] (true input embeddings) for:
        ESM-2 35M (12L), ESM-2 150M (30L), ESM-2 650M (33L), and ESM-C 600M (36L).
      - Computes dimensionality-matched Haar-random rank-r baseline P_rand at every layer
        so excess nuisance (P_nuis - P_rand) controls for ambient d_model.
      - Runs a 6-layer zero-training causal depth sweep on ESM-C 600M (L6, L13, L19,
        L26, L31, L35) testing dense Delta_ctx + true sequence-separation-matched
        off-site 3D contact broadcast across 10 folds + 3 gibberish controls!

  R2. Symmetric Apples-to-Apples <mask> 3D Allostery + True Sequence-Matched Non-Contacts
      + Missing Full Baselines + Matched-Denominator h_perp FVU + Pure |Delta z| Jaccard:
      - Re-evaluates ESM-2 650M L30 <mask> 3D allostery across ALL 20 eval mutations/fold
        with 8 symmetric conditions:
          (1) Dense, (2) P_nuis-only (dh_mk_nuis alone),
          (3) Orth-Mat standalone (NO oracle!), (4) Orth-TopK standalone (NO oracle!),
          (5) Raw-Mat standalone,
          (6) Orth-Mat coupled (dh_mk_nuis + dv_orth),
          (7) Orth-TopK coupled (dh_mk_nuis + dv_orth),
          (8) Raw-Mat coupled (dh_mk_nuis + (I - P_nuis) dv_raw — 100% SYMMETRIC!),
          PLUS masked sequence-matched non-contact control (> 14 A)!
        Reports proj_pct, cosine similarity, fold win-counts, and paired Wilcoxon p-values.
      - Fixes Suite 2 non-contact selection to TRUE greedy sequence-separation matching
        (min ||j - m| - |c - m||, > 14 A) at 650M L30 & L32 (re-verifying the L32 broadcast
        ratio!) and 150M L27.
      - Adds Raw_Mat_full & RandProj_full at 150M L27, Raw_Mat in 650M Suite 2, matched-
        denominator h_perp FVU for Raw_Mat at both scales, and gib_vs_gib + pure |Delta z|
        Jaccard ablations.

  R3. Stage P4 Within-Fold + Within-AA Residualized 3D Atlas + Permutation Null + 15-Fold
      5-mer Overlap Audit & CATH Table:
      - Residualizes all 5 AF2 3D properties via OLS on BOTH AA[i] AND protein_id (fold),
        eliminating single-protein disorder/length confounds (e.g. SPG1_STRSG 448-aa tail!).
      - Computes a within-fold random-mask permutation null for max_5 |d_resid| >= 0.50.
      - Filters cross-fold spotlight switches to n_folds >= 5, n_active >= 30,
        max_single_fold_share < 0.45, preserving EXACT signed d_resid (positive = core
        burial / contacts / ordered; negative = surface / exposed / disordered).
      - Audits exact 5-mer overlap of the 1,600 Swiss-Prot SAE training set against ALL 15
        ProteinGym folds (including HRAS, LOV2, NUDT15, APH, SARS2_Mpro).

  R4. Stage P5 Zero-Leakage Per-Fold-Averaged Unseen-Position Fix + Median/IQR + Full-Dict:
      - Evaluates unseen-position GroupKFold Spearman rho WITHIN each test fold and averages
        across the 5 folds so a zero-weight probe yields EXACT Delta rho = 0.0000.
      - Adds median & IQR alongside mean, plus full-dictionary (10,240-D) Orth-Mat Ridge.

Outputs:
  results/round2_lab_in_the_loop_repairs.json
  results/p3_multifamily_all_layer_ucurve.json (updated out-of-sample + P_rand)
  results/p4_15fold_biophysical_atlas.json & p4_top_contextual_switches.csv (updated AA+fold resid)
  results/p5_15fold_dms_generalization.json & p5_15fold_per_fold.csv (updated zero-leak fold-avg)
"""
from __future__ import annotations

import gc
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForMaskedLM, AutoTokenizer, EsmForMaskedLM

ROOT = Path(r"H:\Projects\Research\Mech Interpretabil;ity of Biological FM\Papers and Submissions\BICOB-2027")
P1_SCRIPTS = ROOT / "BICOB_2027_Final_Experiments" / "scripts"
P2_ROOT = ROOT / "Paper2_Beyond_Alphabet_Contextual_PLM_SAEs"
P2_SCRIPTS = P2_ROOT / "scripts"
P2_RES = P2_ROOT / "results"
P2_CKPT = P2_ROOT / "checkpoints"
ARCHIVE = P2_RES / "archive_round1"
ARCHIVE.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P1_SCRIPTS))
sys.path.insert(0, str(P2_SCRIPTS))
import exp_round2_reviewer_repairs as r2
import exp_p0_go_nogo_probe as p0
import exp_p1_identity_orthogonal_sae as p1mod
import exp_p2_650m_l30_orth_sae_and_allostery as p2mod
import exp_p4_15fold_biophysical_atlas as p4mod

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {a: i for i, a in enumerate(AA_LIST)}


def backup_round1_files():
    for fn in [
        "p3_multifamily_all_layer_ucurve.json",
        "p4_15fold_biophysical_atlas.json",
        "p4_top_contextual_switches.csv",
        "p5_15fold_dms_generalization.json",
        "p5_15fold_per_fold.csv",
    ]:
        src = P2_RES / fn
        dst = ARCHIVE / fn
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)


def match_noncontacts_by_seq_sep(contacts: List[int], non_contacts: List[int], m_pos: int) -> List[int]:
    """Greedy bipartite matching of each 3D contact j to a non-contact j' (>14 A) minimizing ||j'-m| - |j-m||."""
    avail = list(non_contacts)
    matched = []
    for c_pos in contacts:
        if not avail:
            break
        target_sep = abs(c_pos - m_pos)
        best_i = min(range(len(avail)), key=lambda idx: abs(abs(avail[idx] - m_pos) - target_sep))
        matched.append(avail.pop(best_i))
    return matched


def proj_pct_and_cos(d_eff: torch.Tensor, d_tgt: torch.Tensor) -> Tuple[float, float]:
    num = float(torch.dot(d_eff.flatten(), d_tgt.flatten()).item())
    den = float(torch.dot(d_tgt.flatten(), d_tgt.flatten()).item())
    ne = float(d_eff.flatten().norm().item())
    nt = float(d_tgt.flatten().norm().item())
    pct = 100.0 * num / den if den > 1e-12 else 0.0
    cos = num / (ne * nt) if (ne > 1e-12 and nt > 1e-12) else 0.0
    return pct, cos


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx] * (m - rank)))
        adj[idx] = val
        prev = val
    return [round(float(x), 6) for x in adj]


def safe_wilcoxon(diffs: np.ndarray) -> float:
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) < 3:
        return 1.0
    return float(wilcoxon(nz, alternative="two-sided").pvalue)


# ==============================================================================
# R1: OUT-OF-SAMPLE + RANDOM-RANK W-CURVE (4 PLMs, ALL LAYERS + EMBEDDINGS)
#     + 6-LAYER ESM-C 600M CAUSAL SWEEP
# ==============================================================================
@torch.no_grad()
def run_r1_oos_wcurve_and_esmc_causal(device: torch.device, train_seqs: List[str], eval_seqs: List[str]) -> dict:
    print("\n================ R1: OUT-OF-SAMPLE W-CURVE (4 PLMs) + ESM-C 600M CAUSAL SWEEP ================")
    t0 = time.time()
    tr_sub = train_seqs[:300]   # Strictly disjoint Swiss-Prot train split (~65k tokens)
    ev_sub = eval_seqs          # ALL 150 frozen Swiss-Prot eval sequences (35,907 tokens!)

    def eval_oos_all_layers(model_tag: str, hf_name: str, is_esmc: bool = False, fp16: bool = False):
        print(f"\n--- R1 Out-of-Sample All-Layer Sweep: {model_tag} ({hf_name}) ---")
        if is_esmc:
            model = AutoModelForMaskedLM.from_pretrained(hf_name, trust_remote_code=True, torch_dtype=torch.float16, local_files_only=True).to(device).eval()
            tokenizer = model.tokenizer
        else:
            tokenizer = AutoTokenizer.from_pretrained(hf_name, local_files_only=True)
            model = EsmForMaskedLM.from_pretrained(hf_name, torch_dtype=torch.float16 if fp16 else torch.float32, local_files_only=True).to(device).eval()

        def collect_split(seqs: List[str], max_tok: int = 36000):
            buf_h: Dict[int, List[torch.Tensor]] = {}
            meta = []
            tot = 0
            for seq_idx, seq in enumerate(seqs):
                L = len(seq)
                if is_esmc:
                    tok = tokenizer([seq], return_tensors="pt", truncation=True, max_length=514)
                    tok = {k: v.to(device) for k, v in tok.items() if isinstance(v, torch.Tensor)}
                    out = model(**tok, output_hidden_states=True)
                else:
                    tok = tokenizer(seq, return_tensors="pt", truncation=True, max_length=514).to(device)
                    out = model(input_ids=tok.input_ids, attention_mask=tok.attention_mask, output_hidden_states=True)
                hs = out.hidden_states  # index 0 = true input embeddings; 1..N = transformer blocks!
                n_hs = len(hs)
                seq_len = min(L, hs[0].shape[1] - 2)
                for hi in range(n_hs):
                    buf_h.setdefault(hi, []).append(hs[hi][0, 1 : 1 + seq_len].detach().cpu().to(torch.float16))
                for pos0 in range(seq_len):
                    meta.append((seq_idx, pos0, seq_len, seq[pos0],
                                 seq[pos0 - 2] if pos0 >= 2 else "<BOS>",
                                 seq[pos0 - 1] if pos0 >= 1 else "<BOS>",
                                 seq[pos0 + 1] if pos0 + 1 < seq_len else "<EOS>",
                                 seq[pos0 + 2] if pos0 + 2 < seq_len else "<EOS>"))
                tot += seq_len
                if tot >= max_tok:
                    break
            return buf_h, meta, tot

        tr_h, tr_meta, n_tr = collect_split(tr_sub, max_tok=40000)
        ev_h, ev_meta, n_ev = collect_split(ev_sub, max_tok=40000)
        n_hs = len(ev_h)
        n_blocks = n_hs - 1
        d_model = int(ev_h[0][0].shape[1])

        layers_out = {}
        for hi in range(n_hs):
            H_tr = torch.cat(tr_h[hi], dim=0).float()
            H_ev = torch.cat(ev_h[hi], dim=0).float()
            mu_tr = H_tr.mean(dim=0, keepdim=True)
            Q_aa_np, Q_nuis_np, _ = p0.build_nuisance_projectors(H_tr.numpy(), tr_meta)
            Q_aa = torch.tensor(Q_aa_np, dtype=torch.float32)
            Q_nuis = torch.tensor(Q_nuis_np, dtype=torch.float32)
            r_nuis = int(Q_nuis.shape[1])

            # Random dimensionality-matched orthonormal baseline Q_rand (same rank r_nuis)
            g = torch.Generator().manual_seed(12345 + hi)
            R = torch.randn(d_model, r_nuis, generator=g)
            Q_rand, _ = torch.linalg.qr(R, mode="reduced")

            # Strictly OUT-OF-SAMPLE centered variance explained on ALL 150 frozen Swiss-Prot eval seqs!
            Hc_ev = H_ev - mu_tr
            tot_e = float((Hc_ev ** 2).sum().item()) + 1e-12
            v_aa = 100.0 * float(((Hc_ev @ Q_aa) ** 2).sum().item()) / tot_e
            v_nuis = 100.0 * float(((Hc_ev @ Q_nuis) ** 2).sum().item()) / tot_e
            v_rand = 100.0 * float(((Hc_ev @ Q_rand) ** 2).sum().item()) / tot_e
            excess = v_nuis - v_rand

            if hi == 0:
                key = "Emb"
                depth_pct = 0.0
            else:
                key = f"L{hi - 1}"
                depth_pct = round(100.0 * (hi - 1) / max(n_blocks - 1, 1), 1)

            layers_out[key] = {
                "hidden_state_idx": hi,
                "layer": hi - 1,
                "depth_pct": depth_pct,
                "d_model": d_model,
                "rank_P_AA": int(Q_aa.shape[1]),
                "rank_P_nuis": r_nuis,
                "oos_var_explained_P_AA_pct": round(v_aa, 3),
                "oos_var_explained_P_nuis_pct": round(v_nuis, 3),
                "oos_var_explained_P_rand_pct": round(v_rand, 3),
                "oos_excess_nuis_minus_rand_pct": round(excess, 3),
            }
            if hi in (0, 1, n_hs // 3, n_hs // 2, n_hs - 3, n_hs - 2, n_hs - 1):
                print(f"  {model_tag:10s} {key:4s} ({depth_pct:5.1f}%): OOS P_nuis={v_nuis:5.2f}% | P_rand={v_rand:5.2f}% | Excess={excess:5.2f}% | P_AA={v_aa:5.2f}%")

        # Also run 6-layer zero-training causal sweep if ESM-C 600M!
        esmc_causal = None
        if is_esmc:
            print("\n--- R1b: 6-Layer Zero-Training Causal Depth Sweep on ESM-C 600M ---")
            esmc_causal = run_esmc_6layer_causal(model, tokenizer, device, tr_h, tr_meta)

        del model
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "hf_name": hf_name, "n_blocks": n_blocks, "d_model": d_model,
            "n_train_tokens": n_tr, "n_eval_tokens": n_ev, "n_eval_proteins": len(ev_sub),
            "layers": layers_out,
        }, esmc_causal

    models_out = {}
    models_out["ESM2_35M"], _ = eval_oos_all_layers("ESM2_35M", "facebook/esm2_t12_35M_UR50D", is_esmc=False, fp16=False)
    models_out["ESM2_150M"], _ = eval_oos_all_layers("ESM2_150M", "facebook/esm2_t30_150M_UR50D", is_esmc=False, fp16=False)
    models_out["ESM2_650M"], _ = eval_oos_all_layers("ESM2_650M", "facebook/esm2_t33_650M_UR50D", is_esmc=False, fp16=True)
    models_out["ESMC_600M"], esmc_causal = eval_oos_all_layers("ESMC_600M", "Synthyra/ESMplusplus_large", is_esmc=True, fp16=True)

    p3_oos = {
        "device": str(device),
        "protocol": "strictly_out_of_sample_train300_eval150_with_Prand_and_input_embeddings",
        "models": models_out,
        "esmc_600m_6layer_causal_sweep": esmc_causal,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    (P2_RES / "p3_multifamily_all_layer_ucurve.json").write_text(json.dumps(p3_oos, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved updated out-of-sample P3 + ESM-C causal sweep in {time.time() - t0:.1f}s.")
    return p3_oos


@torch.no_grad()
def run_esmc_6layer_causal(model, tokenizer, device: torch.device, tr_h: Dict[int, List[torch.Tensor]], tr_meta: list) -> dict:
    """Zero-training 6-layer causal depth sweep on ESM-C 600M (Delta_ctx + matched off-site 3D contacts)."""
    folds = p0.load_pg_folds()
    aa_tok_ids = torch.tensor([tokenizer.convert_tokens_to_ids(a) for a in AA_LIST], device=device)
    # Locate transformer blocks on ESMplusplus_large cleanly
    blocks = model.transformer.blocks
    n_blocks = len(blocks)
    sweep_layers = [6, 13, 19, 26, 31, 35]
    traj = {}

    for li in sweep_layers:
        H_tr = torch.cat(tr_h[li + 1], dim=0).float()
        _, Q_nuis_np, _ = p0.build_nuisance_projectors(H_tr.numpy(), tr_meta)
        Q_nuis = torch.tensor(Q_nuis_np, device=device, dtype=torch.float32)
        block = blocks[li]

        def fwd_with_patch(seq: str, patch_pos_list=None, patch_vecs=None):
            tok = tokenizer([seq], return_tensors="pt", truncation=True, max_length=514)
            tok = {k: v.to(device) for k, v in tok.items() if isinstance(v, torch.Tensor)}
            cache = {}
            def hook_fn(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cache["h"] = h.detach().float()
                if patch_pos_list is not None:
                    h_new = h.clone()
                    for p_i, pv in zip(patch_pos_list, patch_vecs):
                        h_new[0, 1 + p_i] = (h_new[0, 1 + p_i].float() + pv).to(h_new.dtype)
                    return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                return out
            hnd = block.register_forward_hook(hook_fn)
            try:
                logits = model(**tok).logits.detach().float()
            finally:
                hnd.remove()
            return logits[0, 1 : 1 + len(seq), :][:, aa_tok_ids], cache["h"][0, 1 : 1 + len(seq)]

        non_gb1_dctx, gib_dctx, non_gb1_off3d, non_gb1_nc = [], [], [], []
        for dms_id, fdata in folds.items():
            wt_seq = fdata["wt_seq"]
            is_gib = bool(fdata.get("is_gibberish", False))
            lg_wt, h_wt = fwd_with_patch(wt_seq)
            muts = fdata["eval"][:10]
            cb = fdata.get("cb_coords", None)
            dctx_l, off3d_l, nc_l = [], [], []

            for (_mstr, p_i, _wa, _ma, mut_seq, _sc) in muts:
                lg_mut, h_mut = fwd_with_patch(mut_seq)
                d_tgt = lg_mut - lg_wt
                dh_m = h_mut[p_i] - h_wt[p_i]
                dh_nuis = (dh_m @ Q_nuis) @ Q_nuis.T
                lg_dn, _ = fwd_with_patch(wt_seq, [p_i], [dh_m])
                lg_nu, _ = fwd_with_patch(wt_seq, [p_i], [dh_nuis])
                r_dn, _ = proj_pct_and_cos(lg_dn - lg_wt, d_tgt)
                r_nu, _ = proj_pct_and_cos(lg_nu - lg_wt, d_tgt)
                dctx_l.append(r_dn - r_nu)

                if (not is_gib) and cb is not None and p_i < len(cb):
                    dists = np.linalg.norm(cb - cb[p_i], axis=1)
                    contacts = [j for j in range(len(cb)) if abs(j - p_i) >= 6 and dists[j] < 8.0]
                    non_contacts = [j for j in range(len(cb)) if abs(j - p_i) >= 6 and dists[j] > 14.0]
                    if contacts and non_contacts:
                        nc_sel = match_noncontacts_by_seq_sep(contacts, non_contacts, p_i)
                        lg_c, _ = fwd_with_patch(wt_seq, contacts, [h_mut[j] - h_wt[j] for j in contacts])
                        lg_nc, _ = fwd_with_patch(wt_seq, nc_sel, [h_mut[j] - h_wt[j] for j in nc_sel])
                        rc, _ = proj_pct_and_cos(lg_c - lg_wt, d_tgt)
                        rnc, _ = proj_pct_and_cos(lg_nc - lg_wt, d_tgt)
                        off3d_l.append(rc)
                        nc_l.append(rnc)

            med_d = float(np.median(dctx_l))
            if is_gib:
                gib_dctx.append(med_d)
            elif fdata["short"] != "GB1_alpha_beta":
                non_gb1_dctx.append(med_d)
                if off3d_l:
                    non_gb1_off3d.append(float(np.median(off3d_l)))
                    non_gb1_nc.append(float(np.median(nc_l)))

        med_3d = float(np.median(non_gb1_off3d)) if non_gb1_off3d else 0.0
        med_nc = float(np.median(non_gb1_nc)) if non_gb1_nc else 0.0
        ratio = med_3d / max(med_nc, 1e-6)
        traj[f"L{li}"] = {
            "layer": li,
            "depth_pct": round(100.0 * li / max(n_blocks - 1, 1), 1),
            "non_gb1_median_delta_ctx_pp": round(float(np.median(non_gb1_dctx)), 3),
            "gibberish_median_delta_ctx_pp": round(float(np.median(gib_dctx)), 3),
            "non_gb1_median_off3d_pct": round(med_3d, 3),
            "non_gb1_median_matched_noncontact_pct": round(med_nc, 3),
            "off3d_to_noncontact_ratio": round(ratio, 2),
        }
        print(f"  ESM-C 600M L{li:02d} ({traj[f'L{li}']['depth_pct']:5.1f}%): Delta_ctx={traj[f'L{li}']['non_gb1_median_delta_ctx_pp']:+6.2f} pp (gib {traj[f'L{li}']['gibberish_median_delta_ctx_pp']:+5.2f}) | Off3D={med_3d:5.2f}% vs MatchedNC={med_nc:5.2f}% ({ratio:.1f}x)")
    return traj


# ==============================================================================
# R2: SYMMETRIC <mask> 3D ALLOSTERY + MATCHED NON-CONTACTS + MATCHED h_perp FVU
#     + 150M FULL RAW/RANDPROJ + PURE |Delta z| & GIB-VS-GIB JACCARD
# ==============================================================================
@torch.no_grad()
def run_r2_symmetric_allostery_and_controls(device: torch.device, eval_seqs: List[str]) -> dict:
    print("\n================ R2: SYMMETRIC <mask> ALLOSTERY + MATCHED NON-CONTACTS + CONTROLS ================")
    t0 = time.time()
    folds = p0.load_pg_folds()
    out = {}

    # --- Part A: ESM-2 650M L30 & L32 (Symmetric <mask> allostery + True Matched Non-Contacts + h_perp FVU) ---
    model_name = "facebook/esm2_t33_650M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, torch_dtype=torch.float16, local_files_only=True).to(device).eval()
    aa_tok_ids = torch.tensor([tokenizer.convert_tokens_to_ids(a) for a in AA_LIST], device=device)
    mask_tok = tokenizer.mask_token

    ckpt650 = torch.load(P2_CKPT / "esm2_650M_L30_p2_3seed_checkpoints.pt", map_location="cpu", weights_only=False)
    d_model, d_sae, top_k = int(ckpt650["d_model"]), int(ckpt650["d_sae"]), int(ckpt650["top_k"])
    mu_tr = torch.tensor(ckpt650["mu_tr"][0], device=device, dtype=torch.float32)
    Q_nuis = torch.tensor(ckpt650["Q_nuis"], device=device, dtype=torch.float32)
    sae_metrics = ckpt650["metrics"]
    saes = {}
    for tag in ("Orth_Matryoshka_650M", "Orth_TopK_650M", "Raw_Matryoshka_650M"):
        s = p2mod.SingleSeedSAE650M(d_model, d_sae, top_k, 42, matryoshka=("Matryoshka" in tag)).to(device).eval()
        s.load_state_dict(ckpt650["seed0_state_dicts"][tag], strict=True)
        saes[tag] = s

    def encode_s0(tag: str, h_raw: torch.Tensor) -> torch.Tensor:
        hc = h_raw - mu_tr.unsqueeze(0)
        if tag.startswith("Orth_"):
            hc = hc - (hc @ Q_nuis) @ Q_nuis.T
        return saes[tag].encode(hc / sae_metrics[tag]["norm_scale"])

    # 1. Matched-denominator FVU inside h_perp for Raw_Matryoshka_650M on frozen eval sequences
    l30 = model.esm.encoder.layer[30]
    ev_vecs = []
    for seq in eval_seqs[:150]:
        tok = tokenizer(seq, return_tensors="pt", truncation=True, max_length=514).to(device)
        cache = {}
        hnd = l30.register_forward_hook(lambda _m, _i, o: cache.setdefault("h", (o[0] if isinstance(o, tuple) else o).detach()))
        try:
            _ = model(input_ids=tok.input_ids, attention_mask=tok.attention_mask)
        finally:
            hnd.remove()
        ev_vecs.append(cache["h"][0, 1 : 1 + min(len(seq), cache["h"].shape[1] - 2)].float())
    H_ev650 = torch.cat(ev_vecs, dim=0)
    Hc_ev = H_ev650 - mu_tr.unsqueeze(0)
    Hp_ev = Hc_ev - (Hc_ev @ Q_nuis) @ Q_nuis.T
    denom_hp = float((Hp_ev ** 2).sum().item())
    matched_fvu_650 = {}
    for tag in ("Orth_Matryoshka_650M", "Orth_TopK_650M", "Raw_Matryoshka_650M"):
        err_sum = 0.0
        for st in range(0, len(H_ev650), 2048):
            h_b = H_ev650[st : st + 2048]
            hp_b = Hp_ev[st : st + 2048]
            z_b = encode_s0(tag, h_b)
            rec = (z_b @ saes[tag].W_dec + saes[tag].b_dec) * sae_metrics[tag]["norm_scale"]
            rec_perp = rec - (rec @ Q_nuis) @ Q_nuis.T
            err_sum += float(((hp_b - rec_perp) ** 2).sum().item())
        matched_fvu_650[tag] = round(err_sum / denom_hp, 4)
    print(f"  650M L30 Matched-Denominator FVU (inside h_perp): {matched_fvu_650}")

    # 2. Helper for forward patching at layer li (30 or 32)
    def fwd_esm(layer_idx: int, seq: str, patch_pos=None, patch_vecs=None):
        tok = tokenizer(seq, return_tensors="pt", truncation=True, max_length=514).to(device)
        cache = {}
        lyr = model.esm.encoder.layer[layer_idx]
        def hfn(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            cache["h"] = h.detach().float()
            if patch_pos is not None:
                hn = h.clone()
                for pi, pv in zip(patch_pos, patch_vecs):
                    hn[0, 1 + pi] = (hn[0, 1 + pi].float() + pv).to(hn.dtype)
                return (hn,) + o[1:] if isinstance(o, tuple) else hn
            return o
        hnd = lyr.register_forward_hook(hfn)
        try:
            lg = model(input_ids=tok.input_ids, attention_mask=tok.attention_mask).logits.detach().float()
        finally:
            hnd.remove()
        return lg[0, 1 : 1 + len(seq), :][:, aa_tok_ids], cache["h"][0, 1 : 1 + len(seq)]

    # 3. Re-verify L32 off-site 3D broadcast with TRUE sequence-separation-matched non-contacts!
    l32_per_fold = []
    for dms_id, fdata in folds.items():
        if fdata.get("is_gibberish"):
            continue
        wt_seq = fdata["wt_seq"]
        cb = fdata["cb_coords"]
        lg_wt, h_wt = fwd_esm(32, wt_seq)
        c_list, nc_list = [], []
        for (_mstr, p_i, _wa, _ma, mut_seq, _sc) in fdata["eval"][:20]:
            if p_i >= len(cb):
                continue
            dists = np.linalg.norm(cb - cb[p_i], axis=1)
            contacts = [j for j in range(len(cb)) if abs(j - p_i) >= 6 and dists[j] < 8.0]
            non_contacts = [j for j in range(len(cb)) if abs(j - p_i) >= 6 and dists[j] > 14.0]
            if not contacts or not non_contacts:
                continue
            nc_sel = match_noncontacts_by_seq_sep(contacts, non_contacts, p_i)
            lg_mut, h_mut = fwd_esm(32, mut_seq)
            d_tgt = lg_mut - lg_wt
            lg_c, _ = fwd_esm(32, wt_seq, contacts, [h_mut[j] - h_wt[j] for j in contacts])
            lg_nc, _ = fwd_esm(32, wt_seq, nc_sel, [h_mut[j] - h_wt[j] for j in nc_sel])
            rc, _ = proj_pct_and_cos(lg_c - lg_wt, d_tgt)
            rnc, _ = proj_pct_and_cos(lg_nc - lg_wt, d_tgt)
            c_list.append(rc); nc_list.append(rnc)
        l32_per_fold.append({
            "short": fdata["short"],
            "l32_off3d_pct": round(float(np.median(c_list)), 3),
            "l32_matched_nc_pct": round(float(np.median(nc_list)), 3),
        })
    ng_l32 = [r for r in l32_per_fold if r["short"] != "GB1_alpha_beta"]
    med_l32_3d = float(np.median([r["l32_off3d_pct"] for r in ng_l32]))
    med_l32_nc = float(np.median([r["l32_matched_nc_pct"] for r in ng_l32]))
    print(f"  650M L32 TRUE Sequence-Matched Off-Site 3D Broadcast: {med_l32_3d:.3f}% vs Matched NC {med_l32_nc:.3f}% ({med_l32_3d/max(med_l32_nc,1e-6):.1f}x!)")

    # 4. L30 Suite 2 (with Raw_Mat + True Matched Non-Contacts) & Suite 3 (ALL 8 SYMMETRIC <mask> CONDITIONS + Masked NC across ALL 20 muts!)
    cond_names = [
        "dense", "p_nuis_only",
        "orth_mat_standalone", "orth_topk_standalone", "raw_mat_standalone",
        "orth_mat_coupled", "orth_topk_coupled", "raw_mat_coupled",
        "dense_masked_noncontact",
    ]
    s3_per_fold = []
    s2_per_fold = []
    for dms_id, fdata in folds.items():
        if fdata.get("is_gibberish"):
            continue
        wt_seq = fdata["wt_seq"]
        cb = fdata["cb_coords"]
        lg_wt, h_wt = fwd_esm(30, wt_seq)

        # Suite 2 accumulators
        s2_acc = {k: [] for k in ("dense", "p_nuis", "orth_mat", "orth_topk", "raw_mat", "matched_nc")}
        # Suite 3 accumulators (proj_pct & cos)
        s3_pct = {k: [] for k in cond_names}
        s3_cos = {k: [] for k in cond_names}

        for (_mstr, p_i, _wa, _ma, mut_seq, _sc) in fdata["eval"][:20]:
            if p_i >= len(cb):
                continue
            dists = np.linalg.norm(cb - cb[p_i], axis=1)
            contacts = [j for j in range(len(cb)) if abs(j - p_i) >= 6 and dists[j] < 8.0]
            non_contacts = [j for j in range(len(cb)) if abs(j - p_i) >= 6 and dists[j] > 14.0]
            if not contacts or not non_contacts:
                continue
            nc_sel = match_noncontacts_by_seq_sep(contacts, non_contacts, p_i)

            # --- Suite 2 (unmasked off-site 3D contacts vs matched non-contacts) ---
            lg_mut, h_mut = fwd_esm(30, mut_seq)
            d_tgt = lg_mut - lg_wt
            dh_c = [h_mut[j] - h_wt[j] for j in contacts]
            dh_nc = [h_mut[j] - h_wt[j] for j in nc_sel]
            dh_c_nuis = [(v @ Q_nuis) @ Q_nuis.T for v in dh_c]

            def s2_sae_vecs(tag):
                vecs = []
                for j in contacts:
                    dz = (encode_s0(tag, h_mut[j : j + 1]) - encode_s0(tag, h_wt[j : j + 1]))[0]
                    dv = (dz @ saes[tag].W_dec) * sae_metrics[tag]["norm_scale"]
                    if tag.startswith("Orth_"):
                        dv = dv - (dv @ Q_nuis) @ Q_nuis.T
                    vecs.append(dv)
                return vecs

            for key, ppos, pvecs in [
                ("dense", contacts, dh_c),
                ("p_nuis", contacts, dh_c_nuis),
                ("orth_mat", contacts, s2_sae_vecs("Orth_Matryoshka_650M")),
                ("orth_topk", contacts, s2_sae_vecs("Orth_TopK_650M")),
                ("raw_mat", contacts, s2_sae_vecs("Raw_Matryoshka_650M")),
                ("matched_nc", nc_sel, dh_nc),
            ]:
                lg_p, _ = fwd_esm(30, wt_seq, ppos, pvecs)
                rp, _ = proj_pct_and_cos(lg_p - lg_wt, d_tgt)
                s2_acc[key].append(rp)

            # --- Suite 3 (SYMMETRIC <mask> 3D Allostery at closest 3D contact c* + masked non-contact!) ---
            c_star = min(contacts, key=lambda j: dists[j])
            nc_star = min(non_contacts, key=lambda j: abs(abs(j - p_i) - abs(c_star - p_i)))

            def run_masked_pair(target_pos: int):
                tok_w = tokenizer(wt_seq, return_tensors="pt", truncation=True, max_length=514).to(device)
                tok_m = tokenizer(mut_seq, return_tensors="pt", truncation=True, max_length=514).to(device)
                tok_w.input_ids[0, 1 + target_pos] = tokenizer.mask_token_id
                tok_m.input_ids[0, 1 + target_pos] = tokenizer.mask_token_id

                def fwd_ids(input_ids, attn_mask, p_vec=None):
                    cache = {}
                    def hfn(_m, _i, o):
                        h = o[0] if isinstance(o, tuple) else o
                        cache["h"] = h.detach().float()
                        if p_vec is not None:
                            hn = h.clone()
                            hn[0, 1 + target_pos] = (hn[0, 1 + target_pos].float() + p_vec).to(hn.dtype)
                            return (hn,) + o[1:] if isinstance(o, tuple) else hn
                        return o
                    hnd = l30.register_forward_hook(hfn)
                    try:
                        lg = model(input_ids=input_ids, attention_mask=attn_mask).logits.detach().float()
                    finally:
                        hnd.remove()
                    return lg[0, 1 + target_pos, :][aa_tok_ids], cache["h"][0, 1 + target_pos : 2 + target_pos]

                lg_w, hw = fwd_ids(tok_w.input_ids, tok_w.attention_mask)
                lg_m, hm = fwd_ids(tok_m.input_ids, tok_m.attention_mask)
                return tok_w, lg_w, lg_m, hw, hm, fwd_ids

            tok_w, lg_w, lg_m, hw, hm, fwd_ids = run_masked_pair(c_star)
            d_mk_tgt = lg_m - lg_w
            if float(d_mk_tgt.norm().item()) < 1e-6:
                continue
            dh_mk = (hm - hw)[0]
            dh_mk_nuis = (dh_mk @ Q_nuis) @ Q_nuis.T

            def sae_dv(tag: str):
                dz = (encode_s0(tag, hm) - encode_s0(tag, hw))[0]
                return (dz @ saes[tag].W_dec) * sae_metrics[tag]["norm_scale"]

            dv_om = sae_dv("Orth_Matryoshka_650M")
            dv_om_p = dv_om - (dv_om @ Q_nuis) @ Q_nuis.T
            dv_ok = sae_dv("Orth_TopK_650M")
            dv_ok_p = dv_ok - (dv_ok @ Q_nuis) @ Q_nuis.T
            dv_rm = sae_dv("Raw_Matryoshka_650M")
            dv_rm_p = dv_rm - (dv_rm @ Q_nuis) @ Q_nuis.T

            vecs_map = {
                "dense": dh_mk,
                "p_nuis_only": dh_mk_nuis,
                "orth_mat_standalone": dv_om_p,
                "orth_topk_standalone": dv_ok_p,
                "raw_mat_standalone": dv_rm,
                "orth_mat_coupled": dh_mk_nuis + dv_om_p,
                "orth_topk_coupled": dh_mk_nuis + dv_ok_p,
                "raw_mat_coupled": dh_mk_nuis + dv_rm_p,
            }
            for cname, pv in vecs_map.items():
                lg_p, _ = fwd_ids(tok_w.input_ids, tok_w.attention_mask, p_vec=pv)
                rp, cs = proj_pct_and_cos(lg_p - lg_w, d_mk_tgt)
                s3_pct[cname].append(rp); s3_cos[cname].append(cs)

            # Masked non-contact control (magnitude of allosteric logit shift at non-contact vs contact!)
            tok_wn, lg_wn, lg_mn, hwn, hmn, fwd_ids_n = run_masked_pair(nc_star)
            d_nc_tgt = lg_mn - lg_wn
            # Evaluate patching at nc_star on d_nc_tgt AND report raw shift norm ratio!
            lg_pn, _ = fwd_ids_n(tok_wn.input_ids, tok_wn.attention_mask, p_vec=(hmn - hwn)[0])
            r_nc_pct, r_nc_cos = proj_pct_and_cos(lg_pn - lg_wn, d_nc_tgt)
            # Also track raw L2 norm of allosteric logit shift at c* vs nc* (true physical signal strength!)
            s3_pct["dense_masked_noncontact"].append(float(d_nc_tgt.norm().item() / max(d_mk_tgt.norm().item(), 1e-6)))
            s3_cos["dense_masked_noncontact"].append(r_nc_cos)

        s2_per_fold.append({"short": fdata["short"], **{k: round(float(np.median(v)), 3) for k, v in s2_acc.items()}})
        row_s3 = {"short": fdata["short"], "n_muts": len(s3_pct["dense"])}
        for cname in cond_names:
            row_s3[f"{cname}_pct"] = round(float(np.median(s3_pct[cname])), 3)
            row_s3[f"{cname}_cos"] = round(float(np.median(s3_cos[cname])), 4)
        s3_per_fold.append(row_s3)
        print(f"  {fdata['short']:18s} (n={row_s3['n_muts']:2d}) | Mask3D pct: Dense={row_s3['dense_pct']:5.1f} Pnuis={row_s3['p_nuis_only_pct']:5.1f} | "
              f"Stand(OM={row_s3['orth_mat_standalone_pct']:5.1f}, OK={row_s3['orth_topk_standalone_pct']:5.1f}, RM={row_s3['raw_mat_standalone_pct']:5.1f}) | "
              f"Coup(OM={row_s3['orth_mat_coupled_pct']:5.1f}, OK={row_s3['orth_topk_coupled_pct']:5.1f}, RM={row_s3['raw_mat_coupled_pct']:5.1f}) | NC/C norm={row_s3['dense_masked_noncontact_pct']:.3f}")

    ng_s2 = [r for r in s2_per_fold if r["short"] != "GB1_alpha_beta"]
    ng_s3 = [r for r in s3_per_fold if r["short"] != "GB1_alpha_beta"]
    s2_summary = {k: round(float(np.median([r[k] for r in ng_s2])), 3) for k in ("dense", "p_nuis", "orth_mat", "orth_topk", "raw_mat", "matched_nc")}
    s3_summary = {}
    for cname in cond_names:
        s3_summary[f"{cname}_med_pct"] = round(float(np.median([r[f"{cname}_pct"] for r in ng_s3])), 3)
        s3_summary[f"{cname}_med_cos"] = round(float(np.median([r[f"{cname}_cos"] for r in ng_s3])), 4)

    # Paired Wilcoxon tests across the 9 non-GB1 folds for key Suite 3 comparisons!
    def pair_stat(a_key, b_key):
        a = np.array([r[f"{a_key}_pct"] for r in ng_s3])
        b = np.array([r[f"{b_key}_pct"] for r in ng_s3])
        d = a - b
        return {
            "med_diff_pp": round(float(np.median(d)), 3),
            "mean_diff_pp": round(float(np.mean(d)), 3),
            "wins_of_9": int(np.sum(d > 0)),
            "wilcoxon_p": round(safe_wilcoxon(d), 5),
        }

    s3_stats = {
        "orth_mat_coupled_vs_p_nuis": pair_stat("orth_mat_coupled", "p_nuis_only"),
        "orth_topk_coupled_vs_p_nuis": pair_stat("orth_topk_coupled", "p_nuis_only"),
        "raw_mat_coupled_vs_p_nuis": pair_stat("raw_mat_coupled", "p_nuis_only"),
        "orth_mat_coupled_vs_raw_mat_coupled": pair_stat("orth_mat_coupled", "raw_mat_coupled"),
        "orth_topk_coupled_vs_raw_mat_coupled": pair_stat("orth_topk_coupled", "raw_mat_coupled"),
        "orth_mat_standalone_vs_raw_mat_standalone": pair_stat("orth_mat_standalone", "raw_mat_standalone"),
        "orth_topk_standalone_vs_raw_mat_standalone": pair_stat("orth_topk_standalone", "raw_mat_standalone"),
    }
    print("\n  === 650M L30 Suite 3 SYMMETRIC 9-Fold Summary ===")
    print(" ", json.dumps(s3_summary, indent=2))
    print("  === Suite 3 Paired Wilcoxon Stats (9 Non-GB1 Folds) ===")
    print(" ", json.dumps(s3_stats, indent=2))

    # 5. Pure |Delta z| & gib_vs_gib Jaccard on 650M L30 (without stab_vecs weighting!)
    j650_pure = {}
    for tag in ("Orth_Matryoshka_650M", "Orth_TopK_650M", "Raw_Matryoshka_650M"):
        top_sets = {}
        for dms_id, fdata in folds.items():
            _, h_wt = fwd_esm(30, fdata["wt_seq"])
            scores = np.zeros(d_sae, dtype=np.float64)
            for (_mstr, p_i, _wa, _ma, mut_seq, _sc) in fdata["disc"][:20]:
                _, h_mut = fwd_esm(30, mut_seq)
                dz = (encode_s0(tag, h_mut[p_i : p_i + 1]) - encode_s0(tag, h_wt[p_i : p_i + 1]))[0].abs().cpu().numpy()
                scores += dz
            top_sets[dms_id] = set(np.argsort(scores)[-24:].tolist())
        real_ids = [d for d, f in folds.items() if not f.get("is_gibberish")]
        gib_ids = [d for d, f in folds.items() if f.get("is_gibberish")]
        def pw(a_list, b_list, same=False):
            vals = []
            for i, a in enumerate(a_list):
                for j, b in enumerate(b_list):
                    if same and j <= i:
                        continue
                    vals.append(len(top_sets[a] & top_sets[b]) / len(top_sets[a] | top_sets[b]))
            return round(float(np.mean(vals)), 4)
        j650_pure[tag] = {
            "real10_pw_jaccard_pure_dz": pw(real_ids, real_ids, same=True),
            "real_vs_gib_jaccard_pure_dz": pw(real_ids, gib_ids, same=False),
            "gib_vs_gib_jaccard_pure_dz": pw(gib_ids, gib_ids, same=True),
        }
    print(f"  650M L30 Pure |Delta z| Jaccard (incl. gib_vs_gib): {j650_pure}")

    del model, saes
    gc.collect()
    torch.cuda.empty_cache()

    # --- Part B: ESM-2 150M L27 Missing Full Baselines (Raw_Mat_full, RandProj_full) + Matched h_perp FVU ---
    m150_name = "facebook/esm2_t30_150M_UR50D"
    tok150 = AutoTokenizer.from_pretrained(m150_name, local_files_only=True)
    mod150 = EsmForMaskedLM.from_pretrained(m150_name, local_files_only=True).to(device).eval()
    aa150 = torch.tensor([tok150.convert_tokens_to_ids(a) for a in AA_LIST], device=device)
    ckpt150 = torch.load(P2_CKPT / "esm2_150M_L27_p1_3seed_checkpoints.pt", map_location="cpu", weights_only=False)
    mu150 = torch.tensor(ckpt150["mu_tr"][0], device=device, dtype=torch.float32)
    Q150 = torch.tensor(ckpt150["Q_nuis"], device=device, dtype=torch.float32)
    Q150_rand = torch.tensor(ckpt150["Q_rand"], device=device, dtype=torch.float32)
    m150_meta = ckpt150["metrics"]
    d150, ds150, k150 = 640, 5120, 32

    saes150 = {}
    for tag in ("Orth_Matryoshka", "Orth_TopK", "Raw_Matryoshka", "RandProj_Matryoshka"):
        s = p1mod.TrainableFusedMultiSeedSAE(d150, ds150, k150, (42, 137, 2027), matryoshka=("Matryoshka" in tag)).to(device).eval()
        s.load_state_dict(ckpt150["state_dicts"][tag], strict=True)
        saes150[tag] = s

    def enc150(tag: str, h_raw: torch.Tensor) -> torch.Tensor:
        hc = h_raw - mu150.unsqueeze(0)
        if tag.startswith("Orth_"):
            hc = hc - (hc @ Q150) @ Q150.T
        elif tag.startswith("RandProj_"):
            hc = hc - (hc @ Q150_rand) @ Q150_rand.T
        return saes150[tag].encode_all(hc / m150_meta[tag]["norm_scale"])[0]

    # Matched-denominator h_perp FVU at 150M L27
    l27 = mod150.esm.encoder.layer[27]
    ev150 = []
    for seq in eval_seqs[:150]:
        tok = tok150(seq, return_tensors="pt", truncation=True, max_length=514).to(device)
        cache = {}
        hnd = l27.register_forward_hook(lambda _m, _i, o: cache.setdefault("h", (o[0] if isinstance(o, tuple) else o).detach()))
        try:
            _ = mod150(input_ids=tok.input_ids, attention_mask=tok.attention_mask)
        finally:
            hnd.remove()
        ev150.append(cache["h"][0, 1 : 1 + min(len(seq), cache["h"].shape[1] - 2)].float())
    H_ev150 = torch.cat(ev150, dim=0)
    Hc150 = H_ev150 - mu150.unsqueeze(0)
    Hp150 = Hc150 - (Hc150 @ Q150) @ Q150.T
    den150 = float((Hp150 ** 2).sum().item())
    matched_fvu_150 = {}
    for tag in ("Orth_Matryoshka", "Orth_TopK", "Raw_Matryoshka", "RandProj_Matryoshka"):
        err = 0.0
        for st in range(0, len(H_ev150), 2048):
            hb = H_ev150[st : st + 2048]
            hpb = Hp150[st : st + 2048]
            zb = enc150(tag, hb)
            rec = (zb @ saes150[tag].W_dec[0] + saes150[tag].b_dec[0]) * m150_meta[tag]["norm_scale"]
            rec_p = rec - (rec @ Q150) @ Q150.T
            err += float(((hpb - rec_p) ** 2).sum().item())
        matched_fvu_150[tag] = round(err / den150, 4)
    print(f"  150M L27 Matched-Denominator FVU (inside h_perp): {matched_fvu_150}")

    # 150M L27 Raw_Matryoshka_full and RandProj_Matryoshka_full coupled Delta_ctx on 9 non-GB1 folds!
    def fwd150(seq: str, p_pos=None, p_vec=None):
        tok = tok150(seq, return_tensors="pt", truncation=True, max_length=514).to(device)
        cache = {}
        def hfn(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            cache["h"] = h.detach().float()
            if p_pos is not None:
                hn = h.clone()
                hn[0, 1 + p_pos] = hn[0, 1 + p_pos] + p_vec
                return (hn,) + o[1:] if isinstance(o, tuple) else hn
            return o
        hnd = l27.register_forward_hook(hfn)
        try:
            lg = mod150(input_ids=tok.input_ids, attention_mask=tok.attention_mask).logits.detach().float()
        finally:
            hnd.remove()
        return lg[0, 1 : 1 + len(seq), :][:, aa150], cache["h"][0, 1 : 1 + len(seq)]

    full150_rm, full150_rp = [], []
    for dms_id, fdata in folds.items():
        if fdata.get("is_gibberish") or fdata["short"] == "GB1_alpha_beta":
            continue
        lg_wt, h_wt = fwd150(fdata["wt_seq"])
        rm_l, rp_l = [], []
        for (_mstr, p_i, _wa, _ma, mut_seq, _sc) in fdata["eval"][:20]:
            lg_mut, h_mut = fwd150(mut_seq)
            d_tgt = lg_mut - lg_wt
            dh = h_mut[p_i] - h_wt[p_i]
            dh_nu = (dh @ Q150) @ Q150.T
            lg_nu, _ = fwd150(fdata["wt_seq"], p_i, dh_nu)
            r_nu, _ = proj_pct_and_cos(lg_nu - lg_wt, d_tgt)
            for tag, lst in [("Raw_Matryoshka", rm_l), ("RandProj_Matryoshka", rp_l)]:
                dz = (enc150(tag, h_mut[p_i : p_i + 1]) - enc150(tag, h_wt[p_i : p_i + 1]))[0]
                dv = (dz @ saes150[tag].W_dec[0]) * m150_meta[tag]["norm_scale"]
                dv_p = dv - (dv @ Q150) @ Q150.T
                lg_p, _ = fwd150(fdata["wt_seq"], p_i, dh_nu + dv_p)
                r_p, _ = proj_pct_and_cos(lg_p - lg_wt, d_tgt)
                lst.append(r_p - r_nu)
        full150_rm.append(float(np.median(rm_l)))
        full150_rp.append(float(np.median(rp_l)))

    m150_full_extra = {
        "delta_ctx_RawMat_full_pp": round(float(np.median(full150_rm)), 3),
        "delta_ctx_RandProj_full_pp": round(float(np.median(full150_rp)), 3),
    }
    print(f"  150M L27 Missing Full Baselines (9-fold median): {m150_full_extra}")

    del mod150, saes150
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "matched_hperp_fvu_150m_l27": matched_fvu_150,
        "matched_hperp_fvu_650m_l30": matched_fvu_650,
        "150m_l27_missing_full_baselines": m150_full_extra,
        "650m_l32_true_matched_off3d": {
            "non_gb1_median_off3d_pct": round(med_l32_3d, 3),
            "non_gb1_median_matched_nc_pct": round(med_l32_nc, 3),
            "ratio_off3d_over_matched_nc": round(med_l32_3d / max(med_l32_nc, 1e-6), 2),
            "per_fold": l32_per_fold,
        },
        "650m_l30_suite2_matched_summary": s2_summary,
        "650m_l30_suite2_per_fold": s2_per_fold,
        "650m_l30_suite3_symmetric_mask3d_summary": s3_summary,
        "650m_l30_suite3_wilcoxon_stats": s3_stats,
        "650m_l30_suite3_per_fold": s3_per_fold,
        "650m_l30_pure_dz_jaccard": j650_pure,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    return out


# ==============================================================================
# R3: STAGE P4 WITHIN-FOLD + WITHIN-AA RESIDUALIZED 3D ATLAS + PERMUTATION NULL
#     + ALL-15-FOLDS 5-MER AUDIT & CATH METADATA TABLE
# ==============================================================================
@torch.no_grad()
def run_r3_p4_within_fold_atlas_and_15fold_audit(device: torch.device, train_seqs: List[str]) -> dict:
    print("\n================ R3: STAGE P4 WITHIN-FOLD + WITHIN-AA 3D ATLAS & 15-FOLD 5-MER AUDIT ================")
    t0 = time.time()

    # Load all 15 folds + AF2 PDB structural features
    fold_list, df = p4mod.parse_af2_structural_features()

    # 1. Exact 5-mer overlap audit of the 1,600 Swiss-Prot training corpus against ALL 15 folds!
    audit_15 = []
    CATH_INFO = {
        "GB1_alpha_beta": ("P06654 (full SPG1)", "3.10.20 (Alpha-Beta + disordered N-tail)", "2QMT (B1 domain)"),
        "TEM1_hydrolase": ("P62593", "3.40.710 (Alpha-Beta 3-layer aba)", "1BTL"),
        "GFP_beta_barrel": ("P42212", "2.40.155 (Mainly Beta barrel)", "1EMA"),
        "CALM1_all_alpha_EF": ("P0DP23", "1.10.238 (Mainly Alpha EF-hand)", "1CLL"),
        "CASP3_protease": ("P42574", "3.40.50 (Alpha-Beta 3-layer aba)", "1PAU"),
        "DHFR_Rossmann": ("P0ABQ4", "3.40.50 (Alpha-Beta Rossmann)", "1RX2"),
        "CCDB_SH3_beta": ("P62554", "2.30.30 (Mainly Beta SH3-like)", "3VUB"),
        "ESTA_lipase": ("P37967", "3.40.50 (Alpha-Beta hydrolase)", "1I6W"),
        "GRB2_SH2_SH3": ("P62993", "2.30.30 / 3.30.505 (Beta SH3 + Alpha-Beta SH2)", "1GRI"),
        "IF1_OB_fold": ("P69222", "2.40.50 (Mainly Beta OB-fold)", "1AH9"),
        "HRAS_GTPase": ("P01112", "3.40.50 (Alpha-Beta P-loop NTPase)", "5P21"),
        "LOV2_photosensor": ("Q93702", "3.30.450 (Alpha-Beta PAS/LOV)", "2V0U"),
        "NUDT15_Nudix": ("Q9NV35", "3.90.79 (Alpha-Beta Nudix)", "5LPG"),
        "APH_kinase": ("P00552", "3.30.200 / 1.10.510 (Alpha-Beta kinase)", "1ND4"),
        "SARS2_Mpro": ("P0DTC1", "2.40.10 / 1.10.1840 (Beta chymotrypsin + Alpha)", "6LU7"),
    }
    for f in fold_list:
        s = f["seq"]
        km = {s[i : i + 5] for i in range(len(s) - 4)}
        max_frac = 0.0
        n_ge5 = 0
        for trs in train_seqs:
            n_k = max(len(trs) - 4, 1)
            frac = sum(1 for i in range(n_k) if trs[i : i + 5] in km) / n_k
            if frac > max_frac:
                max_frac = frac
            if frac >= 0.05:
                n_ge5 += 1
        unip, cath, pdb_cryst = CATH_INFO.get(f["short"], ("—", "—", "—"))
        audit_15.append({
            "dms_id": f["dms_id"], "short": f["short"], "length": len(s),
            "uniprot": unip, "cath_class_arch": cath, "ref_crystal_pdb": pdb_cryst,
            "max_train_5mer_overlap_pct": round(100.0 * max_frac, 2),
            "n_train_seqs_ge5pct_5mer": n_ge5,
        })
    print("  15-Fold 5-mer Overlap Audit (train_seqs=1,600 vs all 15 folds):")
    for row in audit_15:
        if row["n_train_seqs_ge5pct_5mer"] > 0 or row["max_train_5mer_overlap_pct"] > 1.0:
            print(f"    {row['short']:18s} (L={row['length']:3d}): max 5-mer={row['max_train_5mer_overlap_pct']:5.2f}%, n>=5%={row['n_train_seqs_ge5pct_5mer']}")

    # Rename is_helix/is_strand -> helix/strand cleanly and compute STRICT WITHIN-FOLD + WITHIN-AA OLS residualized targets!
    df = df.rename(columns={"is_helix": "helix", "is_strand": "strand"}).reset_index(drop=True)
    props = ["burial_10a", "lr_contacts_8a", "plddt", "helix", "strand"]

    # Design matrix: One-Hot AA (20) + One-Hot Fold (15) -> OLS residualization!
    X_aa = pd.get_dummies(df["aa"], dtype=np.float64).to_numpy()
    X_fold = pd.get_dummies(df["short"], dtype=np.float64).to_numpy()
    X_both = np.hstack([X_aa, X_fold])
    XtX = X_both.T @ X_both + 1e-6 * np.eye(X_both.shape[1])
    for prop in props:
        y = df[prop].to_numpy(dtype=np.float64)
        beta = np.linalg.solve(XtX, X_both.T @ y)
        df[f"{prop}_resid"] = y - X_both @ beta
        # Standardize residuals within-dataset for interpretable Cohen's d
    Y_resid = np.stack([df[f"{p}_resid"].to_numpy(dtype=np.float64) for p in props], axis=1)  # [N, 5]
    aa_idx = np.array([AA_TO_IDX.get(a, 0) for a in df["aa"]], dtype=np.int64)
    fold_arr = df["short"].to_numpy()
    unique_folds = np.unique(fold_arr)
    fold_to_int = {fl: idx for idx, fl in enumerate(unique_folds)}
    fold_int = np.array([fold_to_int[fl] for fl in fold_arr], dtype=np.int64)

    def profile_scale(scale_name: str, hf_name: str, layer_idx: int, ckpt_path: Path, is_650m: bool):
        tok = AutoTokenizer.from_pretrained(hf_name, local_files_only=True)
        mod = EsmForMaskedLM.from_pretrained(hf_name, torch_dtype=torch.float16 if is_650m else torch.float32, local_files_only=True).to(device).eval()
        lyr = mod.esm.encoder.layer[layer_idx]
        H_list = []
        for f in fold_list:
            t = tok(f["seq"], return_tensors="pt", truncation=True, max_length=514).to(device)
            cache = {}
            hnd = lyr.register_forward_hook(lambda _m, _i, o: cache.setdefault("h", (o[0] if isinstance(o, tuple) else o).detach()))
            try:
                _ = mod(input_ids=t.input_ids, attention_mask=t.attention_mask)
            finally:
                hnd.remove()
            h_seq = cache["h"][0, 1 : 1 + len(f["seq"])].float()
            pos_keep = df.loc[df["dms_id"] == f["dms_id"], "pos0"].to_numpy(dtype=np.int64)
            H_list.append(h_seq[pos_keep])
        H_all = torch.cat(H_list, dim=0)  # Exact row alignment with df!
        assert len(H_all) == len(df), f"Row mismatch: {len(H_all)} vs {len(df)}"
        del mod
        gc.collect(); torch.cuda.empty_cache()

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mu_tr = torch.tensor(ckpt["mu_tr"][0], device=device, dtype=torch.float32)
        Q_nuis = torch.tensor(ckpt["Q_nuis"], device=device, dtype=torch.float32)
        sae_m = ckpt["metrics"]
        d_in = int(H_all.shape[1])
        d_sae = 10240 if is_650m else 5120
        tags = ("Orth_Matryoshka_650M", "Orth_TopK_650M", "Raw_Matryoshka_650M") if is_650m else ("Orth_Matryoshka", "Orth_TopK", "Raw_Matryoshka")

        arch_out = {}
        spotlights = []
        rng_perm = np.random.default_rng(2027)

        for tag in tags:
            if is_650m:
                s = p2mod.SingleSeedSAE650M(d_in, d_sae, 32, 42, matryoshka=("Matryoshka" in tag)).to(device).eval()
                s.load_state_dict(ckpt["seed0_state_dicts"][tag], strict=True)
                hc = H_all - mu_tr.unsqueeze(0)
                if tag.startswith("Orth_"):
                    hc = hc - (hc @ Q_nuis) @ Q_nuis.T
                Z = s.encode(hc / sae_m[tag]["norm_scale"]).cpu().numpy()
            else:
                s = p1mod.TrainableFusedMultiSeedSAE(d_in, d_sae, 32, (42, 137, 2027), matryoshka=("Matryoshka" in tag)).to(device).eval()
                s.load_state_dict(ckpt["state_dicts"][tag], strict=True)
                hc = H_all - mu_tr.unsqueeze(0)
                if tag.startswith("Orth_"):
                    hc = hc - (hc @ Q_nuis) @ Q_nuis.T
                Z = s.encode_all(hc / sae_m[tag]["norm_scale"])[0].cpu().numpy()

            active_mask = Z > 0
            counts = active_mask.sum(axis=0)
            valid_idx = np.where(counts >= 10)[0]

            # Build within-fold permuted Y_resid for empirical null rate!
            Y_null = Y_resid.copy()
            for fl_i in range(len(unique_folds)):
                idx_f = np.where(fold_int == fl_i)[0]
                Y_null[idx_f] = Y_null[rng_perm.permutation(idx_f)]

            d_vals, d_null_vals, ent_vals, top_aa_vals = [], [], [], []
            pref_d, tail_d, pref_ent, tail_ent, pref_top, tail_top = [], [], [], [], [], []
            n_aa90 = 0
            n_strong = 0
            n_strong_null = 0
            cand_spot = []

            for fi in valid_idx:
                m_f = active_mask[:, fi]
                n1 = int(counts[fi])
                n0 = len(m_f) - n1
                # AA purity & entropy
                aa_c = np.bincount(aa_idx[m_f], minlength=20).astype(np.float64)
                p_aa = aa_c / aa_c.sum()
                top_sh = float(p_aa.max())
                ent = float(-np.sum(p_aa[p_aa > 0] * np.log2(p_aa[p_aa > 0])))
                if top_sh >= 0.90:
                    n_aa90 += 1

                # Signed Cohen's d across all 5 AA+Fold residualized observables
                y1, y0 = Y_resid[m_f], Y_resid[~m_f]
                sp = np.sqrt(((n1 - 1) * y1.var(axis=0, ddof=1) + (n0 - 1) * y0.var(axis=0, ddof=1)) / max(n1 + n0 - 2, 1)) + 1e-8
                d_vec = (y1.mean(axis=0) - y0.mean(axis=0)) / sp
                best_p = int(np.argmax(np.abs(d_vec)))
                best_d_signed = float(d_vec[best_p])
                best_abs = abs(best_d_signed)

                # Permutation null Cohen's d
                yn1, yn0 = Y_null[m_f], Y_null[~m_f]
                spn = np.sqrt(((n1 - 1) * yn1.var(axis=0, ddof=1) + (n0 - 1) * yn0.var(axis=0, ddof=1)) / max(n1 + n0 - 2, 1)) + 1e-8
                dn_abs = float(np.max(np.abs((yn1.mean(axis=0) - yn0.mean(axis=0)) / spn)))

                if best_abs >= 0.50:
                    n_strong += 1
                if dn_abs >= 0.50:
                    n_strong_null += 1

                d_vals.append(best_abs); d_null_vals.append(dn_abs); ent_vals.append(ent); top_aa_vals.append(top_sh)
                if fi < d_in:
                    pref_d.append(best_abs); pref_ent.append(ent); pref_top.append(top_sh)
                else:
                    tail_d.append(best_abs); tail_ent.append(ent); tail_top.append(top_sh)

                # Strict Cross-Fold Spotlight filter: n_folds >= 5, n_active >= 30, max_single_fold_share < 0.45!
                if "Orth_Matryoshka" in tag and n1 >= 30:
                    fc = np.bincount(fold_int[m_f], minlength=len(unique_folds))
                    n_fl = int(np.sum(fc > 0))
                    max_fsh = float(fc.max() / n1)
                    if n_fl >= 5 and max_fsh < 0.45:
                        top_folds_str = "; ".join(f"{unique_folds[i]}({fc[i]})" for i in np.argsort(fc)[::-1][:4] if fc[i] > 0)
                        cand_spot.append({
                            "scale": scale_name, "architecture": tag, "latent_id": int(fi),
                            "tier": "prefix_1x" if fi < d_in else "tail_8x",
                            "property": props[best_p],
                            "signed_d_resid_aa_fold": round(best_d_signed, 3),
                            "abs_d_resid_aa_fold": round(best_abs, 3),
                            "n_active": n1, "n_folds_active": n_fl,
                            "max_single_fold_share": round(max_fsh, 3),
                            "top_aa_share": round(top_sh, 3),
                            "aa_entropy_bits": round(ent, 3),
                            "top_folds": top_folds_str,
                        })

            n_val = len(valid_idx)
            arch_out[tag] = {
                "n_valid_ge10": n_val,
                "frac_aa_pure_ge90_pct": round(100.0 * n_aa90 / max(n_val, 1), 2),
                "n_strong_pure_3d_d_ge05": n_strong,
                "frac_strong_pure_3d_pct": round(100.0 * n_strong / max(n_val, 1), 2),
                "perm_null_strong_pure_3d_pct": round(100.0 * n_strong_null / max(n_val, 1), 2),
                "aa_entropy_bits": {
                    "n_pref": len(pref_ent), "n_tail": len(tail_ent),
                    "all_med": round(float(np.median(ent_vals)), 4),
                    "pref_med": round(float(np.median(pref_ent)), 4),
                    "tail_med": round(float(np.median(tail_ent)), 4),
                    "mw_p": float(mannwhitneyu(pref_ent, tail_ent).pvalue),
                },
                "top_aa_share": {
                    "n_pref": len(pref_top), "n_tail": len(tail_top),
                    "all_med": round(float(np.median(top_aa_vals)), 4),
                    "pref_med": round(float(np.median(pref_top)), 4),
                    "tail_med": round(float(np.median(tail_top)), 4),
                    "mw_p": float(mannwhitneyu(pref_top, tail_top).pvalue),
                },
                "aa_fold_resid_3d_cohens_d": {
                    "n_pref": len(pref_d), "n_tail": len(tail_d),
                    "all_med": round(float(np.median(d_vals)), 4),
                    "null_med": round(float(np.median(d_null_vals)), 4),
                    "pref_med": round(float(np.median(pref_d)), 4),
                    "tail_med": round(float(np.median(tail_d)), 4),
                    "mw_p": float(mannwhitneyu(pref_d, tail_d).pvalue),
                },
            }
            print(f"  {scale_name} {tag:22s}: active={n_val:4d}, AA>=90%={arch_out[tag]['frac_aa_pure_ge90_pct']:4.2f}%, "
                  f"Pure3D(|d|>=0.5)={arch_out[tag]['frac_strong_pure_3d_pct']:5.1f}% (Null={arch_out[tag]['perm_null_strong_pure_3d_pct']:4.1f}%), "
                  f"med |d|={arch_out[tag]['aa_fold_resid_3d_cohens_d']['all_med']:.3f} (pref={arch_out[tag]['aa_fold_resid_3d_cohens_d']['pref_med']:.3f}/tail={arch_out[tag]['aa_fold_resid_3d_cohens_d']['tail_med']:.3f}, p={arch_out[tag]['aa_fold_resid_3d_cohens_d']['mw_p']:.2e})")

            # Keep top 20 strict cross-fold spotlights sorted by |d_resid|
            cand_spot.sort(key=lambda r: r["abs_d_resid_aa_fold"], reverse=True)
            spotlights.extend(cand_spot[:20])

        return {"architectures": arch_out, "verified_cross_fold_spotlights": spotlights}

    s150 = profile_scale("ESM2_150M_L27", "facebook/esm2_t30_150M_UR50D", 27, P2_CKPT / "esm2_150M_L27_p1_3seed_checkpoints.pt", False)
    s650 = profile_scale("ESM2_650M_L30", "facebook/esm2_t33_650M_UR50D", 30, P2_CKPT / "esm2_650M_L30_p2_3seed_checkpoints.pt", True)

    # Select diverse top verified cross-fold switches (spanning burial, lr_contacts_8a, helix, strand, plddt!)
    all_spot = s150["verified_cross_fold_spotlights"] + s650["verified_cross_fold_spotlights"]
    pd.DataFrame(all_spot).to_csv(P2_RES / "p4_top_contextual_switches.csv", index=False)

    # Pick 7 crystal-clean spotlight rows across properties & both scales for Fig 4C & prose!
    def best_for(scale_sub, prop_sub, sign=None, min_folds=5):
        cands = [r for r in all_spot if r["scale"] == scale_sub and r["property"] == prop_sub and r["n_folds_active"] >= min_folds]
        if sign == "+":
            cands = [r for r in cands if r["signed_d_resid_aa_fold"] > 0]
        elif sign == "-":
            cands = [r for r in cands if r["signed_d_resid_aa_fold"] < 0]
        return cands[0] if cands else None

    picked = []
    for args in [
        ("ESM2_650M_L30", "helix", "+", 5),
        ("ESM2_150M_L27", "helix", "+", 5),
        ("ESM2_650M_L30", "lr_contacts_8a", "+", 10),
        ("ESM2_150M_L27", "lr_contacts_8a", "+", 12),
        ("ESM2_650M_L30", "burial_10a", "+", 5),
        ("ESM2_150M_L27", "burial_10a", "+", 5),
        ("ESM2_650M_L30", "burial_10a", "-", 5),
        ("ESM2_650M_L30", "strand", "+", 5),
        ("ESM2_650M_L30", "plddt", None, 5),
    ]:
        hit = best_for(*args)
        if hit and hit not in picked:
            picked.append(hit)
    print("\n  Verified Strict Cross-Fold Spotlights (n_folds>=5, n_active>=30, max_fold_share<0.45):")
    for r in picked:
        print(f"    {r['scale']:13s} #{r['latent_id']:4d} | {r['property']:14s} d={r['signed_d_resid_aa_fold']:+.3f} | n={r['n_active']:3d} folds={r['n_folds_active']:2d}/15 maxSh={r['max_single_fold_share']:.2f}")

    p4_out = {
        "n_folds": len(fold_list),
        "n_residues": int(len(df)),
        "residualization": "OLS_on_AA_plus_protein_id_exact_within_fold_and_within_AA",
        "spotlight_filter": "n_folds_active>=5, n_active>=30, max_single_fold_share<0.45",
        "folds": [f["dms_id"] for f in fold_list],
        "fold_metadata_and_5mer_audit": audit_15,
        "scales": {"ESM2_150M_L27": s150, "ESM2_650M_L30": s650},
        "curated_fig4c_spotlights": picked,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    (P2_RES / "p4_15fold_biophysical_atlas.json").write_text(json.dumps(p4_out, indent=2, allow_nan=False), encoding="utf-8")
    return p4_out


# ==============================================================================
# R4: STAGE P5 ZERO-LEAKAGE FOLD-AVERAGED UNSEEN-POSITION FIX + FULL-DICT SPARSE
# ==============================================================================
@torch.no_grad()
def run_r4_p5_clean_dms_fix(device: torch.device) -> dict:
    print("\n================ R4: STAGE P5 ZERO-LEAKAGE FOLD-AVG UNSEEN-POSITION + LOFO + FULL-DICT ================")
    t0 = time.time()
    model_name = "facebook/esm2_t33_650M_UR50D"
    ckpt = torch.load(P2_CKPT / "esm2_650M_L30_p2_3seed_checkpoints.pt", map_location="cpu", weights_only=False)
    d_model, d_sae, top_k = int(ckpt["d_model"]), int(ckpt["d_sae"]), int(ckpt["top_k"])
    mu_tr = torch.tensor(ckpt["mu_tr"][0], device=device, dtype=torch.float32)
    Q_nuis = torch.tensor(ckpt["Q_nuis"], device=device, dtype=torch.float32)

    sae_orth = p2mod.SingleSeedSAE650M(d_model, d_sae, top_k, 42, matryoshka=True).to(device).eval()
    sae_orth.load_state_dict(ckpt["seed0_state_dicts"]["Orth_Matryoshka_650M"], strict=True)
    ns_orth = float(ckpt["metrics"]["Orth_Matryoshka_650M"]["norm_scale"])

    sae_raw = p2mod.SingleSeedSAE650M(d_model, d_sae, top_k, 42, matryoshka=True).to(device).eval()
    sae_raw.load_state_dict(ckpt["seed0_state_dicts"]["Raw_Matryoshka_650M"], strict=True)
    ns_raw = float(ckpt["metrics"]["Raw_Matryoshka_650M"]["norm_scale"])

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, torch_dtype=torch.float16, local_files_only=True).to(device).eval()
    layer = model.esm.encoder.layer[30]
    aa_tok_ids = torch.tensor([tokenizer.convert_tokens_to_ids(a) for a in AA_LIST], device=device)

    def capture_batch(seqs: List[str]):
        tok = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=514).to(device)
        cache = {}
        hnd = layer.register_forward_hook(lambda _m, _i, o: cache.setdefault("h", (o[0] if isinstance(o, tuple) else o).detach()))
        try:
            lg = model(input_ids=tok.input_ids, attention_mask=tok.attention_mask).logits.detach().float()
        finally:
            hnd.remove()
        return lg, cache["h"]

    rng = np.random.default_rng(2027)
    z_ref = zipfile.ZipFile(r2.STAGE2B_ZIP)
    ref_df = pd.read_csv(z_ref.open("Stage-2B Ablation Results/cache/DMS_substitutions_reference.csv"))
    ref_map = {row["DMS_id"]: row for _, row in ref_df.iterrows()}
    z_dms = zipfile.ZipFile(p0.PG_DMS_ZIP)
    dms_names = {Path(n).name: n for n in z_dms.namelist() if n.endswith(".csv")}

    fold_data = {}
    for dms_id, short in p4mod.FIFTEEN_FOLDS:
        row_r = ref_map[dms_id]
        wt_seq = str(row_r["target_seq"]).strip()
        L = len(wt_seq)
        df_m = pd.read_csv(z_dms.open(dms_names[str(row_r["DMS_filename"])]))
        singles = df_m[~df_m["mutant"].astype(str).str.contains(":", na=False)].copy()
        valid = []
        for _, mr in singles.iterrows():
            mstr = str(mr["mutant"]).strip()
            if len(mstr) < 3:
                continue
            w_a, m_a = mstr[0], mstr[-1]
            try:
                p0_i = int(mstr[1:-1]) - 1
            except ValueError:
                continue
            if 0 <= p0_i < L and wt_seq[p0_i] == w_a and m_a in AA_TO_IDX and m_a != w_a and np.isfinite(float(mr["DMS_score"])):
                valid.append((p0_i, w_a, m_a, wt_seq[:p0_i] + m_a + wt_seq[p0_i + 1 :], float(mr["DMS_score"])))
        n_take = min(350, len(valid))
        sel = rng.choice(len(valid), size=n_take, replace=False)
        chosen = [valid[i] for i in sel]

        lg_wt, h_wt16 = capture_batch([wt_seq])
        h_wt = h_wt16[0, 1 : 1 + L].float()
        lg_wt_aa = lg_wt[0, 1 : 1 + L, :][:, aa_tok_ids]

        dh_l, zo1_l, zof_l, zr1_l, zs_l, pos_l, y_l = [], [], [], [], [], [], []
        for st in range(0, n_take, 8):
            ch = chosen[st : st + 8]
            _, h_b16 = capture_batch([x[3] for x in ch])
            hw_c = torch.stack([h_wt[x[0]] for x in ch])
            hm_c = torch.stack([h_b16[bi, 1 + x[0]].float() for bi, x in enumerate(ch)])
            dh_c = hm_c - hw_c
            hw_cent = hw_c - mu_tr.unsqueeze(0)
            hm_cent = hm_c - mu_tr.unsqueeze(0)
            hw_o = hw_cent - (hw_cent @ Q_nuis) @ Q_nuis.T
            hm_o = hm_cent - (hm_cent @ Q_nuis) @ Q_nuis.T
            dz_o_full = (sae_orth.encode(hm_o / ns_orth) - sae_orth.encode(hw_o / ns_orth))
            dz_r_1x = (sae_raw.encode(hm_cent / ns_raw) - sae_raw.encode(hw_cent / ns_raw))[:, :d_model]
            dh_l.append(dh_c.cpu().numpy())
            zo1_l.append(dz_o_full[:, :d_model].cpu().numpy())
            zof_l.append(dz_o_full.cpu().numpy().astype(np.float32))
            zr1_l.append(dz_r_1x.cpu().numpy())
            for p0_i, w_a, m_a, _ms, sc in ch:
                zs_l.append(float((lg_wt_aa[p0_i, AA_TO_IDX[m_a]] - lg_wt_aa[p0_i, AA_TO_IDX[w_a]]).item()))
                pos_l.append(p0_i); y_l.append(sc)

        DH = np.concatenate(dh_l, axis=0)
        X_pn = DH @ Q_nuis.cpu().numpy()
        X_o1 = np.concatenate(zo1_l, axis=0)
        X_of = np.concatenate(zof_l, axis=0)
        X_r1 = np.concatenate(zr1_l, axis=0)
        X_co = np.hstack([X_pn, X_o1])
        y_arr = np.array(y_l, dtype=np.float64)
        zs_arr = np.array(zs_l, dtype=np.float64)
        fold_data[dms_id] = {
            "short": short, "n": n_take, "n_pos": int(len(np.unique(pos_l))),
            "y": y_arr, "y_z": (y_arr - y_arr.mean()) / (y_arr.std() + 1e-8),
            "zs": zs_arr, "zs_z": (zs_arr - zs_arr.mean()) / (zs_arr.std() + 1e-8),
            "pos": np.array(pos_l, dtype=np.int64),
            "P_nuis": X_pn, "Raw_Mat": X_r1, "Orth_Mat": X_o1,
            "Orth_Mat_Full": X_of, "Coupled_Orth": X_co, "Dense_L30": DH,
        }

    del model, sae_orth, sae_raw
    gc.collect(); torch.cuda.empty_cache()

    def fit_fold_avg_group_ridge(X: np.ndarray, y: np.ndarray, zs: np.ndarray, groups: np.ndarray) -> Tuple[float, float, float]:
        """ZERO-LEAKAGE fold-averaged Spearman rho: zero feature weight guarantees EXACT Delta rho = 0.0000!"""
        gkf = GroupKFold(n_splits=5)
        alphas = [1e2, 1e3, 1e4, 1e5, 1e6, 1e9]
        r_bases, r_preds = [], []
        for tr, te in gkf.split(X, y, groups):
            z_tr, y_tr = zs[tr], y[tr]
            # Enforce non-negative slope when calibrating zero-shot so zero-weight fallback preserves exact ZS order!
            slope = max(float(np.cov(z_tr, y_tr)[0, 1] / (np.var(z_tr) + 1e-8)), 1e-6)
            inter = float(y_tr.mean() - slope * z_tr.mean())
            base_tr = slope * z_tr + inter
            base_te = slope * zs[te] + inter
            res_tr = y_tr - base_tr

            # Drop dead columns within train fold to keep full-10,240D ridge fast & clean
            sd = X[tr].std(axis=0)
            keep = sd > 1e-6
            Xtr_s = (X[tr][:, keep] - X[tr][:, keep].mean(axis=0, keepdims=True)) / sd[keep][None, :]
            Xte_s = (X[te][:, keep] - X[tr][:, keep].mean(axis=0, keepdims=True)) / sd[keep][None, :]

            inner_gkf = GroupKFold(n_splits=3)
            best_a, best_r = 1e9, -2.0
            for a in alphas:
                if a >= 1e8:
                    r_in = float(np.mean([spearmanr(base_tr[iva], y_tr[iva]).correlation for _, iva in inner_gkf.split(Xtr_s, res_tr, groups[tr])]))
                else:
                    rs_i = []
                    for itr, iva in inner_gkf.split(Xtr_s, res_tr, groups[tr]):
                        mdl = Ridge(alpha=a, solver="lsqr", max_iter=150)
                        mdl.fit(Xtr_s[itr], res_tr[itr])
                        rs_i.append(float(spearmanr(base_tr[iva] + mdl.predict(Xtr_s[iva]), y_tr[iva]).correlation))
                    r_in = float(np.nanmean(rs_i))
                if np.isfinite(r_in) and r_in > best_r:
                    best_r, best_a = r_in, a

            rb = float(spearmanr(zs[te], y[te]).correlation)
            if best_a >= 1e8:
                rp = rb  # EXACT 0.0000 delta when zero residual weight selected!
            else:
                mdl = Ridge(alpha=best_a, solver="lsqr", max_iter=200)
                mdl.fit(Xtr_s, res_tr)
                rp = float(spearmanr(base_te + mdl.predict(Xte_s), y[te]).correlation)
            r_bases.append(rb); r_preds.append(rp)
        mb, mp = float(np.mean(r_bases)), float(np.mean(r_preds))
        return mb, mp, mp - mb

    methods = ["P_nuis", "Raw_Mat", "Orth_Mat", "Orth_Mat_Full", "Coupled_Orth", "Dense_L30"]
    per_fold_rows = []
    dms_ids = [d for d, _ in p4mod.FIFTEEN_FOLDS]

    for dms_id in dms_ids:
        fd = fold_data[dms_id]
        row = {
            "dms_id": dms_id, "short": fd["short"], "n": fd["n"], "n_pos": fd["n_pos"],
            "zs_rho_global": round(float(spearmanr(fd["zs"], fd["y"]).correlation), 4),
        }
        for m in methods:
            rb, rp, dl = fit_fold_avg_group_ridge(fd[m], fd["y"], fd["zs"], fd["pos"])
            row["zs_rho_posfold_avg"] = round(rb, 4)
            row[f"pos_rho_{m}"] = round(rp, 4)
            row[f"pos_delta_{m}"] = round(dl, 4)

        # LOFO: train on 14 folds, evaluate zero-shot on held-out fold!
        for m in methods:
            X_tr = np.vstack([fold_data[o][m] for o in dms_ids if o != dms_id])
            y_tr = np.concatenate([fold_data[o]["y_z"] for o in dms_ids if o != dms_id])
            z_tr = np.concatenate([fold_data[o]["zs_z"] for o in dms_ids if o != dms_id])
            slope = max(float(np.cov(z_tr, y_tr)[0, 1] / (np.var(z_tr) + 1e-8)), 1e-6)
            inter = float(y_tr.mean() - slope * z_tr.mean())
            res_tr = y_tr - (slope * z_tr + inter)
            sd = X_tr.std(axis=0)
            keep = sd > 1e-6
            Xtr_s = (X_tr[:, keep] - X_tr[:, keep].mean(axis=0, keepdims=True)) / sd[keep][None, :]
            Xte_s = (fd[m][:, keep] - X_tr[:, keep].mean(axis=0, keepdims=True)) / sd[keep][None, :]
            mdl = Ridge(alpha=5e4 if m != "Orth_Mat_Full" else 2e5, solver="lsqr", max_iter=200)
            mdl.fit(Xtr_s, res_tr)
            pred_te = (slope * fd["zs_z"] + inter) + mdl.predict(Xte_s)
            r_lofo = float(spearmanr(pred_te, fd["y"]).correlation)
            r_zs = float(spearmanr(fd["zs"], fd["y"]).correlation)
            row[f"lofo_rho_{m}"] = round(r_lofo, 4)
            row[f"lofo_delta_{m}"] = round(r_lofo - r_zs, 4)

        per_fold_rows.append(row)
        print(f"  {fd['short']:18s}: ZS={row['zs_rho_global']:.3f} | Pos(PN={row['pos_delta_P_nuis']:+.3f} RM={row['pos_delta_Raw_Mat']:+.3f} OM={row['pos_delta_Orth_Mat']:+.3f} OMF={row['pos_delta_Orth_Mat_Full']:+.3f} CO={row['pos_delta_Coupled_Orth']:+.3f} DN={row['pos_delta_Dense_L30']:+.3f}) | LOFO(CO={row['lofo_delta_Coupled_Orth']:+.3f} RM={row['lofo_delta_Raw_Mat']:+.3f})")

    df5 = pd.DataFrame(per_fold_rows)
    df5.to_csv(P2_RES / "p5_15fold_per_fold.csv", index=False)

    def summarize(prefix: str):
        p_raws = [safe_wilcoxon(df5[f"{prefix}{m}"].to_numpy()) for m in methods]
        p_holms = holm_adjust(p_raws)
        res = {}
        for i, m in enumerate(methods):
            arr = df5[f"{prefix}{m}"].to_numpy()
            q25, q75 = np.percentile(arr, [25, 75])
            res[m] = {
                "mean_delta": round(float(np.mean(arr)), 4),
                "median_delta": round(float(np.median(arr)), 4),
                "iqr": [round(float(q25), 4), round(float(q75), 4)],
                "wins_of_15": int(np.sum(arr > 0)),
                "wilcoxon_p_raw": round(p_raws[i], 6),
                "wilcoxon_p_holm": p_holms[i],
            }
        for a, b in [("Orth_Mat", "Raw_Mat"), ("Coupled_Orth", "Raw_Mat"), ("Orth_Mat_Full", "Raw_Mat")]:
            diff = df5[f"{prefix}{a}"].to_numpy() - df5[f"{prefix}{b}"].to_numpy()
            res[f"{a}_minus_{b}"] = {
                "mean_diff": round(float(np.mean(diff)), 4),
                "median_diff": round(float(np.median(diff)), 4),
                "wins_of_15": int(np.sum(diff > 0)),
                "wilcoxon_p": round(safe_wilcoxon(diff), 6),
            }
        return res

    p5_out = {
        "model": model_name, "layer": 30, "n_folds": len(per_fold_rows),
        "total_variants": int(df5["n"].sum()),
        "mean_zs_rho_global": round(float(df5["zs_rho_global"].mean()), 4),
        "pos_holdout_protocol": "zero_leakage_fold_averaged_5fold_GroupKFold_exact_zero_fallback",
        "summary": {
            "pos_holdout_15fold": summarize("pos_delta_"),
            "lofo_transfer_15fold": summarize("lofo_delta_"),
        },
        "per_fold": per_fold_rows,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    (P2_RES / "p5_15fold_dms_generalization.json").write_text(json.dumps(p5_out, indent=2, allow_nan=False), encoding="utf-8")
    print("\n  === P5 Clean Fold-Averaged Summary ===")
    print(" ", json.dumps(p5_out["summary"], indent=2))
    return p5_out


def main():
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backup_round1_files()
    train_seqs = json.loads((P2_CKPT / "swissprot_p1_corpus.json").read_text(encoding="utf-8"))["train_sequences"]
    eval_seqs = r2.load_eval_sequences()
    print(f"Loaded {len(train_seqs)} train seqs & {len(eval_seqs)} frozen eval seqs on {device}.")

    p3_path = P2_RES / "p3_multifamily_all_layer_ucurve.json"
    p3_cached = json.loads(p3_path.read_text(encoding="utf-8")) if p3_path.exists() else {}
    if p3_cached.get("protocol") == "strictly_out_of_sample_train300_eval150_with_Prand_and_input_embeddings":
        print("Loaded freshly computed R1 out-of-sample P3 + ESM-C causal sweep from disk.")
        r1 = p3_cached
    else:
        r1 = run_r1_oos_wcurve_and_esmc_causal(device, train_seqs, eval_seqs)
    r2_res = run_r2_symmetric_allostery_and_controls(device, eval_seqs)
    r3 = run_r3_p4_within_fold_atlas_and_15fold_audit(device, train_seqs)
    r4 = run_r4_p5_clean_dms_fix(device)

    combined = {
        "r1_oos_wcurve_and_esmc_causal": r1,
        "r2_symmetric_allostery_and_controls": r2_res,
        "r3_p4_within_fold_atlas": r3,
        "r4_p5_clean_dms": r4,
        "total_repair_elapsed_sec": round(time.time() - t_all, 1),
    }
    out_p = P2_RES / "round2_lab_in_the_loop_repairs.json"
    out_p.write_text(json.dumps(combined, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nALL ROUND-2 LAB-IN-THE-LOOP REPAIRS COMPLETE in {time.time() - t_all:.1f}s -> {out_p}")


if __name__ == "__main__":
    main()
