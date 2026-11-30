#!/usr/bin/env python3
"""
Paper 2 — Experiment P5: Strict Unseen-Position & Leave-One-Fold-Out DMS Generalization Across 15 Folds.

Tests whether de-alphabetized Layer-30 ESM-2 650M (`Orth_Matryoshka_650M`) and Layer-27 ESM-2 150M
(`Orth_Matryoshka`) contextual representations overcome the 0/12 unseen-position bottleneck found
in Paper 1's unprojected mid-layer audit!

Evaluates across ALL 15 strictly non-homologous ProteinGym folds (up to 350 single mutants per fold
= ~5,250 real wet-lab DMS measurements):
  1. **Zero-Shot Baseline:** Native ESM-2 unmasked mutant-minus-WT log-odds at mutated site.
  2. **Strict 5-Fold Unseen-Position Holdout (GroupKFold by residue position!):**
     Residual Ridge probes (inner-CV tuned alpha including exact-zero fallback when alpha=inf!)
     predicting DMS residual above calibrated zero-shot ESM-2 using:
       - `P_nuis_only` (rank-105 lexical/positional baseline)
       - `Raw_Matryoshka` (unprojected SAE delta features)
       - `Orth_Matryoshka` (pure (I - P_nuis) SAE delta features)
       - `Coupled_Pnuis_plus_OrthMat` (combined P_nuis + Orth_Matryoshka!)
       - `Dense_L30` (full 1,280D dense hidden delta ceiling)
  3. **Strict Leave-One-Fold-Out (LOFO) Zero-Shot Transfer:**
     Train a single universal Ridge regressor on 14 folds (standardized DMS scores) using
     `P_nuis_only`, `Raw_Matryoshka`, `Orth_Matryoshka`, `Coupled`, and `Dense`, and evaluate
     ZERO-SHOT on the 15th completely unseen protein fold!
  4. Exact paired Wilcoxon signed-rank tests + Holm-Bonferroni correction across the 15 folds!

Outputs:
  results/p5_15fold_dms_generalization.json
  results/p5_15fold_per_fold.csv
"""
from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from transformers import AutoTokenizer, EsmForMaskedLM

ROOT = Path(r"H:\Projects\Research\Mech Interpretabil;ity of Biological FM\Papers and Submissions\BICOB-2027")
P1_SCRIPTS = ROOT / "BICOB_2027_Final_Experiments" / "scripts"
P2_ROOT = ROOT / "Paper2_Beyond_Alphabet_Contextual_PLM_SAEs"
P2_SCRIPTS = P2_ROOT / "scripts"
P2_RES = P2_ROOT / "results"
P2_CKPT = P2_ROOT / "checkpoints"
P2_RES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P1_SCRIPTS))
sys.path.insert(0, str(P2_SCRIPTS))
import exp_round2_reviewer_repairs as r2
import exp_p0_go_nogo_probe as p0
import exp_p2_650m_l30_orth_sae_and_allostery as p2
import exp_p4_15fold_biophysical_atlas as p4

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {a: i for i, a in enumerate(AA_LIST)}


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


def fit_residual_group_ridge(X: np.ndarray, y: np.ndarray, zs: np.ndarray, groups: np.ndarray) -> Tuple[float, float, float]:
    """Strict 5-fold unseen-position GroupKFold predicting y above calibrated zero-shot zs."""
    gkf = GroupKFold(n_splits=5)
    alphas = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e9]  # 1e9 acts as near-zero residual fallback
    oof_pred = np.zeros_like(y, dtype=np.float64)
    oof_zs = np.zeros_like(y, dtype=np.float64)

    for tr, te in gkf.split(X, y, groups):
        # Fit simple linear calibration of zero-shot score on train fold only
        z_tr, y_tr = zs[tr], y[tr]
        slope = float(np.cov(z_tr, y_tr)[0, 1] / (np.var(z_tr) + 1e-8))
        inter = float(y_tr.mean() - slope * z_tr.mean())
        base_tr = slope * z_tr + inter
        base_te = slope * zs[te] + inter
        oof_zs[te] = base_te
        res_tr = y_tr - base_tr

        # Inner 3-fold GroupKFold alpha selection on train fold
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True) + 1e-6
        Xtr_s = (X[tr] - mu) / sd
        Xte_s = (X[te] - mu) / sd

        inner_gkf = GroupKFold(n_splits=3)
        best_a, best_r = 1e9, -2.0
        for a in alphas:
            if a >= 1e8:
                r_in = float(spearmanr(base_tr, y_tr).correlation)
            else:
                in_oof = np.zeros_like(res_tr)
                for itr, iva in inner_gkf.split(Xtr_s, res_tr, groups[tr]):
                    mdl = Ridge(alpha=a, solver="lsqr", max_iter=200)
                    mdl.fit(Xtr_s[itr], res_tr[itr])
                    in_oof[iva] = mdl.predict(Xtr_s[iva])
                r_in = float(spearmanr(base_tr + in_oof, y_tr).correlation)
            if np.isfinite(r_in) and r_in > best_r:
                best_r = r_in
                best_a = a

        if best_a >= 1e8:
            oof_pred[te] = base_te
        else:
            mdl = Ridge(alpha=best_a, solver="lsqr", max_iter=300)
            mdl.fit(Xtr_s, res_tr)
            oof_pred[te] = base_te + mdl.predict(Xte_s)

    rho_base = float(spearmanr(zs, y).correlation)
    rho_pred = float(spearmanr(oof_pred, y).correlation)
    return rho_base, rho_pred, rho_pred - rho_base


@torch.no_grad()
def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "facebook/esm2_t33_650M_UR50D"
    layer_idx = 30
    print(f"=== PAPER 2 P5: 15-Fold Unseen-Position & LOFO DMS Generalization (ESM-2 650M L30, {device}) ===")

    ckpt = torch.load(P2_CKPT / "esm2_650M_L30_p2_3seed_checkpoints.pt", map_location="cpu", weights_only=False)
    d_model, d_sae, top_k = int(ckpt["d_model"]), int(ckpt["d_sae"]), int(ckpt["top_k"])
    mu_tr = torch.tensor(ckpt["mu_tr"][0], device=device, dtype=torch.float32)
    Q_nuis = torch.tensor(ckpt["Q_nuis"], device=device, dtype=torch.float32)

    sae_orth = p2.SingleSeedSAE650M(d_model, d_sae, top_k, 42, matryoshka=True).to(device).eval()
    sae_orth.load_state_dict(ckpt["seed0_state_dicts"]["Orth_Matryoshka_650M"], strict=True)
    ns_orth = float(ckpt["metrics"]["Orth_Matryoshka_650M"]["norm_scale"])

    sae_raw = p2.SingleSeedSAE650M(d_model, d_sae, top_k, 42, matryoshka=True).to(device).eval()
    sae_raw.load_state_dict(ckpt["seed0_state_dicts"]["Raw_Matryoshka_650M"], strict=True)
    ns_raw = float(ckpt["metrics"]["Raw_Matryoshka_650M"]["norm_scale"])

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, torch_dtype=torch.float16, local_files_only=True).to(device).eval()
    layer = model.esm.encoder.layer[layer_idx]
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

    # Load up to 350 single mutants per fold across all 15 non-homologous folds!
    rng = np.random.default_rng(2027)
    z_ref = zipfile.ZipFile(r2.STAGE2B_ZIP)
    ref_df = pd.read_csv(z_ref.open("Stage-2B Ablation Results/cache/DMS_substitutions_reference.csv"))
    ref_map = {row["DMS_id"]: row for _, row in ref_df.iterrows()}
    z_dms = zipfile.ZipFile(p0.PG_DMS_ZIP)
    dms_names = {Path(n).name: n for n in z_dms.namelist() if n.endswith(".csv")}

    fold_data = {}
    for dms_id, short in p4.FIFTEEN_FOLDS:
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

        # Extract delta features in batches of 8
        dh_list, zs_list, pos_list, y_list = [], [], [], []
        z_orth_list, z_raw_list = [], []
        for st in range(0, n_take, 8):
            ch = chosen[st : st + 8]
            lg_b, h_b16 = capture_batch([x[3] for x in ch])
            hw_c = torch.stack([h_wt[x[0]] for x in ch])
            hm_c = torch.stack([h_b16[bi, 1 + x[0]].float() for bi, x in enumerate(ch)])
            dh_c = hm_c - hw_c  # [B, 1280]

            # Encode in Orth_Matryoshka (prefix 1x = 1,280 dims -> compact & ordered!) & Raw_Matryoshka (1x = 1,280)
            hw_cent = hw_c - mu_tr.unsqueeze(0)
            hm_cent = hm_c - mu_tr.unsqueeze(0)
            hw_o = hw_cent - (hw_cent @ Q_nuis) @ Q_nuis.T
            hm_o = hm_cent - (hm_cent @ Q_nuis) @ Q_nuis.T
            dz_o = (sae_orth.encode(hm_o / ns_orth) - sae_orth.encode(hw_o / ns_orth))[:, :d_model]  # [B, 1280]
            dz_r = (sae_raw.encode(hm_cent / ns_raw) - sae_raw.encode(hw_cent / ns_raw))[:, :d_model]

            dh_list.append(dh_c.cpu().numpy())
            z_orth_list.append(dz_o.cpu().numpy())
            z_raw_list.append(dz_r.cpu().numpy())
            for bi, (p0_i, w_a, m_a, _ms, sc) in enumerate(ch):
                wi, mi = AA_TO_IDX[w_a], AA_TO_IDX[m_a]
                # Unmasked mutant-minus-WT log-odds at mutated position (also WT log-odds!)
                zs_wt = float((lg_wt_aa[p0_i, mi] - lg_wt_aa[p0_i, wi]).item())
                zs_list.append(zs_wt)
                pos_list.append(p0_i)
                y_list.append(sc)

        DH = np.concatenate(dh_list, axis=0)
        Q_np = Q_nuis.cpu().numpy()
        X_pnuis = DH @ Q_np                      # [N, 105] compact nuisance coordinates!
        X_orth_1x = np.concatenate(z_orth_list, axis=0)   # [N, 1280] Orth_Matryoshka 1x prefix!
        X_raw_1x = np.concatenate(z_raw_list, axis=0)     # [N, 1280] Raw_Matryoshka 1x prefix!
        X_coupled = np.hstack([X_pnuis, X_orth_1x])       # [N, 1385] Coupled P_nuis + Orth_Matryoshka!
        y_arr = np.array(y_list, dtype=np.float64)
        zs_arr = np.array(zs_list, dtype=np.float64)
        pos_arr = np.array(pos_list, dtype=np.int64)

        # Standardize y within fold for LOFO transfer
        y_z = (y_arr - y_arr.mean()) / (y_arr.std() + 1e-8)
        zs_z = (zs_arr - zs_arr.mean()) / (zs_arr.std() + 1e-8)

        fold_data[dms_id] = {
            "short": short, "n": n_take, "n_pos": int(len(np.unique(pos_arr))),
            "y": y_arr, "y_z": y_z, "zs": zs_arr, "zs_z": zs_z, "pos": pos_arr,
            "P_nuis": X_pnuis, "Raw_Mat": X_raw_1x, "Orth_Mat": X_orth_1x,
            "Coupled_Orth": X_coupled, "Dense_L30": DH,
        }
        print(f"  Extracted {short:18s}: n={n_take}, unique_pos={len(np.unique(pos_arr)):3d}, zero-shot rho={spearmanr(zs_arr, y_arr).correlation:+.3f}")

    del model, sae_orth, sae_raw
    torch.cuda.empty_cache()

    # 1. Strict 5-Fold Unseen-Position Holdout per fold
    methods = ["P_nuis", "Raw_Mat", "Orth_Mat", "Coupled_Orth", "Dense_L30"]
    per_fold_rows = []
    print("\n--- Part 1: Strict 5-Fold Unseen-Position Holdout (Delta Spearman vs Zero-Shot ESM-2 650M) ---")
    for dms_id, short in p4.FIFTEEN_FOLDS:
        fd = fold_data[dms_id]
        row = {"dms_id": dms_id, "short": short, "n": fd["n"], "n_pos": fd["n_pos"]}
        for m in methods:
            rb, rp, dr = fit_residual_group_ridge(fd[m], fd["y"], fd["zs"], fd["pos"])
            row["zs_rho"] = round(rb, 4)
            row[f"pos_rho_{m}"] = round(rp, 4)
            row[f"pos_delta_{m}"] = round(dr, 4)
        per_fold_rows.append(row)
        print(
            f"  {short:18s} | ZS={row['zs_rho']:+.3f} | Δpos: P_nuis={row['pos_delta_P_nuis']:+.3f} | "
            f"RawMat={row['pos_delta_Raw_Mat']:+.3f} | OrthMat={row['pos_delta_Orth_Mat']:+.3f} | "
            f"Coupled={row['pos_delta_Coupled_Orth']:+.3f} | Dense={row['pos_delta_Dense_L30']:+.3f}"
        )

    # 2. Strict Leave-One-Fold-Out (LOFO) Zero-Shot Cross-Protein Transfer!
    print("\n--- Part 2: Strict Leave-One-Fold-Out (LOFO) Cross-Protein Transfer ---")
    all_ids = [d for d, _ in p4.FIFTEEN_FOLDS]
    for ri, dms_id in enumerate(all_ids):
        fd_te = fold_data[dms_id]
        tr_ids = [d for d in all_ids if d != dms_id]
        y_tr = np.concatenate([fold_data[d]["y_z"] for d in tr_ids])
        zs_tr = np.concatenate([fold_data[d]["zs_z"] for d in tr_ids])
        res_tr = y_tr - zs_tr
        for m in methods:
            X_tr = np.concatenate([fold_data[d][m] for d in tr_ids], axis=0)
            X_te = fd_te[m]
            mu = X_tr.mean(axis=0, keepdims=True)
            sd = X_tr.std(axis=0, keepdims=True) + 1e-6
            mdl = Ridge(alpha=1e4, solver="lsqr", max_iter=300)
            mdl.fit((X_tr - mu) / sd, res_tr)
            pred_te = fd_te["zs_z"] + mdl.predict((X_te - mu) / sd)
            r_lofo = float(spearmanr(pred_te, fd_te["y_z"]).correlation)
            r_zs = float(spearmanr(fd_te["zs_z"], fd_te["y_z"]).correlation)
            per_fold_rows[ri][f"lofo_rho_{m}"] = round(r_lofo, 4)
            per_fold_rows[ri][f"lofo_delta_{m}"] = round(r_lofo - r_zs, 4)
        r = per_fold_rows[ri]
        print(
            f"  {fd_te['short']:18s} | ΔLOFO: P_nuis={r['lofo_delta_P_nuis']:+.3f} | "
            f"RawMat={r['lofo_delta_Raw_Mat']:+.3f} | OrthMat={r['lofo_delta_Orth_Mat']:+.3f} | "
            f"Coupled={r['lofo_delta_Coupled_Orth']:+.3f} | Dense={r['lofo_delta_Dense_L30']:+.3f}"
        )

    # Paired Wilcoxon tests + Holm correction across 15 folds!
    df_out = pd.DataFrame(per_fold_rows)
    summary = {"pos_holdout_15fold": {}, "lofo_transfer_15fold": {}}
    for mode_key, pref in [("pos_holdout_15fold", "pos_delta_"), ("lofo_transfer_15fold", "lofo_delta_")]:
        raw_ps = []
        for m in methods:
            vals = df_out[f"{pref}{m}"].to_numpy()
            nz = vals[np.abs(vals) > 1e-9]
            p_w = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
            raw_ps.append(p_w)
            summary[mode_key][m] = {
                "mean_delta": round(float(vals.mean()), 4),
                "median_delta": round(float(np.median(vals)), 4),
                "wins_of_15": int((vals > 0).sum()),
                "wilcoxon_p_raw": round(p_w, 6),
            }
        holm_ps = holm_adjust(raw_ps)
        for m, hp in zip(methods, holm_ps):
            summary[mode_key][m]["wilcoxon_p_holm"] = hp

    # Direct paired comparison: Orth_Mat & Coupled_Orth vs Raw_Mat!
    for mode_key, pref in [("pos_holdout_15fold", "pos_delta_"), ("lofo_transfer_15fold", "lofo_delta_")]:
        for lhs, rhs in [("Orth_Mat", "Raw_Mat"), ("Coupled_Orth", "Raw_Mat"), ("Orth_Mat", "P_nuis")]:
            diff = df_out[f"{pref}{lhs}"].to_numpy() - df_out[f"{pref}{rhs}"].to_numpy()
            nz = diff[np.abs(diff) > 1e-9]
            p_cmp = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
            summary[mode_key][f"{lhs}_minus_{rhs}"] = {
                "mean_diff": round(float(diff.mean()), 4),
                "median_diff": round(float(np.median(diff)), 4),
                "wins_of_15": int((diff > 0).sum()),
                "wilcoxon_p": round(p_cmp, 6),
            }

    out = {
        "model": model_name, "layer": layer_idx, "n_folds": len(p4.FIFTEEN_FOLDS),
        "total_variants": int(df_out["n"].sum()),
        "summary": summary,
        "per_fold": per_fold_rows,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    (P2_RES / "p5_15fold_dms_generalization.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    df_out.to_csv(P2_RES / "p5_15fold_per_fold.csv", index=False)

    print("\n" + "=" * 74)
    print("P5 15-FOLD GENERALIZATION SUMMARY:", json.dumps(summary, indent=2))
    print(f"P5 COMPLETE IN {out['total_elapsed_sec']}s!")
    print("=" * 74)


if __name__ == "__main__":
    main()
