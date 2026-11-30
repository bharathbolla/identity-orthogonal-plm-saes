#!/usr/bin/env python3
"""
Paper 2 — Experiment P1b: ESM-2 650M Multi-Depth Nuisance & Contextual Sweep (FP16 on GTX 1080 8GB).

Uses locally cached `facebook/esm2_t33_650M_UR50D` (33 layers, d=1,280; ~1.3 GB weights in FP16,
<3.5 GB peak VRAM on GTX 1080!) across 4 relative depths:
  - Layer  8 (~25% depth)
  - Layer 17 (~50% depth)
  - Layer 25 (~75% depth)
  - Layer 30 (~90% depth)

On each depth across 10 non-homologous ProteinGym folds + 3 length-matched gibberish controls:
  1. Fit exact orthonormal P_AA (rank 19) & full nuisance P_nuis (rank ~106) across all 150 frozen
     Swiss-Prot evaluation proteins (35,907 tokens).
  2. Measure native dense recovery, P_AA-only, P_nuis-only, conditional contextual gain
     Delta_ctx = Rec(dh) - Rec(P_nuis dh), rank-24 residual PCA-24 gain, and strictly off-site
     3D contact patching (|j-m| >= 6, d_Cb < 8A, zero center residue touched!).
  3. Also caches Layer-30 Swiss-Prot activations in FP16 if needed for downstream 650M Orth-SAE training.

Outputs:
  results/p1b_esm2_650m_depth_sweep.json
  results/p1b_esm2_650m_per_fold.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, EsmForMaskedLM

ROOT = Path(r"H:\Projects\Research\Mech Interpretabil;ity of Biological FM\Papers and Submissions\BICOB-2027")
P1_SCRIPTS = ROOT / "BICOB_2027_Final_Experiments" / "scripts"
P2_ROOT = ROOT / "Paper2_Beyond_Alphabet_Contextual_PLM_SAEs"
P2_SCRIPTS = P2_ROOT / "scripts"
P2_RES = P2_ROOT / "results"
P2_RES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P1_SCRIPTS))
sys.path.insert(0, str(P2_SCRIPTS))
import exp_round2_reviewer_repairs as r2
import exp_p0_go_nogo_probe as p0

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {a: i for i, a in enumerate(AA_LIST)}


@torch.no_grad()
def run_650m_layer(
    model: EsmForMaskedLM,
    tokenizer,
    layer_idx: int,
    folds: Dict[str, dict],
    eval_seqs: List[str],
    device: torch.device,
) -> dict:
    t0 = time.time()
    print(f"\n==================== ESM-2 650M FP16 SWEEP: Layer {layer_idx}/33 ====================")
    esm = model.esm
    layer = esm.encoder.layer[layer_idx]
    aa_tok_ids = torch.tensor([tokenizer.convert_tokens_to_ids(a) for a in AA_LIST], device=device)

    def capture_batch(seqs: List[str]):
        tok = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=514).to(device)
        cache = {}
        hnd = layer.register_forward_hook(lambda _m, _i, o: cache.setdefault("h", (o[0] if isinstance(o, tuple) else o).detach()))
        try:
            lg = model(input_ids=tok.input_ids, attention_mask=tok.attention_mask).logits.detach().float()
        finally:
            hnd.remove()
        return tok.attention_mask, lg, cache["h"]  # h stays fp16 on GPU for fast tail pass!

    def forward_tail_fp16(h_fp16: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        ext_mask, _ = esm._create_attention_masks(
            attention_mask=attn, encoder_attention_mask=None, embedding_output=h_fp16,
            encoder_hidden_states=None, past_key_values=None,
        )
        pos_ids = torch.arange(h_fp16.shape[1], device=h_fp16.device).unsqueeze(0)
        pos_emb = esm.rotary_embeddings(h_fp16, pos_ids)
        x = h_fp16
        for lyr in esm.encoder.layer[layer_idx + 1 :]:
            out = lyr(x, attention_mask=ext_mask, position_embeddings=pos_emb)
            x = out[0] if isinstance(out, tuple) else out
        if esm.encoder.emb_layer_norm_after is not None:
            x = esm.encoder.emb_layer_norm_after(x)
        return model.lm_head(x).float()

    # 1. Extract all 150 frozen Swiss-Prot proteins (batch=2 in FP16 -> <2.8 GB VRAM!)
    H_list, meta = [], []
    for st in range(0, len(eval_seqs), 2):
        batch = eval_seqs[st : st + 2]
        attn, _lg, h = capture_batch(batch)
        for bi, seq in enumerate(batch):
            L = int(attn[bi].sum().item()) - 2
            H_list.append(h[bi, 1 : 1 + L].float().cpu().numpy())
            for pos0 in range(L):
                am2 = seq[pos0 - 2] if pos0 - 2 >= 0 else "<BOS>"
                am1 = seq[pos0 - 1] if pos0 - 1 >= 0 else "<BOS>"
                ap1 = seq[pos0 + 1] if pos0 + 1 < L else "<EOS>"
                ap2 = seq[pos0 + 2] if pos0 + 2 < L else "<EOS>"
                meta.append((st + bi, pos0, L, seq[pos0], am2, am1, ap1, ap2))
    H_sp = np.concatenate(H_list, axis=0)
    Q_aa_np, Q_nuis_np, gate_a = p0.build_nuisance_projectors(H_sp, meta)
    Q_aa = torch.tensor(Q_aa_np, device=device, dtype=torch.float32)
    Q_nuis = torch.tensor(Q_nuis_np, device=device, dtype=torch.float32)
    print(f"  Gate A (650M L{layer_idx}): {gate_a}")

    def proj_pct(d_eff: torch.Tensor, d_tgt: torch.Tensor) -> float:
        den = float((d_tgt * d_tgt).sum().item())
        return 0.0 if den < 1e-12 else 100.0 * float((d_eff * d_tgt).sum().item()) / den

    per_fold_rows = []
    for dms_id, fdata in folds.items():
        wt_seq = fdata["wt_seq"]
        L = fdata["seq_len"]
        is_gib = bool(fdata.get("is_gibberish", False))
        attn_wt, lg_wt, h_wt_fp16 = capture_batch([wt_seq])
        h_wt = h_wt_fp16.float()
        lg_wt_body = lg_wt[0, 1 : 1 + L, :][:, aa_tok_ids]

        def cap_muts(mlist):
            dh_sites, h_mut_all, lg_mut_all = [], [], []
            for st in range(0, len(mlist), 4):
                chunk = mlist[st : st + 4]
                _a, lg_b, h_b = capture_batch([x[4] for x in chunk])
                for bi, item in enumerate(chunk):
                    p0_i = item[1]
                    dh_sites.append((h_b[bi, 1 + p0_i].float() - h_wt[0, 1 + p0_i]).detach())
                    h_mut_all.append(h_b[bi, 1 : 1 + L].detach())  # keep fp16
                    lg_mut_all.append(lg_b[bi, 1 : 1 + L, :][:, aa_tok_ids].detach())
            return torch.stack(dh_sites), h_mut_all, lg_mut_all

        dh_disc, _, _ = cap_muts(fdata["disc"])
        dh_eval, h_eval_all, lg_eval_all = cap_muts(fdata["eval"])

        # Residual PCA-24 fit strictly on discovery split
        dh_disc_orth = dh_disc - (dh_disc @ Q_nuis) @ Q_nuis.T
        _, _, Vt_pca = torch.linalg.svd(dh_disc_orth, full_matrices=False)
        V_pca24 = Vt_pca[: min(24, Vt_pca.shape[0])].T

        recs = {k: [] for k in [
            "dense", "P_AA", "P_nuis", "orth_standalone",
            "delta_ctx_dense", "delta_ctx_PCA24", "off3d_contacts", "off3d_noncontacts",
        ]}
        cb = fdata["cb_coords"]

        for ei, item in enumerate(fdata["eval"]):
            _, pos0, _wt_aa, _mut_aa, _mseq, _sc = item
            d_tgt = lg_eval_all[ei] - lg_wt_body
            dh = dh_eval[ei]
            dh_aa = (dh @ Q_aa) @ Q_aa.T
            dh_nuis = (dh @ Q_nuis) @ Q_nuis.T
            dh_orth = dh - dh_nuis
            dh_pca24 = (dh_orth @ V_pca24) @ V_pca24.T

            p_vecs = [dh, dh_aa, dh_nuis, dh_orth, dh_nuis + dh_pca24]
            hb = h_wt_fp16.repeat(len(p_vecs), 1, 1)
            for bi, pv in enumerate(p_vecs):
                hb[bi, 1 + pos0] = (h_wt[0, 1 + pos0] + pv).half()
            lg_b = forward_tail_fp16(hb, attn_wt.repeat(len(p_vecs), 1))[:, 1 : 1 + L, :][:, :, aa_tok_ids]
            vals = [proj_pct(lg_b[bi] - lg_wt_body, d_tgt) for bi in range(len(p_vecs))]
            recs["dense"].append(vals[0])
            recs["P_AA"].append(vals[1])
            recs["P_nuis"].append(vals[2])
            recs["orth_standalone"].append(vals[3])
            recs["delta_ctx_dense"].append(vals[0] - vals[2])
            recs["delta_ctx_PCA24"].append(vals[4] - vals[2])

            if cb is not None and np.isfinite(cb[pos0, 0]):
                dists = np.linalg.norm(cb - cb[pos0], axis=-1)
                seq_sep = np.abs(np.arange(L) - pos0)
                contacts = np.where((seq_sep >= 6) & (dists < 8.0))[0]
                non_contacts = np.where((seq_sep >= 6) & (dists > 14.0))[0]
                if len(contacts) >= 2 and len(non_contacts) >= len(contacts):
                    nc_sel = non_contacts[: len(contacts)]
                    h_off = h_wt_fp16.repeat(2, 1, 1)
                    h_off[0, 1 + contacts] = h_eval_all[ei][contacts]
                    h_off[1, 1 + nc_sel] = h_eval_all[ei][nc_sel]
                    lg_off = forward_tail_fp16(h_off, attn_wt.repeat(2, 1))[:, 1 : 1 + L, :][:, :, aa_tok_ids]
                    recs["off3d_contacts"].append(proj_pct(lg_off[0] - lg_wt_body, d_tgt))
                    recs["off3d_noncontacts"].append(proj_pct(lg_off[1] - lg_wt_body, d_tgt))

        med = lambda xs: round(float(np.median(xs)), 3) if xs else None
        row = {
            "model": "facebook/esm2_t33_650M_UR50D",
            "layer": layer_idx,
            "dms_id": dms_id,
            "short": fdata["short"],
            "seq_len": L,
            "is_gibberish": is_gib,
            "dense_pct": med(recs["dense"]),
            "P_AA_pct": med(recs["P_AA"]),
            "P_nuis_pct": med(recs["P_nuis"]),
            "orth_standalone_pct": med(recs["orth_standalone"]),
            "delta_ctx_dense_pp": med(recs["delta_ctx_dense"]),
            "delta_ctx_PCA24_pp": med(recs["delta_ctx_PCA24"]),
            "off3d_contacts_pct": med(recs["off3d_contacts"]),
            "off3d_noncontacts_pct": med(recs["off3d_noncontacts"]),
        }
        per_fold_rows.append(row)
        print(
            f"  {fdata['short']:19s} | dense={row['dense_pct']:5.1f}% | P_AA={row['P_AA_pct']:5.1f}% | "
            f"P_nuis={row['P_nuis_pct']:5.1f}% | Δ_ctx={row['delta_ctx_dense_pp']:+6.2f}pp | "
            f"PCA24={row['delta_ctx_PCA24_pp']:+6.2f}pp | off3D={str(row['off3d_contacts_pct']):>5s}%"
        )

    non_gb1 = [r for r in per_fold_rows if not r["is_gibberish"] and not r["dms_id"].startswith("SPG1")]
    gib_rows = [r for r in per_fold_rows if r["is_gibberish"]]
    return {
        "layer": layer_idx,
        "depth_pct": round(100.0 * layer_idx / 33.0, 1),
        "elapsed_sec": round(time.time() - t0, 1),
        "gate_a_nuisance": gate_a,
        "non_gb1_9fold_median_delta_ctx_dense_pp": round(float(np.median([r["delta_ctx_dense_pp"] for r in non_gb1])), 3),
        "non_gb1_9fold_median_delta_ctx_PCA24_pp": round(float(np.median([r["delta_ctx_PCA24_pp"] for r in non_gb1])), 3),
        "gibberish_median_delta_ctx_dense_pp": round(float(np.median([r["delta_ctx_dense_pp"] for r in gib_rows])), 3),
        "non_gb1_9fold_median_off3d_contacts_pct": round(
            float(np.median([r["off3d_contacts_pct"] for r in non_gb1 if r["off3d_contacts_pct"] is not None])), 3
        ),
        "non_gb1_9fold_median_off3d_noncontacts_pct": round(
            float(np.median([r["off3d_noncontacts_pct"] for r in non_gb1 if r["off3d_noncontacts_pct"] is not None])), 3
        ),
        "per_fold": per_fold_rows,
    }


@torch.no_grad()
def compute_all_33_layer_nuisance_curve(
    model: EsmForMaskedLM,
    tokenizer,
    eval_seqs: List[str],
    device: torch.device,
) -> Dict[str, dict]:
    """Single-pass output_hidden_states=True sweep over ALL 33 layers (L1..L33) of ESM-2 650M!"""
    t0 = time.time()
    n_layers = len(model.esm.encoder.layer)
    print(f"\n=== Single-Pass ALL-{n_layers}-Layer Nuisance Variance Sweep (ESM-2 650M FP16) ===")
    # Subsample 80 proteins (~19k tokens) so all 33 layers x 19k x 1280 fits easily in ~1.6 GB RAM!
    sub_seqs = eval_seqs[:80]
    layer_bufs = [[] for _ in range(n_layers)]
    meta = []
    for st in range(0, len(sub_seqs), 2):
        batch = sub_seqs[st : st + 2]
        tok = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=514).to(device)
        out = model.esm(input_ids=tok.input_ids, attention_mask=tok.attention_mask, output_hidden_states=True)
        # hidden_states[1..n_layers] correspond to transformer layer outputs 0..n_layers-1
        for bi, seq in enumerate(batch):
            L = int(tok.attention_mask[bi].sum().item()) - 2
            for li in range(n_layers):
                layer_bufs[li].append(out.hidden_states[li + 1][bi, 1 : 1 + L].float().cpu().numpy().astype(np.float16))
            for pos0 in range(L):
                am2 = seq[pos0 - 2] if pos0 - 2 >= 0 else "<BOS>"
                am1 = seq[pos0 - 1] if pos0 - 1 >= 0 else "<BOS>"
                ap1 = seq[pos0 + 1] if pos0 + 1 < L else "<EOS>"
                ap2 = seq[pos0 + 2] if pos0 + 2 < L else "<EOS>"
                meta.append((st + bi, pos0, L, seq[pos0], am2, am1, ap1, ap2))
    all_curve = {}
    for li in range(n_layers):
        H_li = np.concatenate(layer_bufs[li], axis=0).astype(np.float32)
        _, _, info = p0.build_nuisance_projectors(H_li, meta)
        all_curve[f"L{li}"] = {
            "layer": li,
            "depth_pct": round(100.0 * (li + 1) / n_layers, 1),
            **info,
        }
        layer_bufs[li] = []  # free RAM immediately
        if li in (0, 8, 16, 24, 30, 32):
            print(f"  L{li:02d} ({all_curve[f'L{li}']['depth_pct']:5.1f}%): P_AA={info['swissprot_var_explained_P_AA_pct']:.1f}% | P_nuis={info['swissprot_var_explained_P_nuis_pct']:.1f}%")
    print(f"  Finished ALL {n_layers} layers in {time.time() - t0:.1f}s!")
    return all_curve


def main():
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "facebook/esm2_t33_650M_UR50D"
    print(f"=== PAPER 2 P1b: {model_name} ALL-33-Layer Variance + 11-Layer Causal Sweep on {device} ===")
    eval_seqs = r2.load_eval_sequences()
    folds = p0.load_pg_folds(n_disc=20, n_eval=20, seed=2027)

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, torch_dtype=torch.float16, local_files_only=True).to(device).eval()

    # Part 1: Single-pass ALL-33-Layer continuous nuisance-variance trajectory!
    all33_nuis = compute_all_33_layer_nuisance_curve(model, tokenizer, eval_seqs, device)

    # Part 2: Dense 11-layer causal sweep spanning 100% of depth (every 3rd layer + final layer L32!)
    causal_layers = (3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 32)
    layers = {}
    all_rows = []
    for lyr in causal_layers:
        res = run_650m_layer(model, tokenizer, lyr, folds, eval_seqs, device)
        layers[f"L{lyr}"] = res
        all_rows.extend(res["per_fold"])
        torch.cuda.empty_cache()

    out = {
        "model": model_name,
        "dtype": "float16",
        "device": str(device),
        "total_elapsed_sec": round(time.time() - t_all, 1),
        "all_33_layer_nuisance_curve": all33_nuis,
        "summary_trajectory": {
            k: {
                "depth_pct": v["depth_pct"],
                "var_P_AA_pct": v["gate_a_nuisance"]["swissprot_var_explained_P_AA_pct"],
                "var_P_nuis_pct": v["gate_a_nuisance"]["swissprot_var_explained_P_nuis_pct"],
                "non_gb1_median_delta_ctx_pp": v["non_gb1_9fold_median_delta_ctx_dense_pp"],
                "non_gb1_median_pca24_pp": v["non_gb1_9fold_median_delta_ctx_PCA24_pp"],
                "gibberish_median_delta_ctx_pp": v["gibberish_median_delta_ctx_dense_pp"],
                "non_gb1_median_off3d_pct": v["non_gb1_9fold_median_off3d_contacts_pct"],
                "non_gb1_median_noncontact_pct": v["non_gb1_9fold_median_off3d_noncontacts_pct"],
            }
            for k, v in layers.items()
        },
        "layers": layers,
    }
    (P2_RES / "p1b_esm2_650m_depth_sweep.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(all_rows).to_csv(P2_RES / "p1b_esm2_650m_per_fold.csv", index=False)
    print("\n" + "=" * 72)
    print("ESM-2 650M DEPTH TRAJECTORY:", json.dumps(out["summary_trajectory"], indent=2))
    print(f"P1b COMPLETE IN {out['total_elapsed_sec']}s!")
    print("=" * 72)


if __name__ == "__main__":
    main()
