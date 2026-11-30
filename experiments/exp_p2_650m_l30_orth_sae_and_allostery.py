#!/usr/bin/env python3
"""
Paper 2 — Experiment P2: ESM-2 650M Layer-30 Identity-Orthogonal SAEs + Off-Site 3D & <mask> Allosteric Patching.

Targets the exact Layer-30 contextual peak (+9.80 pp median Delta_ctx across 9 non-GB1 folds)
discovered in P1b on `facebook/esm2_t33_650M_UR50D` (33 layers, d_model=1,280, d_sae=10,240 [8x], K=32).

Memory-safe GTX 1080 8GB design:
  Stage A: Load ESM-2 650M in FP16 (~1.3 GB VRAM), extract 131,072 train tokens (from cached
           1,600 reviewed Swiss-Prot sequences) + 35,907 frozen eval tokens at Layer 30, fit
           train-only global mean `mu` and exact rank-106 orthonormal nuisance basis `Q_nuis`,
           then offload ESM-2 to CPU to free 100% of VRAM for SAE training.
  Stage B: Train 3-seed (42, 1337, 2026) 8x (d_sae=10,240, K=32, 2,500 steps) SAEs cleanly
           one seed at a time (~105 MB VRAM/seed):
             1. Orth_Matryoshka_650M : Matryoshka TopK on h_perp = (I - P_nuis)(h - mu)
             2. Orth_TopK_650M       : Standard TopK   on h_perp = (I - P_nuis)(h - mu)
             3. Raw_Matryoshka_650M  : Unprojected Matryoshka TopK on raw (h - mu) at Layer 30
  Stage C: Reload ESM-2 650M FP16 to GPU and run THREE rigorous causal suites across 10
           non-homologous ProteinGym folds + 3 gibberish controls:
             - Suite 1 (Coupled Unmasked Delta_ctx at L30): k in {24, 96, 256, full} vs Residual PCA-24
               + 10-Fold Real vs. Gibberish Pairwise Jaccard!
             - Suite 2 (Off-Site 3D Contact Patching, |j-m| >= 6, d_Cb < 8A, zero center AA):
               dense vs P_nuis-only vs Orth_Matryoshka_650M vs Orth_TopK_650M vs non-contacts!
             - Suite 3 (Zero-Alphabet <mask> Allosteric Contact Patching):
               Place <mask> at a 3D spatial contact partner c of mutated site m (|c-m| >= 6, d_Cb < 8A)
               so token identity at c is identically <mask> in WT and mutant (P_AA[c] == 0.000!),
               and measure recovery of masked-position logit shift Delta_y[<mask>] by patching
               ONLY Orth_Matryoshka_650M vs Orth_TopK_650M vs Raw_Matryoshka_650M at <mask> site c!

Outputs:
  checkpoints/esm2_650M_L30_p2_3seed_checkpoints.pt
  results/p2_650m_l30_results.json
  results/p2_650m_l30_per_fold.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from transformers import AutoTokenizer, EsmForMaskedLM

ROOT = Path(r"H:\Projects\Research\Mech Interpretabil;ity of Biological FM\Papers and Submissions\BICOB-2027")
P1_SCRIPTS = ROOT / "BICOB_2027_Final_Experiments" / "scripts"
P2_ROOT = ROOT / "Paper2_Beyond_Alphabet_Contextual_PLM_SAEs"
P2_SCRIPTS = P2_ROOT / "scripts"
P2_RES = P2_ROOT / "results"
P2_CKPT = P2_ROOT / "checkpoints"
P2_RES.mkdir(parents=True, exist_ok=True)
P2_CKPT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P1_SCRIPTS))
sys.path.insert(0, str(P2_SCRIPTS))
import exp_round2_reviewer_repairs as r2
import exp_p0_go_nogo_probe as p0

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {a: i for i, a in enumerate(AA_LIST)}


class SingleSeedSAE650M(nn.Module):
    """Memory-clean single-seed TopK / Matryoshka SAE (d_in=1280, d_sae=10240, K=32)."""

    def __init__(self, d_in: int, d_sae: int, top_k: int, seed: int, matryoshka: bool = True):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.top_k = top_k
        self.seed = seed
        self.matryoshka = matryoshka
        self.prefixes = (d_in, 2 * d_in, 4 * d_in, d_sae)
        self.prefix_weights = (2.0, 1.25, 1.0, 1.0)

        g = torch.Generator().manual_seed(seed)
        w = F.normalize(torch.randn(d_sae, d_in, generator=g), dim=-1)
        self.W_dec = nn.Parameter(w.clone())
        self.W_enc = nn.Parameter(w.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.register_buffer("steps_since_active", torch.zeros(d_sae, dtype=torch.long))

    @torch.no_grad()
    def normalize_decoder_(self):
        self.W_dec.data.copy_(F.normalize(self.W_dec.data, dim=-1))

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        vals, idx = torch.topk(pre, k=self.top_k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals)

    def forward_loss(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        vals, idx = torch.topk(pre, k=self.top_k, dim=-1)
        z = torch.zeros_like(pre).scatter_(-1, idx, vals)

        with torch.no_grad():
            fired = (z > 0).any(dim=0)
            self.steps_since_active = torch.where(fired, torch.zeros_like(self.steps_since_active), self.steps_since_active + 1)

        if self.matryoshka:
            loss_rec = torch.tensor(0.0, device=x.device)
            w_sum = sum(self.prefix_weights)
            for pf, pw in zip(self.prefixes, self.prefix_weights):
                xh = z[:, :pf] @ self.W_dec[:pf] + self.b_dec
                loss_rec = loss_rec + (pw / w_sum) * F.mse_loss(xh, x)
        else:
            xh = z @ self.W_dec + self.b_dec
            loss_rec = F.mse_loss(xh, x)

        # Dead-latent auxiliary loss (1/32 weight, top-64 dead)
        xh_full = z @ self.W_dec + self.b_dec
        err = (x - xh_full).detach()
        dead = self.steps_since_active > 50
        if dead.any():
            pre_dead = pre * dead.unsqueeze(0).float()
            av, ai = torch.topk(pre_dead, k=min(64, self.d_sae), dim=-1)
            z_aux = torch.zeros_like(pre).scatter_(-1, ai, av)
            loss_aux = F.mse_loss(z_aux @ self.W_dec, err)
        else:
            loss_aux = torch.tensor(0.0, device=x.device)
        return loss_rec + (1.0 / 32.0) * loss_aux


def train_3seed_family_650m(
    tag: str,
    X_tr_np: np.ndarray,
    X_ev_np: np.ndarray,
    Q_nuis_np: np.ndarray,
    Q_aa_np: np.ndarray,
    d_in: int,
    d_sae: int,
    top_k: int,
    seeds: Tuple[int, ...],
    matryoshka: bool,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[List[SingleSeedSAE650M], dict]:
    t0 = time.time()
    norm_scale = float(np.linalg.norm(X_tr_np, axis=-1).mean())
    X_tr = torch.from_numpy((X_tr_np / norm_scale).astype(np.float32)).to(device)
    X_ev = torch.from_numpy((X_ev_np / norm_scale).astype(np.float32)).to(device)
    ev_var = float(((X_ev - X_ev.mean(dim=0, keepdim=True)) ** 2).sum().item())

    models: List[SingleSeedSAE650M] = []
    fvu_full_s, fvu_1x_s, dead_s, eng_s = [], [], [], []

    for sd in seeds:
        sae = SingleSeedSAE650M(d_in, d_sae, top_k, sd, matryoshka=matryoshka).to(device)
        opt = torch.optim.AdamW(sae.parameters(), lr=5e-4, betas=(0.9, 0.999), weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
        g = torch.Generator(device=device).manual_seed(sd + 1000)
        for st in range(1, steps + 1):
            idx = torch.randint(0, X_tr.shape[0], (batch_size,), generator=g, device=device)
            opt.zero_grad(set_to_none=True)
            loss = sae.forward_loss(X_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
            opt.step()
            sae.normalize_decoder_()
            sched.step()
        sae.eval()

        with torch.no_grad():
            sse_f = 0.0
            sse_1x = 0.0
            z_sq = torch.zeros(d_sae, device=device)
            z_cnt = torch.zeros(d_sae, device=device)
            for b0 in range(0, X_ev.shape[0], 2048):
                xb = X_ev[b0 : b0 + 2048]
                zb = sae.encode(xb)
                z_sq += (zb ** 2).sum(dim=0)
                z_cnt += (zb > 0).float().sum(dim=0)
                sse_f += float(((zb @ sae.W_dec + sae.b_dec - xb) ** 2).sum().item())
                sse_1x += float(((zb[:, :d_in] @ sae.W_dec[:d_in] + sae.b_dec - xb) ** 2).sum().item())
            fvu_full_s.append(round(sse_f / ev_var, 5))
            fvu_1x_s.append(round(sse_1x / ev_var, 5))
            dead_s.append(round(100.0 * float((z_cnt == 0).float().mean().item()), 3))
            eng_s.append((z_sq / X_ev.shape[0]).cpu())
        print(f"    [{tag} seed={sd}] FVU(full)={fvu_full_s[-1]:.4f} | FVU(1x)={fvu_1x_s[-1]:.4f} | dead={dead_s[-1]:.2f}% | t={time.time()-t0:.1f}s")
        models.append(sae.cpu())
        torch.cuda.empty_cache()

    del X_tr, X_ev
    torch.cuda.empty_cache()

    # 3-seed Hungarian HDS at 1x prefix (1,280: native & energy-sorted) + fast row-max full-dict stability
    W_all = [F.normalize(m.W_dec.detach(), dim=-1) for m in models]
    def hds_1x(Wa, Wb):
        sim = (Wa @ Wb.T).abs().numpy()
        ri, ci = linear_sum_assignment(-sim)
        return float(sim[ri, ci].mean())

    hds_nat, hds_eng, full_nn_sim = [], [], []
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            hds_nat.append(hds_1x(W_all[i][:d_in], W_all[j][:d_in]))
            ti = torch.topk(eng_s[i], k=d_in).indices
            tj = torch.topk(eng_s[j], k=d_in).indices
            hds_eng.append(hds_1x(W_all[i][ti], W_all[j][tj]))
            # Full 10,240 symmetric max-cosine (fast exact proxy for 10240x10240)
            sim_f = (W_all[i] @ W_all[j].T).abs()
            full_nn_sim.append(float(0.5 * (sim_f.max(dim=1).values.mean() + sim_f.max(dim=0).values.mean())))

    w0_np = W_all[0].numpy()
    nuis_e = float(((w0_np @ Q_nuis_np) ** 2).sum(axis=-1).mean())
    aa_e = float(((w0_np @ Q_aa_np) ** 2).sum(axis=-1).mean())

    # Stability vector for seed 0 (mean max-cosine against seeds 1 & 2 across full 10,240)
    stab0 = 0.5 * ((W_all[0] @ W_all[1].T).abs().max(dim=1).values + (W_all[0] @ W_all[2].T).abs().max(dim=1).values)

    met = {
        "name": tag,
        "matryoshka": matryoshka,
        "norm_scale": norm_scale,
        "train_sec": round(time.time() - t0, 1),
        "heldout_fvu_full_mean": round(float(np.mean(fvu_full_s)), 5),
        "heldout_fvu_full_seeds": fvu_full_s,
        "heldout_fvu_prefix1x_mean": round(float(np.mean(fvu_1x_s)), 5),
        "heldout_fvu_prefix1x_seeds": fvu_1x_s,
        "dead_pct_mean": round(float(np.mean(dead_s)), 3),
        "dead_pct_seeds": dead_s,
        "hds_prefix1x_native_mean": round(float(np.mean(hds_nat)), 4),
        "hds_prefix1x_energy_sorted_mean": round(float(np.mean(hds_eng)), 4),
        "full_dict_maxcos_stability_mean": round(float(np.mean(full_nn_sim)), 4),
        "decoder_mean_nuis_energy": round(nuis_e, 5),
        "decoder_mean_aa_energy": round(aa_e, 5),
        "_stab0": stab0,
    }
    print(
        f"  => [{tag}] FVU(full)={met['heldout_fvu_full_mean']:.4f} | FVU(1x)={met['heldout_fvu_prefix1x_mean']:.4f} | "
        f"dead={met['dead_pct_mean']:.2f}% | HDS(1x_nat/eng)={met['hds_prefix1x_native_mean']:.3f}/{met['hds_prefix1x_energy_sorted_mean']:.3f} | "
        f"nuis_E={met['decoder_mean_nuis_energy']:.4f}"
    )
    return models, met


@torch.no_grad()
def main():
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "facebook/esm2_t33_650M_UR50D"
    layer_idx = 30
    d_model, d_sae, top_k = 1280, 10240, 32
    seeds = (42, 1337, 2026)

    print(f"=== PAPER 2 P2: {model_name} Layer {layer_idx} Identity-Orthogonal SAEs + Allosteric Patching ({device}) ===")
    eval_seqs = r2.load_eval_sequences()
    folds = p0.load_pg_folds(n_disc=20, n_eval=20, seed=2027)
    train_seqs = json.loads((P2_CKPT / "swissprot_p1_corpus.json").read_text(encoding="utf-8"))["train_sequences"]
    print(f"Loaded {len(train_seqs)} train & {len(eval_seqs)} frozen eval Swiss-Prot sequences.")

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, torch_dtype=torch.float16, local_files_only=True).to(device).eval()
    esm = model.esm
    layer = esm.encoder.layer[layer_idx]
    aa_tok_ids = torch.tensor([tokenizer.convert_tokens_to_ids(a) for a in AA_LIST], device=device)
    mask_tok_id = int(tokenizer.mask_token_id)

    def capture_batch_fp16(seqs: List[str]):
        tok = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=514).to(device)
        cache = {}
        hnd = layer.register_forward_hook(lambda _m, _i, o: cache.setdefault("h", (o[0] if isinstance(o, tuple) else o).detach()))
        try:
            lg = model(input_ids=tok.input_ids, attention_mask=tok.attention_mask).logits.detach().float()
        finally:
            hnd.remove()
        return tok.input_ids, tok.attention_mask, lg, cache["h"]

    def capture_ids_fp16(input_ids: torch.Tensor, attn: torch.Tensor):
        cache = {}
        hnd = layer.register_forward_hook(lambda _m, _i, o: cache.setdefault("h", (o[0] if isinstance(o, tuple) else o).detach()))
        try:
            lg = model(input_ids=input_ids, attention_mask=attn).logits.detach().float()
        finally:
            hnd.remove()
        return lg, cache["h"]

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

    # ---- STAGE A: Extract Layer-30 Swiss-Prot activations ----
    def extract_corpus(seqs: List[str], max_tok: int | None):
        Hs, meta, tot = [], [], 0
        for st in range(0, len(seqs), 2):
            batch = seqs[st : st + 2]
            _, attn, _, h = capture_batch_fp16(batch)
            for bi, seq in enumerate(batch):
                L = int(attn[bi].sum().item()) - 2
                Hs.append(h[bi, 1 : 1 + L].float().cpu().numpy().astype(np.float32))
                for pos0 in range(L):
                    am2 = seq[pos0 - 2] if pos0 >= 2 else "<BOS>"
                    am1 = seq[pos0 - 1] if pos0 >= 1 else "<BOS>"
                    ap1 = seq[pos0 + 1] if pos0 + 1 < L else "<EOS>"
                    ap2 = seq[pos0 + 2] if pos0 + 2 < L else "<EOS>"
                    meta.append((st + bi, pos0, L, seq[pos0], am2, am1, ap1, ap2))
                tot += L
            if max_tok and tot >= max_tok:
                break
        H_all = np.concatenate(Hs, axis=0)
        if max_tok and H_all.shape[0] > max_tok:
            sel = np.sort(np.random.default_rng(2027).choice(H_all.shape[0], size=max_tok, replace=False))
            H_all = H_all[sel]
            meta = [meta[i] for i in sel]
        return H_all, meta

    print("Stage A: Extracting ESM-2 650M Layer-30 train (131,072 tok) & eval (35,907 tok) buffers...")
    H_tr_np, meta_tr = extract_corpus(train_seqs, max_tok=131072)
    H_ev_np, meta_ev = extract_corpus(eval_seqs, max_tok=None)
    print(f"  Buffers: train={H_tr_np.shape}, eval={H_ev_np.shape}")

    mu_tr = H_tr_np.mean(axis=0, keepdims=True)
    Q_aa_np, Q_nuis_np, nuis_tr_info = p0.build_nuisance_projectors(H_tr_np, meta_tr)
    H_tr_c = H_tr_np - mu_tr
    H_ev_c = H_ev_np - mu_tr
    H_tr_orth = H_tr_c - (H_tr_c @ Q_nuis_np) @ Q_nuis_np.T
    H_ev_orth = H_ev_c - (H_ev_c @ Q_nuis_np) @ Q_nuis_np.T
    ev_var_nuis = 100.0 * float(((H_ev_c @ Q_nuis_np) ** 2).sum()) / float((H_ev_c ** 2).sum())
    max_leak = float(np.abs(H_ev_orth @ Q_nuis_np).max())
    print(f"  Train-only Q_nuis (rank {Q_nuis_np.shape[1]}): eval var={ev_var_nuis:.2f}% | max |<h_perp, Q_nuis>|={max_leak:.2e}")

    # Offload 650M to CPU during Stage B SAE training!
    model.cpu()
    torch.cuda.empty_cache()

    # ---- STAGE B: Train 3 matched 3-seed SAE families ----
    print("\nStage B: Training 3-Seed Identity-Orthogonal Matryoshka, Orth TopK, & Raw Matryoshka (d_sae=10,240)...")
    sae_families = {}
    sae_metrics = {}
    stab_vecs = {}
    with torch.enable_grad():
        for tag, xtr, xev, is_mat in [
            ("Orth_Matryoshka_650M", H_tr_orth, H_ev_orth, True),
            ("Orth_TopK_650M", H_tr_orth, H_ev_orth, False),
            ("Raw_Matryoshka_650M", H_tr_c, H_ev_c, True),
        ]:
            mods, met = train_3seed_family_650m(
                tag, xtr, xev, Q_nuis_np, Q_aa_np,
                d_model, d_sae, top_k, seeds, matryoshka=is_mat,
                steps=2500, batch_size=1024, device=device,
            )
            stab_vecs[tag] = met.pop("_stab0").to(device)
            sae_families[tag] = mods
            sae_metrics[tag] = met

    # Save checkpoints cleanly
    ckpt_path = P2_CKPT / "esm2_650M_L30_p2_3seed_checkpoints.pt"
    torch.save(
        {
            "model_name": model_name, "layer": layer_idx,
            "d_model": d_model, "d_sae": d_sae, "top_k": top_k, "seeds": seeds,
            "mu_tr": mu_tr.astype(np.float32), "Q_aa": Q_aa_np, "Q_nuis": Q_nuis_np,
            "metrics": sae_metrics,
            "seed0_state_dicts": {k: v[0].state_dict() for k, v in sae_families.items()},
        },
        ckpt_path,
    )
    print(f"Saved 650M L30 checkpoints: {ckpt_path}")

    # Free numpy train buffers and reload ESM-2 650M FP16 + seed-0 SAEs to GPU!
    del H_tr_np, H_ev_np, H_tr_c, H_ev_c, H_tr_orth, H_ev_orth
    model.to(device).eval()
    sae_s0 = {tag: mods[0].to(device).eval() for tag, mods in sae_families.items()}
    Q_nuis = torch.tensor(Q_nuis_np, device=device, dtype=torch.float32)
    mu_t = torch.tensor(mu_tr[0], device=device, dtype=torch.float32)

    def proj_pct(d_eff: torch.Tensor, d_tgt: torch.Tensor) -> float:
        den = float((d_tgt * d_tgt).sum().item())
        return 0.0 if den < 1e-12 else 100.0 * float((d_eff * d_tgt).sum().item()) / den

    def encode_s0(tag: str, h_vec: torch.Tensor) -> torch.Tensor:
        hc = h_vec.float() - mu_t.unsqueeze(0)
        xin = (hc - (hc @ Q_nuis) @ Q_nuis.T) if tag.startswith("Orth_") else hc
        return sae_s0[tag].encode(xin / sae_metrics[tag]["norm_scale"])

    # ---- STAGE C: Suites 1, 2, & 3 Across All 10 Non-Homologous Folds + 3 Gibberish ----
    print("\nStage C: Running Suite 1 (Coupled Delta_ctx), Suite 2 (Off-Site 3D), & Suite 3 (<mask> 3D Allostery)...")
    top24_sets = {tag: {} for tag in sae_s0}
    per_fold_rows = []

    for dms_id, fdata in folds.items():
        wt_seq = fdata["wt_seq"]
        L = fdata["seq_len"]
        is_gib = bool(fdata.get("is_gibberish", False))
        ids_wt, attn_wt, lg_wt, h_wt_fp16 = capture_batch_fp16([wt_seq])
        h_wt = h_wt_fp16.float()
        lg_wt_body = lg_wt[0, 1 : 1 + L, :][:, aa_tok_ids]

        def cap_muts(mlist):
            dh_sites, h_mut_all, lg_mut_all = [], [], []
            for st in range(0, len(mlist), 4):
                chunk = mlist[st : st + 4]
                _, _, lg_b, h_b = capture_batch_fp16([x[4] for x in chunk])
                for bi, item in enumerate(chunk):
                    p0_i = item[1]
                    dh_sites.append((h_b[bi, 1 + p0_i].float() - h_wt[0, 1 + p0_i]).detach())
                    h_mut_all.append(h_b[bi, 1 : 1 + L].detach())
                    lg_mut_all.append(lg_b[bi, 1 : 1 + L, :][:, aa_tok_ids].detach())
            return torch.stack(dh_sites), h_mut_all, lg_mut_all

        dh_disc, _, _ = cap_muts(fdata["disc"])
        dh_eval, h_eval_all, lg_eval_all = cap_muts(fdata["eval"])

        # Discovery residual PCA-24
        dh_disc_orth = dh_disc - (dh_disc @ Q_nuis) @ Q_nuis.T
        _, _, Vt_pca = torch.linalg.svd(dh_disc_orth, full_matrices=False)
        V_pca24 = Vt_pca[: min(24, Vt_pca.shape[0])].T

        # Discovery m x s Top-256 feature ranking (fair full-dictionary across all 3 families)
        hw_disc = torch.stack([h_wt[0, 1 + item[1]] for item in fdata["disc"]])
        hm_disc = hw_disc + dh_disc
        ranked = {}
        for tag in sae_s0:
            dz_d = (encode_s0(tag, hm_disc) - encode_s0(tag, hw_disc)).abs().mean(dim=0)
            sc = dz_d * stab_vecs[tag]
            ranked[tag] = torch.topk(sc, k=256).indices
            top24_sets[tag][dms_id] = set(ranked[tag][:24].tolist())

        recs = {k: [] for k in [
            "dense", "P_nuis", "delta_ctx_dense", "delta_ctx_PCA24",
            "delta_ctx_OrthMat_24", "delta_ctx_OrthMat_96", "delta_ctx_OrthMat_256", "delta_ctx_OrthMat_full",
            "delta_ctx_OrthTopK_24", "delta_ctx_OrthTopK_full",
            "delta_ctx_RawMat_24", "delta_ctx_RawMat_full",
            "off3d_dense", "off3d_P_nuis", "off3d_OrthMat_full", "off3d_OrthTopK_full", "off3d_noncontacts",
            "mask3d_dense_allostery", "mask3d_OrthMat_full", "mask3d_OrthTopK_full", "mask3d_RawMat_full",
        ]}
        cb = fdata["cb_coords"]

        for ei, item in enumerate(fdata["eval"]):
            _, pos0, wt_aa, mut_aa, mseq, _sc = item
            d_tgt = lg_eval_all[ei] - lg_wt_body
            dh = dh_eval[ei]
            dh_nuis = (dh @ Q_nuis) @ Q_nuis.T
            dh_orth = dh - dh_nuis
            dh_pca24 = (dh_orth @ V_pca24) @ V_pca24.T

            hw_1 = h_wt[0, 1 + pos0].unsqueeze(0)
            hm_1 = (h_wt[0, 1 + pos0] + dh).unsqueeze(0)

            def sae_orth_delta(tag: str, k_sel: int | None):
                dz = (encode_s0(tag, hm_1) - encode_s0(tag, hw_1))[0]
                W_d = sae_s0[tag].W_dec
                ns = sae_metrics[tag]["norm_scale"]
                dv = ((dz @ W_d) if k_sel is None else (dz[ranked[tag][:k_sel]] @ W_d[ranked[tag][:k_sel]])) * ns
                return dv - (dv @ Q_nuis) @ Q_nuis.T

            # Suite 1: Coupled Unmasked Patching
            p_vecs = [
                dh, dh_nuis, dh_nuis + dh_pca24,
                dh_nuis + sae_orth_delta("Orth_Matryoshka_650M", 24),
                dh_nuis + sae_orth_delta("Orth_Matryoshka_650M", 96),
                dh_nuis + sae_orth_delta("Orth_Matryoshka_650M", 256),
                dh_nuis + sae_orth_delta("Orth_Matryoshka_650M", None),
                dh_nuis + sae_orth_delta("Orth_TopK_650M", 24),
                dh_nuis + sae_orth_delta("Orth_TopK_650M", None),
                dh_nuis + sae_orth_delta("Raw_Matryoshka_650M", 24),
                dh_nuis + sae_orth_delta("Raw_Matryoshka_650M", None),
            ]
            # Chunk batch of 5-6 for safe VRAM on 650M FP16!
            vals = []
            for c0 in range(0, len(p_vecs), 4):
                sub_p = p_vecs[c0 : c0 + 4]
                hb = h_wt_fp16.repeat(len(sub_p), 1, 1)
                for bi, pv in enumerate(sub_p):
                    hb[bi, 1 + pos0] = (h_wt[0, 1 + pos0] + pv).half()
                lg_b = forward_tail_fp16(hb, attn_wt.repeat(len(sub_p), 1))[:, 1 : 1 + L, :][:, :, aa_tok_ids]
                for bi in range(len(sub_p)):
                    vals.append(proj_pct(lg_b[bi] - lg_wt_body, d_tgt))
            pb = vals[1]
            recs["dense"].append(vals[0]); recs["P_nuis"].append(pb)
            recs["delta_ctx_dense"].append(vals[0] - pb)
            recs["delta_ctx_PCA24"].append(vals[2] - pb)
            recs["delta_ctx_OrthMat_24"].append(vals[3] - pb)
            recs["delta_ctx_OrthMat_96"].append(vals[4] - pb)
            recs["delta_ctx_OrthMat_256"].append(vals[5] - pb)
            recs["delta_ctx_OrthMat_full"].append(vals[6] - pb)
            recs["delta_ctx_OrthTopK_24"].append(vals[7] - pb)
            recs["delta_ctx_OrthTopK_full"].append(vals[8] - pb)
            recs["delta_ctx_RawMat_24"].append(vals[9] - pb)
            recs["delta_ctx_RawMat_full"].append(vals[10] - pb)

            # Suite 2 & Suite 3: Strictly Off-Site 3D Contacts & Zero-Alphabet <mask> Allostery!
            if cb is not None and np.isfinite(cb[pos0, 0]):
                dists = np.linalg.norm(cb - cb[pos0], axis=-1)
                seq_sep = np.abs(np.arange(L) - pos0)
                contacts = np.where((seq_sep >= 6) & (dists < 8.0))[0]
                non_contacts = np.where((seq_sep >= 6) & (dists > 14.0))[0]
                if len(contacts) >= 2 and len(non_contacts) >= len(contacts):
                    nc_sel = non_contacts[: len(contacts)]
                    hw_c = h_wt[0, 1 + contacts]
                    hm_c = h_eval_all[ei][contacts].float()
                    dh_c = hm_c - hw_c
                    dh_c_nuis = (dh_c @ Q_nuis) @ Q_nuis.T

                    def off_sae_vec(tag):
                        dz_c = encode_s0(tag, hm_c) - encode_s0(tag, hw_c)
                        dv_c = (dz_c @ sae_s0[tag].W_dec) * sae_metrics[tag]["norm_scale"]
                        return dv_c - (dv_c @ Q_nuis) @ Q_nuis.T

                    off_h_list = [
                        hm_c,
                        hw_c + dh_c_nuis,
                        hw_c + dh_c_nuis + off_sae_vec("Orth_Matryoshka_650M"),
                        hw_c + dh_c_nuis + off_sae_vec("Orth_TopK_650M"),
                    ]
                    h_off = h_wt_fp16.repeat(5, 1, 1)
                    for bi, hrep in enumerate(off_h_list):
                        h_off[bi, 1 + contacts] = hrep.half()
                    h_off[4, 1 + nc_sel] = h_eval_all[ei][nc_sel]
                    lg_off1 = forward_tail_fp16(h_off[:3], attn_wt.repeat(3, 1))[:, 1 : 1 + L, :][:, :, aa_tok_ids]
                    lg_off2 = forward_tail_fp16(h_off[3:], attn_wt.repeat(2, 1))[:, 1 : 1 + L, :][:, :, aa_tok_ids]
                    lg_off = torch.cat([lg_off1, lg_off2], dim=0)
                    recs["off3d_dense"].append(proj_pct(lg_off[0] - lg_wt_body, d_tgt))
                    recs["off3d_P_nuis"].append(proj_pct(lg_off[1] - lg_wt_body, d_tgt))
                    recs["off3d_OrthMat_full"].append(proj_pct(lg_off[2] - lg_wt_body, d_tgt))
                    recs["off3d_OrthTopK_full"].append(proj_pct(lg_off[3] - lg_wt_body, d_tgt))
                    recs["off3d_noncontacts"].append(proj_pct(lg_off[4] - lg_wt_body, d_tgt))

                    # Suite 3 (First 10 eval variants with contacts): ZERO-ALPHABET <mask> ALLOSTERY!
                    # Mask the closest 3D contact partner c_star (|c_star - pos0| >= 6, d < 8A) in BOTH WT & Mutant!
                    # Because token at c_star is IDENTICALLY <mask> in WT & Mutant, P_AA[c_star] == 0.000!
                    if ei < 10:
                        c_star = int(contacts[np.argmin(dists[contacts])])
                        ids_m = tokenizer([mseq], return_tensors="pt", truncation=True, max_length=514).input_ids.to(device)
                        ids_w_mask = ids_wt.clone(); ids_w_mask[0, 1 + c_star] = mask_tok_id
                        ids_m_mask = ids_m.clone(); ids_m_mask[0, 1 + c_star] = mask_tok_id
                        lg_wm, h_wm16 = capture_ids_fp16(ids_w_mask, attn_wt)
                        lg_mm, h_mm16 = capture_ids_fp16(ids_m_mask, attn_wt)
                        d_tgt_mask = lg_mm[0, 1 + c_star, aa_tok_ids] - lg_wm[0, 1 + c_star, aa_tok_ids]  # [20]
                        hw_mk = h_wm16[0, 1 + c_star].float().unsqueeze(0)
                        hm_mk = h_mm16[0, 1 + c_star].float().unsqueeze(0)
                        dh_mk = (hm_mk - hw_mk)[0]
                        dh_mk_nuis = (dh_mk @ Q_nuis) @ Q_nuis.T

                        def mk_patch(tag):
                            dz = (encode_s0(tag, hm_mk) - encode_s0(tag, hw_mk))[0]
                            dv = (dz @ sae_s0[tag].W_dec) * sae_metrics[tag]["norm_scale"]
                            if tag.startswith("Orth_"):
                                return dh_mk_nuis + (dv - (dv @ Q_nuis) @ Q_nuis.T)
                            return dv

                        h_mk_b = h_wm16.repeat(4, 1, 1)
                        h_mk_b[0, 1 + c_star] = (hw_mk[0] + dh_mk).half()
                        h_mk_b[1, 1 + c_star] = (hw_mk[0] + mk_patch("Orth_Matryoshka_650M")).half()
                        h_mk_b[2, 1 + c_star] = (hw_mk[0] + mk_patch("Orth_TopK_650M")).half()
                        h_mk_b[3, 1 + c_star] = (hw_mk[0] + mk_patch("Raw_Matryoshka_650M")).half()
                        lg_mk_b = forward_tail_fp16(h_mk_b, attn_wt.repeat(4, 1))[:, 1 + c_star, :][:, aa_tok_ids]
                        d_base_mk = lg_wm[0, 1 + c_star, aa_tok_ids]
                        recs["mask3d_dense_allostery"].append(proj_pct(lg_mk_b[0] - d_base_mk, d_tgt_mask))
                        recs["mask3d_OrthMat_full"].append(proj_pct(lg_mk_b[1] - d_base_mk, d_tgt_mask))
                        recs["mask3d_OrthTopK_full"].append(proj_pct(lg_mk_b[2] - d_base_mk, d_tgt_mask))
                        recs["mask3d_RawMat_full"].append(proj_pct(lg_mk_b[3] - d_base_mk, d_tgt_mask))

        med = lambda xs: round(float(np.median(xs)), 3) if xs else None
        row = {
            "dms_id": dms_id, "short": fdata["short"], "seq_len": L, "is_gibberish": is_gib,
            "dense_pct": med(recs["dense"]), "P_nuis_pct": med(recs["P_nuis"]),
            "delta_ctx_dense_pp": med(recs["delta_ctx_dense"]),
            "delta_ctx_PCA24_pp": med(recs["delta_ctx_PCA24"]),
            "delta_ctx_OrthMat_24_pp": med(recs["delta_ctx_OrthMat_24"]),
            "delta_ctx_OrthMat_96_pp": med(recs["delta_ctx_OrthMat_96"]),
            "delta_ctx_OrthMat_256_pp": med(recs["delta_ctx_OrthMat_256"]),
            "delta_ctx_OrthMat_full_pp": med(recs["delta_ctx_OrthMat_full"]),
            "delta_ctx_OrthTopK_24_pp": med(recs["delta_ctx_OrthTopK_24"]),
            "delta_ctx_OrthTopK_full_pp": med(recs["delta_ctx_OrthTopK_full"]),
            "delta_ctx_RawMat_24_pp": med(recs["delta_ctx_RawMat_24"]),
            "delta_ctx_RawMat_full_pp": med(recs["delta_ctx_RawMat_full"]),
            "off3d_dense_pct": med(recs["off3d_dense"]),
            "off3d_P_nuis_pct": med(recs["off3d_P_nuis"]),
            "off3d_OrthMat_full_pct": med(recs["off3d_OrthMat_full"]),
            "off3d_OrthTopK_full_pct": med(recs["off3d_OrthTopK_full"]),
            "off3d_noncontacts_pct": med(recs["off3d_noncontacts"]),
            "mask3d_dense_pct": med(recs["mask3d_dense_allostery"]),
            "mask3d_OrthMat_full_pct": med(recs["mask3d_OrthMat_full"]),
            "mask3d_OrthTopK_full_pct": med(recs["mask3d_OrthTopK_full"]),
            "mask3d_RawMat_full_pct": med(recs["mask3d_RawMat_full"]),
        }
        per_fold_rows.append(row)
        print(
            f"  {fdata['short']:18s} | Δdense={row['delta_ctx_dense_pp']:+5.2f} | PCA24={row['delta_ctx_PCA24_pp']:+5.2f} | "
            f"OrthMat(24/256/full)={row['delta_ctx_OrthMat_24_pp']:+5.2f}/{row['delta_ctx_OrthMat_256_pp']:+5.2f}/{row['delta_ctx_OrthMat_full_pp']:+5.2f} | "
            f"Raw24={row['delta_ctx_RawMat_24_pp']:+5.2f} | off3D(d/OM)={str(row['off3d_dense_pct']):>5s}/{str(row['off3d_OrthMat_full_pct']):>5s} | "
            f"<mask>3D(d/OM/Raw)={str(row['mask3d_dense_pct']):>5s}/{str(row['mask3d_OrthMat_full_pct']):>5s}/{str(row['mask3d_RawMat_full_pct']):>5s}"
        )

    real_ids = [d for d, _ in p0.TEN_FOLDS]
    gib_ids = [k for k in folds if k.startswith("GIBBERISH_")]
    def pw_jacc(sdict, a_ids, b_ids=None):
        vs = []
        if b_ids is None:
            for i in range(len(a_ids)):
                for j in range(i + 1, len(a_ids)):
                    a, b = sdict[a_ids[i]], sdict[a_ids[j]]
                    vs.append(len(a & b) / len(a | b))
        else:
            for ai in a_ids:
                for bi in b_ids:
                    a, b = sdict[ai], sdict[bi]
                    vs.append(len(a & b) / len(a | b))
        return round(float(np.mean(vs)), 4)

    jacc_summary = {
        tag: {
            "real10_pw_jaccard": pw_jacc(top24_sets[tag], real_ids),
            "real_vs_gib_jaccard": pw_jacc(top24_sets[tag], real_ids, gib_ids),
            "gap_real_minus_gib": round(pw_jacc(top24_sets[tag], real_ids) - pw_jacc(top24_sets[tag], real_ids, gib_ids), 4),
        }
        for tag in sae_s0
    }

    non_gb1 = [r for r in per_fold_rows if not r["is_gibberish"] and not r["dms_id"].startswith("SPG1")]
    macro_9 = {
        k: round(float(np.median([r[k] for r in non_gb1 if r[k] is not None])), 3)
        for k in [
            "delta_ctx_dense_pp", "delta_ctx_PCA24_pp",
            "delta_ctx_OrthMat_24_pp", "delta_ctx_OrthMat_96_pp", "delta_ctx_OrthMat_256_pp", "delta_ctx_OrthMat_full_pp",
            "delta_ctx_OrthTopK_24_pp", "delta_ctx_OrthTopK_full_pp",
            "delta_ctx_RawMat_24_pp", "delta_ctx_RawMat_full_pp",
            "off3d_dense_pct", "off3d_P_nuis_pct", "off3d_OrthMat_full_pct", "off3d_OrthTopK_full_pct", "off3d_noncontacts_pct",
            "mask3d_dense_pct", "mask3d_OrthMat_full_pct", "mask3d_OrthTopK_full_pct", "mask3d_RawMat_full_pct",
        ]
    }

    out = {
        "model": model_name,
        "layer": layer_idx,
        "d_model": d_model,
        "d_sae": d_sae,
        "top_k": top_k,
        "train_tokens": 131072,
        "eval_tokens": 35907,
        "nuisance_basis": {
            "rank_Q_nuis": int(Q_nuis_np.shape[1]),
            "eval_var_explained_Q_nuis_pct": round(ev_var_nuis, 3),
            "max_abs_orth_leak_eval": max_leak,
        },
        "sae_training_metrics": sae_metrics,
        "non_gb1_9fold_median_summary": macro_9,
        "jaccard_10fold_vs_gibberish": jacc_summary,
        "per_fold": per_fold_rows,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }

    (P2_RES / "p2_650m_l30_results.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(per_fold_rows).to_csv(P2_RES / "p2_650m_l30_per_fold.csv", index=False)

    print("\n" + "=" * 76)
    print("P2 650M L30 SUMMARY (9 Non-GB1 Folds Median):", json.dumps(macro_9, indent=2))
    print("P2 650M L30 JACCARD (10 Folds vs Gibberish):", json.dumps(jacc_summary, indent=2))
    print(f"P2 650M L30 COMPLETE IN {out['total_elapsed_sec']}s!")
    print("=" * 76)


if __name__ == "__main__":
    main()
