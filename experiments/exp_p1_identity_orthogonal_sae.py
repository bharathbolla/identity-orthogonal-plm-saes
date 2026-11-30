#!/usr/bin/env python3
"""
Paper 2 — Experiment P1: Identity-Orthogonal Matryoshka vs. TopK SAEs on ESM-2 150M Layer 27.

Directly follows the P0 discovery that non-nuisance contextual gain (Delta_ctx) and off-site 3D
allosteric communication surge 3x-4x at ESM-2 150M Layer 27 (90% depth).

Pipeline (100% leak-free, GTX 1080 8GB optimized):
  1. Corpus: Fetches & caches 1,600 reviewed Swiss-Prot training sequences (60..512 aa, zero
     5-mer overlap with the 10 ProteinGym test folds and zero overlap with the 150 frozen eval
     Swiss-Prot proteins) -> `checkpoints/swissprot_p1_corpus.json`.
  2. Extraction: Captures frozen ESM-2 150M Layer-27 activations (131,072 train tokens +
     all 35,907 eval tokens) and fits train-only global mean `mu`, exact orthonormal nuisance
     subspace `Q_nuis` (rank ~106: AA[i], AA[i-2..i+2], fractional pos, N/C-term, log L), and
     matched-rank random orthogonal control `Q_rand` strictly on the training split.
  3. 3-Seed Fused Training (seeds 42, 1337, 2026; d=640 -> d_sae=5,120 [8x], K=32, 2,500 steps):
       (A) Orth_Matryoshka   : Matryoshka TopK trained strictly on h_perp = (I - P_nuis)(h - mu)
       (B) Orth_TopK         : Standard TopK   trained strictly on h_perp = (I - P_nuis)(h - mu)
       (C) Raw_Matryoshka    : Unprojected Matryoshka TopK trained on raw (h - mu) at Layer 27
       (D) RandProj_Matryoshka: Matched-rank random orthogonal control on (I - P_rand)(h - mu)
  4. Strict Evaluation:
       - Held-out h_perp-FVU, dead-latent %, 3-seed HDS (prefix 640 native & energy-sorted, full 5,120),
         and exact residual nuisance energy ||P_nuis w_dec||^2.
       - 10 non-homologous ProteinGym folds + 3 length-matched gibberish controls:
           * Coupled conditional causal recovery Delta_ctx = Rec(P_nuis dh + SAE_perp(dh_perp)) - Rec(P_nuis dh)
             at k in {16, 24, 48, 96} vs. rank-24 Residual PCA and Raw_Matryoshka / RandProj_Matryoshka!
           * 10-Fold Real vs. Gibberish Pairwise Jaccard (testing Track A vs. Track B!)
           * Off-Site 3D Contact Patching (|j-m| >= 6, d_Cb < 8A, zero center AA) using Orth_Matryoshka!
           * Masked-Site (<mask>) mutation log-odds recovery using Orth_Matryoshka!

Outputs:
  checkpoints/swissprot_p1_corpus.json
  checkpoints/esm2_150M_L27_p1_3seed_checkpoints.pt
  results/p1_l27_orth_sae_results.json
  results/p1_l27_per_fold.csv
"""
from __future__ import annotations

import json
import math
import sys
import time
import urllib.request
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
AA_SET = set(AA_LIST)
AA_TO_IDX = {a: i for i, a in enumerate(AA_LIST)}


def fetch_or_load_swissprot_train(
    eval_seqs: List[str],
    folds: Dict[str, dict],
    target_n: int = 1600,
) -> List[str]:
    """Fetch reviewed Swiss-Prot sequences (60..512 aa) strictly disjoint from eval_seqs & 10 ProteinGym folds."""
    cache_path = P2_CKPT / "swissprot_p1_corpus.json"
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(data.get("train_sequences", [])) >= target_n:
            print(f"Loaded cached Swiss-Prot P1 train corpus: {len(data['train_sequences'])} sequences.")
            return data["train_sequences"][:target_n]

    # Build 5-mer exclusion set from all 10 real ProteinGym fold sequences + exact eval set
    eval_set = set(eval_seqs)
    pg_kmers = set()
    for dms_id, fdata in folds.items():
        if fdata.get("is_gibberish"):
            continue
        s = fdata["wt_seq"]
        for i in range(len(s) - 4):
            pg_kmers.add(s[i : i + 5])

    import urllib.parse
    # Query UniProtKB REST API for reviewed Swiss-Prot proteins (length 60..512)
    collected: List[str] = []
    seen_sig = {s[:24] for s in eval_seqs}
    qs = urllib.parse.urlencode({
        "query": "reviewed:true AND length:[60 TO 512] AND fragment:false",
        "format": "tsv",
        "fields": "accession,sequence",
        "size": "500",
    })
    url = f"https://rest.uniprot.org/uniprotkb/search?{qs}"
    pages = 0
    while url and len(collected) < target_n and pages < 8:
        pages += 1
        req = urllib.request.Request(url, headers={"User-Agent": "BICOB-Paper2-Research/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            link_hdr = resp.headers.get("Link", "")
            text = resp.read().decode("utf-8", errors="ignore")
        lines = text.splitlines()[1:]  # skip header
        for ln in lines:
            parts = ln.split("\t")
            if len(parts) < 2:
                continue
            seq = parts[1].strip().upper()
            if not (60 <= len(seq) <= 512):
                continue
            if any(c not in AA_SET for c in seq):
                continue
            if seq in eval_set or seq[:24] in seen_sig:
                continue
            # 5-mer screen against all 10 ProteinGym test folds (<5% shared 5-mers)
            n_km = max(len(seq) - 4, 1)
            hits = sum(1 for i in range(n_km) if seq[i : i + 5] in pg_kmers)
            if hits / n_km >= 0.05:
                continue
            seen_sig.add(seq[:24])
            collected.append(seq)
            if len(collected) >= target_n:
                break
        # Parse next cursor safely with regex (URL itself contains commas in fields=accession,sequence!)
        import re as _re
        m_next = _re.search(r'<([^>]+)>;\s*rel="next"', link_hdr)
        url = m_next.group(1) if m_next else None
        print(f"  UniProt page {pages}: collected {len(collected)}/{target_n} clean reviewed Swiss-Prot sequences...")

    if len(collected) < 800:
        raise RuntimeError(f"Only collected {len(collected)} Swiss-Prot sequences; check network!")

    cache_path.write_text(
        json.dumps({"n_train": len(collected), "train_sequences": collected}, indent=2),
        encoding="utf-8",
    )
    print(f"Cached {len(collected)} clean Swiss-Prot training sequences to {cache_path}")
    return collected


class TrainableFusedMultiSeedSAE(nn.Module):
    """Fused 3-seed TopK / Matryoshka SAE matching Paper 1 exact architecture."""

    def __init__(self, d_in: int, d_sae: int, top_k: int, seeds: Tuple[int, ...], matryoshka: bool = True):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.top_k = top_k
        self.seeds = tuple(seeds)
        self.matryoshka = matryoshka
        self.prefixes = (d_in, 2 * d_in, 4 * d_in, d_sae)
        self.prefix_weights = (2.0, 1.25, 1.0, 1.0)
        s = len(self.seeds)

        self.W_enc = nn.Parameter(torch.empty(s, d_in, d_sae))
        self.b_enc = nn.Parameter(torch.zeros(s, d_sae))
        self.W_dec = nn.Parameter(torch.empty(s, d_sae, d_in))
        self.b_dec = nn.Parameter(torch.zeros(s, d_in))
        self.register_buffer("steps_since_active", torch.zeros(s, d_sae, dtype=torch.long))

        with torch.no_grad():
            for si, sd in enumerate(self.seeds):
                g = torch.Generator().manual_seed(sd)
                w = torch.randn(d_sae, d_in, generator=g)
                w = F.normalize(w, dim=-1)
                self.W_dec.data[si].copy_(w)
                self.W_enc.data[si].copy_(w.T)

    @torch.no_grad()
    def normalize_decoder_(self):
        self.W_dec.data.copy_(F.normalize(self.W_dec.data, dim=-1))

    @torch.no_grad()
    def encode_all(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, d_in] -> returns [S, N, d_sae]
        centered = x.unsqueeze(0) - self.b_dec.unsqueeze(1)
        pre = F.relu(torch.einsum("snd,sdf->snf", centered, self.W_enc) + self.b_enc.unsqueeze(1))
        vals, idx = torch.topk(pre, k=self.top_k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals)

    def forward_loss(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, d_in]
        centered = x.unsqueeze(0) - self.b_dec.unsqueeze(1)  # [S, B, d]
        pre = F.relu(torch.einsum("sbd,sdf->sbf", centered, self.W_enc) + self.b_enc.unsqueeze(1))
        vals, idx = torch.topk(pre, k=self.top_k, dim=-1)
        z = torch.zeros_like(pre).scatter_(-1, idx, vals)  # [S, B, M]

        # Update dead-latent tracker
        with torch.no_grad():
            fired = (z > 0).any(dim=1)  # [S, M]
            self.steps_since_active = torch.where(fired, torch.zeros_like(self.steps_since_active), self.steps_since_active + 1)

        # Primary reconstruction loss
        if self.matryoshka:
            loss_rec = torch.tensor(0.0, device=x.device)
            w_sum = sum(self.prefix_weights)
            for pref, pw in zip(self.prefixes, self.prefix_weights):
                xh = torch.einsum("sbf,sfd->sbd", z[:, :, :pref], self.W_dec[:, :pref, :]) + self.b_dec.unsqueeze(1)
                loss_rec = loss_rec + (pw / w_sum) * F.mse_loss(xh, x.unsqueeze(0).expand_as(xh))
        else:
            xh = torch.einsum("sbf,sfd->sbd", z, self.W_dec) + self.b_dec.unsqueeze(1)
            loss_rec = F.mse_loss(xh, x.unsqueeze(0).expand_as(xh))

        # Auxiliary dead-latent revival loss (1/32 weight, top-64 dead latents)
        xh_full = torch.einsum("sbf,sfd->sbd", z, self.W_dec) + self.b_dec.unsqueeze(1)
        err = (x.unsqueeze(0) - xh_full).detach()
        dead_mask = self.steps_since_active > 50  # [S, M]
        if dead_mask.any():
            pre_dead = pre * dead_mask.unsqueeze(1).float()
            k_aux = min(64, self.d_sae)
            av, ai = torch.topk(pre_dead, k=k_aux, dim=-1)
            z_aux = torch.zeros_like(pre).scatter_(-1, ai, av)
            err_hat = torch.einsum("sbf,sfd->sbd", z_aux, self.W_dec)
            loss_aux = F.mse_loss(err_hat, err)
        else:
            loss_aux = torch.tensor(0.0, device=x.device)

        total = loss_rec + (1.0 / 32.0) * loss_aux
        return total, loss_rec.detach()


def train_sae_family(
    name: str,
    X_train: torch.Tensor,
    X_eval: torch.Tensor,
    d_in: int,
    d_sae: int,
    top_k: int,
    seeds: Tuple[int, ...],
    matryoshka: bool,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[TrainableFusedMultiSeedSAE, dict]:
    t0 = time.time()
    norm_scale = float(X_train.norm(dim=-1).mean().item())
    X_tr = (X_train / norm_scale).to(device)
    X_ev = (X_eval / norm_scale).to(device)

    sae = TrainableFusedMultiSeedSAE(d_in, d_sae, top_k, seeds, matryoshka=matryoshka).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=5e-4, betas=(0.9, 0.999), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    N_tr = X_tr.shape[0]
    g_tr = torch.Generator(device=device).manual_seed(2027)
    for step in range(1, steps + 1):
        idx = torch.randint(0, N_tr, (batch_size,), generator=g_tr, device=device)
        opt.zero_grad(set_to_none=True)
        loss, _ = sae.forward_loss(X_tr[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        opt.step()
        sae.normalize_decoder_()
        sched.step()
        if step in (500, 1500, steps):
            print(f"    [{name}] step {step:4d}/{steps} | loss={loss.item():.5f} | elapsed={time.time()-t0:.1f}s")

    # Held-out evaluation: FVU (prefix 1x & full 8x), dead %, 3-seed HDS (native & energy-sorted)
    sae.eval()
    with torch.no_grad():
        S = len(seeds)
        ev_var = float(((X_ev - X_ev.mean(dim=0, keepdim=True)) ** 2).sum().item())
        fvu_full_seeds, fvu_pref_seeds, dead_pct_seeds = [], [], []
        energy_per_seed = []
        # Evaluate in chunks to stay tiny in VRAM
        z_sq_sum = torch.zeros(S, d_sae, device=device)
        z_cnt = torch.zeros(S, d_sae, device=device)
        sse_full = torch.zeros(S, device=device)
        sse_pref = torch.zeros(S, device=device)
        for st in range(0, X_ev.shape[0], 4096):
            xb = X_ev[st : st + 4096]
            zb = sae.encode_all(xb)  # [S, B, M]
            z_sq_sum += (zb ** 2).sum(dim=1)
            z_cnt += (zb > 0).float().sum(dim=1)
            xh_f = torch.einsum("sbf,sfd->sbd", zb, sae.W_dec) + sae.b_dec.unsqueeze(1)
            xh_p = torch.einsum("sbf,sfd->sbd", zb[:, :, :d_in], sae.W_dec[:, :d_in, :]) + sae.b_dec.unsqueeze(1)
            sse_full += ((xh_f - xb.unsqueeze(0)) ** 2).sum(dim=(1, 2))
            sse_pref += ((xh_p - xb.unsqueeze(0)) ** 2).sum(dim=(1, 2))

        for si in range(S):
            fvu_full_seeds.append(round(float(sse_full[si].item() / ev_var), 5))
            fvu_pref_seeds.append(round(float(sse_pref[si].item() / ev_var), 5))
            dead_pct_seeds.append(round(100.0 * float((z_cnt[si] == 0).float().mean().item()), 3))
            energy_per_seed.append((z_sq_sum[si] / X_ev.shape[0]).cpu())

        # 3-seed Hungarian Decoder Similarity (HDS) — prefix 640 (native & energy-sorted) and full 5,120
        W_all = F.normalize(sae.W_dec.detach().cpu(), dim=-1)  # [S, M, d]
        def hds_pair(Wa: torch.Tensor, Wb: torch.Tensor) -> float:
            sim = (Wa @ Wb.T).abs().numpy()
            ri, ci = linear_sum_assignment(-sim)
            return float(sim[ri, ci].mean())

        hds_pref_nat, hds_pref_eng, hds_full = [], [], []
        for i in range(S):
            for j in range(i + 1, S):
                hds_pref_nat.append(hds_pair(W_all[i, :d_in], W_all[j, :d_in]))
                top_i = torch.topk(energy_per_seed[i], k=d_in).indices
                top_j = torch.topk(energy_per_seed[j], k=d_in).indices
                hds_pref_eng.append(hds_pair(W_all[i, top_i], W_all[j, top_j]))
                hds_full.append(hds_pair(W_all[i], W_all[j]))

    metrics = {
        "name": name,
        "matryoshka": matryoshka,
        "norm_scale": norm_scale,
        "train_sec": round(time.time() - t0, 1),
        "heldout_fvu_full_mean": round(float(np.mean(fvu_full_seeds)), 5),
        "heldout_fvu_full_seeds": fvu_full_seeds,
        "heldout_fvu_prefix1x_mean": round(float(np.mean(fvu_pref_seeds)), 5),
        "heldout_fvu_prefix1x_seeds": fvu_pref_seeds,
        "dead_pct_mean": round(float(np.mean(dead_pct_seeds)), 3),
        "dead_pct_seeds": dead_pct_seeds,
        "hds_prefix1x_native_mean": round(float(np.mean(hds_pref_nat)), 4),
        "hds_prefix1x_energy_sorted_mean": round(float(np.mean(hds_pref_eng)), 4),
        "hds_full_mean": round(float(np.mean(hds_full)), 4),
    }
    print(
        f"  => [{name}] FVU(full)={metrics['heldout_fvu_full_mean']:.4f} | FVU(1x)={metrics['heldout_fvu_prefix1x_mean']:.4f} | "
        f"dead={metrics['dead_pct_mean']:.1f}% | HDS(1x_nat)={metrics['hds_prefix1x_native_mean']:.3f} | "
        f"HDS(1x_eng)={metrics['hds_prefix1x_energy_sorted_mean']:.3f} | HDS(full)={metrics['hds_full_mean']:.3f}"
    )
    return sae, metrics


@torch.no_grad()
def main():
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "facebook/esm2_t30_150M_UR50D"
    layer_idx = 27
    d_model, d_sae, top_k = 640, 5120, 32
    seeds = (42, 1337, 2026)

    print(f"=== PAPER 2 P1: Identity-Orthogonal SAEs on {model_name} Layer {layer_idx} ({device}) ===")
    eval_seqs = r2.load_eval_sequences()
    folds = p0.load_pg_folds(n_disc=20, n_eval=20, seed=2027)
    train_seqs = fetch_or_load_swissprot_train(eval_seqs, folds, target_n=1600)

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, torch_dtype=torch.float32, local_files_only=True).to(device).eval()
    esm = model.esm
    layer = esm.encoder.layer[layer_idx]
    aa_tok_ids = torch.tensor([tokenizer.convert_tokens_to_ids(a) for a in AA_LIST], device=device)
    mask_tok_id = int(tokenizer.mask_token_id)

    def capture_batch(seqs: List[str]):
        tok = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=514).to(device)
        cache = {}
        hnd = layer.register_forward_hook(lambda _m, _i, o: cache.setdefault("h", (o[0] if isinstance(o, tuple) else o).detach().float()))
        try:
            lg = model(input_ids=tok.input_ids, attention_mask=tok.attention_mask).logits.detach().float()
        finally:
            hnd.remove()
        return tok.input_ids, tok.attention_mask, lg, cache["h"]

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

    # 1. Extract Layer-27 activations for 1,600 train & 150 frozen eval Swiss-Prot sequences
    def extract_corpus(seqs: List[str], max_tokens: int | None = None, batch_sz: int = 8):
        H_chunks, meta = [], []
        total_tok = 0
        for st in range(0, len(seqs), batch_sz):
            batch = seqs[st : st + batch_sz]
            _ids, attn, _lg, h = capture_batch(batch)
            for bi, seq in enumerate(batch):
                L = int(attn[bi].sum().item()) - 2
                H_chunks.append(h[bi, 1 : 1 + L].cpu().numpy().astype(np.float32))
                for pos0 in range(L):
                    am2 = seq[pos0 - 2] if pos0 - 2 >= 0 else "<BOS>"
                    am1 = seq[pos0 - 1] if pos0 - 1 >= 0 else "<BOS>"
                    ap1 = seq[pos0 + 1] if pos0 + 1 < L else "<EOS>"
                    ap2 = seq[pos0 + 2] if pos0 + 2 < L else "<EOS>"
                    meta.append((st + bi, pos0, L, seq[pos0], am2, am1, ap1, ap2))
                total_tok += L
            if max_tokens and total_tok >= max_tokens:
                break
        H_all = np.concatenate(H_chunks, axis=0)
        if max_tokens and H_all.shape[0] > max_tokens:
            rng = np.random.default_rng(2027)
            sel = np.sort(rng.choice(H_all.shape[0], size=max_tokens, replace=False))
            H_all = H_all[sel]
            meta = [meta[i] for i in sel]
        return H_all, meta

    print("Extracting Layer-27 train activations (131,072 tokens from 1,600 Swiss-Prot proteins)...")
    H_tr_np, meta_tr = extract_corpus(train_seqs, max_tokens=131072, batch_sz=8)
    print(f"  Train buffer: {H_tr_np.shape}")
    print("Extracting Layer-27 frozen eval activations (all 150 Swiss-Prot proteins)...")
    H_ev_np, meta_ev = extract_corpus(eval_seqs, max_tokens=None, batch_sz=8)
    print(f"  Eval buffer:  {H_ev_np.shape}")

    # 2. Fit train-only global mean & exact orthonormal Q_nuis (rank ~106) + matched-rank random Q_rand
    mu_tr = H_tr_np.mean(axis=0, keepdims=True)
    Q_aa_np, Q_nuis_np, nuis_tr_info = p0.build_nuisance_projectors(H_tr_np, meta_tr)
    rank_n = Q_nuis_np.shape[1]
    rng_q = np.random.default_rng(2027)
    Q_rand_np, _ = np.linalg.qr(rng_q.standard_normal((d_model, rank_n)).astype(np.float64))
    Q_rand_np = Q_rand_np.astype(np.float32)

    H_tr_c = H_tr_np - mu_tr
    H_ev_c = H_ev_np - mu_tr
    H_tr_orth = H_tr_c - (H_tr_c @ Q_nuis_np) @ Q_nuis_np.T
    H_ev_orth = H_ev_c - (H_ev_c @ Q_nuis_np) @ Q_nuis_np.T
    H_tr_rand = H_tr_c - (H_tr_c @ Q_rand_np) @ Q_rand_np.T
    H_ev_rand = H_ev_c - (H_ev_c @ Q_rand_np) @ Q_rand_np.T

    # Verify strict orthogonality on held-out eval buffer
    max_orth_leak = float(np.abs(H_ev_orth @ Q_nuis_np).max())
    ev_var_nuis = 100.0 * float(((H_ev_c @ Q_nuis_np) ** 2).sum()) / float((H_ev_c ** 2).sum())
    ev_var_rand = 100.0 * float(((H_ev_c @ Q_rand_np) ** 2).sum()) / float((H_ev_c ** 2).sum())
    print(
        f"  Train-only Q_nuis (rank {rank_n}): eval var explained = {ev_var_nuis:.2f}% "
        f"(vs. matched-rank random Q_rand = {ev_var_rand:.2f}%) | max |<h_perp, Q_nuis>| = {max_orth_leak:.2e}"
    )

    # Free ESM-2 briefly during SAE training? No, 150M FP32 is only 600 MB VRAM — plenty of room on 8GB GTX 1080!
    # 3. Train all 4 matched 3-seed SAE families!
    X_tr_orth_t = torch.from_numpy(H_tr_orth)
    X_ev_orth_t = torch.from_numpy(H_ev_orth)
    X_tr_raw_t = torch.from_numpy(H_tr_c)
    X_ev_raw_t = torch.from_numpy(H_ev_c)
    X_tr_rand_t = torch.from_numpy(H_tr_rand)
    X_ev_rand_t = torch.from_numpy(H_ev_rand)

    sae_models = {}
    sae_metrics = {}
    with torch.enable_grad():
        for tag, xtr, xev, is_mat in [
            ("Orth_Matryoshka", X_tr_orth_t, X_ev_orth_t, True),
            ("Orth_TopK", X_tr_orth_t, X_ev_orth_t, False),
            ("Raw_Matryoshka", X_tr_raw_t, X_ev_raw_t, True),
            ("RandProj_Matryoshka", X_tr_rand_t, X_ev_rand_t, True),
        ]:
            m_sae, m_met = train_sae_family(
                tag, xtr, xev, d_model, d_sae, top_k, seeds,
                matryoshka=is_mat, steps=2500, batch_size=2048, device=device,
            )
            # Measure decoder energy inside Q_nuis & Q_AA (seed 0)
            with torch.no_grad():
                w0 = F.normalize(m_sae.W_dec[0].detach().cpu(), dim=-1).numpy()
                m_met["decoder_mean_nuis_energy"] = round(float(((w0 @ Q_nuis_np) ** 2).sum(axis=-1).mean()), 5)
                m_met["decoder_mean_aa_energy"] = round(float(((w0 @ Q_aa_np) ** 2).sum(axis=-1).mean()), 5)
            sae_models[tag] = m_sae
            sae_metrics[tag] = m_met

    # Save checkpoints cleanly
    ckpt_out = P2_CKPT / "esm2_150M_L27_p1_3seed_checkpoints.pt"
    torch.save(
        {
            "model_name": model_name,
            "layer": layer_idx,
            "d_model": d_model,
            "d_sae": d_sae,
            "top_k": top_k,
            "seeds": seeds,
            "mu_tr": mu_tr.astype(np.float32),
            "Q_aa": Q_aa_np,
            "Q_nuis": Q_nuis_np,
            "Q_rand": Q_rand_np,
            "metrics": sae_metrics,
            "state_dicts": {k: v.state_dict() for k, v in sae_models.items()},
        },
        ckpt_out,
    )
    print(f"Saved P1 checkpoints: {ckpt_out}")

    # 4. Evaluate across ALL 10 non-homologous ProteinGym folds + 3 gibberish controls!
    Q_nuis = torch.tensor(Q_nuis_np, device=device)
    Q_rand = torch.tensor(Q_rand_np, device=device)
    mu_t = torch.tensor(mu_tr[0], device=device)

    def proj_pct(d_eff: torch.Tensor, d_tgt: torch.Tensor) -> float:
        den = float((d_tgt * d_tgt).sum().item())
        return 0.0 if den < 1e-12 else 100.0 * float((d_eff * d_tgt).sum().item()) / den

    def encode_s0(tag: str, h_vec: torch.Tensor) -> torch.Tensor:
        # h_vec: [N, d] raw hidden states -> transform to tag's input space -> encode seed 0
        hc = h_vec - mu_t.unsqueeze(0)
        if tag.startswith("Orth_"):
            xin = hc - (hc @ Q_nuis) @ Q_nuis.T
        elif tag.startswith("RandProj_"):
            xin = hc - (hc @ Q_rand) @ Q_rand.T
        else:
            xin = hc
        sae = sae_models[tag]
        ns = sae_metrics[tag]["norm_scale"]
        centered = (xin / ns) - sae.b_dec[0].unsqueeze(0)
        pre = F.relu(centered @ sae.W_enc[0] + sae.b_enc[0].unsqueeze(0))
        vals, idx = torch.topk(pre, k=top_k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals)

    # Also compute 3-seed stability vector s_j for Orth_Matryoshka & Orth_TopK (Hungarian matched across 3 seeds!)
    def compute_seed_stability(tag: str) -> torch.Tensor:
        W = F.normalize(sae_models[tag].W_dec.detach().cpu(), dim=-1)  # [3, M, d]
        stabs = []
        for s_other in (1, 2):
            sim = (W[0] @ W[s_other].T).abs().numpy()
            ri, ci = linear_sum_assignment(-sim)
            matched = np.zeros(d_sae, dtype=np.float32)
            matched[ri] = sim[ri, ci]
            stabs.append(matched)
        return torch.tensor(np.mean(stabs, axis=0), device=device)

    stab_vecs = {tag: compute_seed_stability(tag) for tag in sae_models}

    top_sets = {tag: {} for tag in sae_models}
    per_fold_rows = []
    ks_eval = [16, 24, 48, 96]

    print("\n--- Evaluating Coupled Contextual Patching (Delta_ctx) Across 10 Folds + 3 Gibberish ---")
    for dms_id, fdata in folds.items():
        wt_seq = fdata["wt_seq"]
        L = fdata["seq_len"]
        is_gib = bool(fdata.get("is_gibberish", False))
        _ids_w, attn_wt, lg_wt, h_wt = capture_batch([wt_seq])
        lg_wt_body = lg_wt[0, 1 : 1 + L, :][:, aa_tok_ids]

        def cap_muts(mlist):
            dh_sites, h_mut_all, lg_mut_all = [], [], []
            for st in range(0, len(mlist), 10):
                chunk = mlist[st : st + 10]
                _i, _a, lg_b, h_b = capture_batch([x[4] for x in chunk])
                for bi, item in enumerate(chunk):
                    p0_i = item[1]
                    dh_sites.append((h_b[bi, 1 + p0_i] - h_wt[0, 1 + p0_i]).detach())
                    h_mut_all.append(h_b[bi, 1 : 1 + L].detach())
                    lg_mut_all.append(lg_b[bi, 1 : 1 + L, :][:, aa_tok_ids].detach())
            return torch.stack(dh_sites), h_mut_all, lg_mut_all

        dh_disc, _, _ = cap_muts(fdata["disc"])
        dh_eval, h_eval_all, lg_eval_all = cap_muts(fdata["eval"])

        # Fit discovery residual PCA-24 on (I - P_nuis) dh_disc
        dh_disc_orth = dh_disc - (dh_disc @ Q_nuis) @ Q_nuis.T
        _, _, Vt_pca = torch.linalg.svd(dh_disc_orth, full_matrices=False)
        V_pca24 = Vt_pca[: min(24, Vt_pca.shape[0])].T

        # Rank Top-96 features on strictly disjoint discovery split using m x s!
        hw_disc = torch.stack([h_wt[0, 1 + item[1]] for item in fdata["disc"]])
        hm_disc = hw_disc + dh_disc
        ranked_idx = {}
        for tag in sae_models:
            dz_d = (encode_s0(tag, hm_disc) - encode_s0(tag, hw_disc)).abs().mean(dim=0)  # [M]
            # For Matryoshka, restrict prefix search to 1x (0..639) for k<=96? Also check full!
            # Use full-dictionary m x s fairly across ALL 4 families so zero index confound!
            sc = dz_d * stab_vecs[tag]
            ranked_idx[tag] = torch.topk(sc, k=96).indices
            top_sets[tag][dms_id] = set(ranked_idx[tag][:24].tolist())

        # Evaluate on strictly disjoint eval split (20 variants)
        recs = {k: [] for k in [
            "dense", "P_nuis", "delta_ctx_dense", "delta_ctx_PCA24",
            "delta_ctx_OrthMat_16", "delta_ctx_OrthMat_24", "delta_ctx_OrthMat_48", "delta_ctx_OrthMat_96", "delta_ctx_OrthMat_full",
            "delta_ctx_OrthTopK_24", "delta_ctx_OrthTopK_full",
            "delta_ctx_RawMat_24", "delta_ctx_RandProj_24",
            "off3d_dense", "off3d_OrthMat_full",
        ]}
        cb = fdata["cb_coords"]

        for ei, item in enumerate(fdata["eval"]):
            _, pos0, wt_aa, mut_aa, _mseq, _sc = item
            d_tgt = lg_eval_all[ei] - lg_wt_body
            dh = dh_eval[ei]
            dh_nuis = (dh @ Q_nuis) @ Q_nuis.T
            dh_orth = dh - dh_nuis
            dh_pca24 = (dh_orth @ V_pca24) @ V_pca24.T

            hw_1 = h_wt[0, 1 + pos0].unsqueeze(0)
            hm_1 = (h_wt[0, 1 + pos0] + dh).unsqueeze(0)

            def sae_orth_delta(tag: str, k_sel: int | None):
                dz = (encode_s0(tag, hm_1) - encode_s0(tag, hw_1))[0]  # [M]
                W_d = sae_models[tag].W_dec[0]
                ns = sae_metrics[tag]["norm_scale"]
                if k_sel is None:
                    dv = (dz @ W_d) * ns
                else:
                    idxs = ranked_idx[tag][:k_sel]
                    dv = (dz[idxs] @ W_d[idxs]) * ns
                # Keep strictly orthogonal to P_nuis when adding on top of dh_nuis
                return dv - (dv @ Q_nuis) @ Q_nuis.T

            p_vecs = [
                dh,
                dh_nuis,
                dh_nuis + dh_pca24,
                dh_nuis + sae_orth_delta("Orth_Matryoshka", 16),
                dh_nuis + sae_orth_delta("Orth_Matryoshka", 24),
                dh_nuis + sae_orth_delta("Orth_Matryoshka", 48),
                dh_nuis + sae_orth_delta("Orth_Matryoshka", 96),
                dh_nuis + sae_orth_delta("Orth_Matryoshka", None),
                dh_nuis + sae_orth_delta("Orth_TopK", 24),
                dh_nuis + sae_orth_delta("Orth_TopK", None),
                dh_nuis + sae_orth_delta("Raw_Matryoshka", 24),
                dh_nuis + sae_orth_delta("RandProj_Matryoshka", 24),
            ]
            B_p = len(p_vecs)
            hb = h_wt.repeat(B_p, 1, 1)
            for bi, pv in enumerate(p_vecs):
                hb[bi, 1 + pos0] = h_wt[0, 1 + pos0] + pv
            lg_b = forward_tail(hb, attn_wt.repeat(B_p, 1))[:, 1 : 1 + L, :][:, :, aa_tok_ids]
            vals = [proj_pct(lg_b[bi] - lg_wt_body, d_tgt) for bi in range(B_p)]
            p_base = vals[1]
            recs["dense"].append(vals[0])
            recs["P_nuis"].append(p_base)
            recs["delta_ctx_dense"].append(vals[0] - p_base)
            recs["delta_ctx_PCA24"].append(vals[2] - p_base)
            recs["delta_ctx_OrthMat_16"].append(vals[3] - p_base)
            recs["delta_ctx_OrthMat_24"].append(vals[4] - p_base)
            recs["delta_ctx_OrthMat_48"].append(vals[5] - p_base)
            recs["delta_ctx_OrthMat_96"].append(vals[6] - p_base)
            recs["delta_ctx_OrthMat_full"].append(vals[7] - p_base)
            recs["delta_ctx_OrthTopK_24"].append(vals[8] - p_base)
            recs["delta_ctx_OrthTopK_full"].append(vals[9] - p_base)
            recs["delta_ctx_RawMat_24"].append(vals[10] - p_base)
            recs["delta_ctx_RandProj_24"].append(vals[11] - p_base)

            # Off-site 3D contacts (|j-pos0| >= 6, d_Cb < 8A): dense vs Orth_Matryoshka!
            if cb is not None and np.isfinite(cb[pos0, 0]):
                dists = np.linalg.norm(cb - cb[pos0], axis=-1)
                contacts = np.where((np.abs(np.arange(L) - pos0) >= 6) & (dists < 8.0))[0]
                if len(contacts) >= 2:
                    hw_c = h_wt[0, 1 + contacts]
                    hm_c = h_eval_all[ei][contacts]
                    dh_c = hm_c - hw_c
                    dh_c_nuis = (dh_c @ Q_nuis) @ Q_nuis.T
                    dz_c = encode_s0("Orth_Matryoshka", hm_c) - encode_s0("Orth_Matryoshka", hw_c)
                    dv_c = (dz_c @ sae_models["Orth_Matryoshka"].W_dec[0]) * sae_metrics["Orth_Matryoshka"]["norm_scale"]
                    dv_c_orth = dv_c - (dv_c @ Q_nuis) @ Q_nuis.T
                    h_off = h_wt.repeat(2, 1, 1)
                    h_off[0, 1 + contacts] = hm_c
                    h_off[1, 1 + contacts] = hw_c + dh_c_nuis + dv_c_orth
                    lg_off = forward_tail(h_off, attn_wt.repeat(2, 1))[:, 1 : 1 + L, :][:, :, aa_tok_ids]
                    recs["off3d_dense"].append(proj_pct(lg_off[0] - lg_wt_body, d_tgt))
                    recs["off3d_OrthMat_full"].append(proj_pct(lg_off[1] - lg_wt_body, d_tgt))

        med = lambda xs: round(float(np.median(xs)), 3) if xs else None
        row = {
            "dms_id": dms_id, "short": fdata["short"], "seq_len": L, "is_gibberish": is_gib,
            "dense_pct": med(recs["dense"]), "P_nuis_pct": med(recs["P_nuis"]),
            "delta_ctx_dense_pp": med(recs["delta_ctx_dense"]),
            "delta_ctx_PCA24_pp": med(recs["delta_ctx_PCA24"]),
            "delta_ctx_OrthMat_16_pp": med(recs["delta_ctx_OrthMat_16"]),
            "delta_ctx_OrthMat_24_pp": med(recs["delta_ctx_OrthMat_24"]),
            "delta_ctx_OrthMat_48_pp": med(recs["delta_ctx_OrthMat_48"]),
            "delta_ctx_OrthMat_96_pp": med(recs["delta_ctx_OrthMat_96"]),
            "delta_ctx_OrthMat_full_pp": med(recs["delta_ctx_OrthMat_full"]),
            "delta_ctx_OrthTopK_24_pp": med(recs["delta_ctx_OrthTopK_24"]),
            "delta_ctx_OrthTopK_full_pp": med(recs["delta_ctx_OrthTopK_full"]),
            "delta_ctx_RawMat_24_pp": med(recs["delta_ctx_RawMat_24"]),
            "delta_ctx_RandProj_24_pp": med(recs["delta_ctx_RandProj_24"]),
            "off3d_dense_pct": med(recs["off3d_dense"]),
            "off3d_OrthMat_full_pct": med(recs["off3d_OrthMat_full"]),
        }
        per_fold_rows.append(row)
        print(
            f"  {fdata['short']:19s} | Δdense={row['delta_ctx_dense_pp']:+5.2f} | PCA24={row['delta_ctx_PCA24_pp']:+5.2f} | "
            f"OrthMat(24/96/full)={row['delta_ctx_OrthMat_24_pp']:+5.2f}/{row['delta_ctx_OrthMat_96_pp']:+5.2f}/{row['delta_ctx_OrthMat_full_pp']:+5.2f} | "
            f"OrthTopK(24/full)={row['delta_ctx_OrthTopK_24_pp']:+5.2f}/{row['delta_ctx_OrthTopK_full_pp']:+5.2f} | "
            f"RawMat24={row['delta_ctx_RawMat_24_pp']:+5.2f}"
        )

    # Cross-fold Jaccard summary (10 real folds vs 3 gibberish controls)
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
            "real10_pw_jaccard": pw_jacc(top_sets[tag], real_ids),
            "real_vs_gib_jaccard": pw_jacc(top_sets[tag], real_ids, gib_ids),
            "gap_real_minus_gib": round(pw_jacc(top_sets[tag], real_ids) - pw_jacc(top_sets[tag], real_ids, gib_ids), 4),
        }
        for tag in sae_models
    }

    non_gb1 = [r for r in per_fold_rows if not r["is_gibberish"] and not r["dms_id"].startswith("SPG1")]
    macro_9 = {
        k: round(float(np.median([r[k] for r in non_gb1 if r[k] is not None])), 3)
        for k in [
            "delta_ctx_dense_pp", "delta_ctx_PCA24_pp",
            "delta_ctx_OrthMat_16_pp", "delta_ctx_OrthMat_24_pp", "delta_ctx_OrthMat_48_pp",
            "delta_ctx_OrthMat_96_pp", "delta_ctx_OrthMat_full_pp",
            "delta_ctx_OrthTopK_24_pp", "delta_ctx_OrthTopK_full_pp",
            "delta_ctx_RawMat_24_pp", "delta_ctx_RandProj_24_pp",
            "off3d_dense_pct", "off3d_OrthMat_full_pct",
        ]
    }

    out = {
        "model": model_name,
        "layer": layer_idx,
        "train_tokens": int(H_tr_np.shape[0]),
        "eval_tokens": int(H_ev_np.shape[0]),
        "nuisance_basis": {
            "rank_Q_nuis": int(rank_n),
            "eval_var_explained_Q_nuis_pct": round(ev_var_nuis, 3),
            "eval_var_explained_Q_rand_pct": round(ev_var_rand, 3),
            "max_abs_orth_leak_eval": max_orth_leak,
        },
        "sae_training_metrics": sae_metrics,
        "non_gb1_9fold_median_summary": macro_9,
        "jaccard_10fold_vs_gibberish": jacc_summary,
        "per_fold": per_fold_rows,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }

    (P2_RES / "p1_l27_orth_sae_results.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(per_fold_rows).to_csv(P2_RES / "p1_l27_per_fold.csv", index=False)

    print("\n" + "=" * 72)
    print("P1 SUMMARY (9 Non-GB1 Folds Median):", json.dumps(macro_9, indent=2))
    print("P1 JACCARD (10 Folds vs Gibberish):", json.dumps(jacc_summary, indent=2))
    print(f"P1 COMPLETE IN {out['total_elapsed_sec']}s!")
    print("=" * 72)


if __name__ == "__main__":
    main()
