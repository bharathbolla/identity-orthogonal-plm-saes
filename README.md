# Beyond Amino-Acid Identity: Identity-Orthogonal Sparse Autoencoders in Protein Language Models

Official code, verified experiment metrics, interactive 3D PyMOL sessions, and ESM-2 3B Google Colab notebook for **Identity-Orthogonal Sparse Autoencoders (Orth-SAEs)** isolating deep 3D structural and allosteric circuits across protein language models (ESM-2 & ESM-C).

## Overview

Standard sparse autoencoders (SAEs) trained on raw protein language model (PLM) hidden states devote substantial capacity to memorizing local sequence identity (center amino acid, flanking windows, and chain position) rather than folded 3D geometry. We introduce **Identity-Orthogonal Sparse Autoencoders (Orth-SAEs)**, which project out a train-only rank-105 linear local sequence-and-position subspace ($h_{\mathrm{ctx}} = (I - P_{\mathrm{local}})(h - \mu)$) strictly prior to SAE training.

### Headline Verified Results

- **Conserved Four-Phase W-Curve & 3D Broadcast (ESM-2 35M/150M/650M & ESM-C 600M):** Out-of-sample local sequence variance drops from `100.0%` at the input embedding to `13.5%–14.1%` at `66%–73%` depth (`~86%` pure non-local context), before peaking (`+9.80 pp` ESM-2 L30; `+10.85 pp` ESM-C L31) and broadcasting mutational shocks `5.8×–8.3×` more strongly to distant 3D contacts (`<8 Å`, `|j−m| ≥ 6`) than to sequence-separation-matched non-contacts (`>14 Å`).
- **Zero Single-Letter Switches & Verified `<mask>` 3D Allostery:** Orth-SAEs eliminate single-amino-acid detectors to **`0.00%`** across all `13,431` active orthogonal latents (vs. `0.98%–1.28%` raw), improve pure-context FVU at both 150M and 650M scales, cut decoder letter leakage `12×–36×`, and—when recombined with the separated local frame—recover through-space allostery across `8/9` held-out folds (`+6.25 pp` paired median gain, Wilcoxon `p = 0.012`), including atomic PyMOL case studies on **CALM1 M72L → `<mask>` Val56 (`78.8%`)** and **GFP N144A → `<mask>` Asn170 (`101.8%`)**.
- **Universal Cross-Fold Pure-3D Switches:** Under joint AA+fold OLS residualization across 15 unrelated AlphaFold2 folds (`3,181` residues), `37.3%–52.3%` of active orthogonal latents exhibit strong pure-3D selectivity (`2.3×–3.2×` above within-fold permutation nulls), revealing reusable 3D contact hubs (`#38`, `#1073`), 10 Å buried core packing (`#648`), α-helix (`#954`), and flexible loop (`#1201`) switches across CALM1, GFP, and DHFR.
- **Cross-Fold ProteinGym DMS Transfer & Scope Bounds (`5,250` variants, 15 folds):** Under strict Leave-One-Fold-Out (LOFO) evaluation, coupling the separated local frame with compact `1×` Orth-Matryoshka prefixes outperforms raw SAEs on `13/15` unseen folds (`+0.0075` mean Δ Spearman ρ, `p = 0.0054`), while confirming sparse probes complement rather than replace calibrated zero-shot dense likelihoods.

## Repository Structure

```text
├── experiments/       # Core PyTorch/ESM experiment execution scripts (P0–P5 + Round-2 causal/atlas/DMS repairs)
├── notebooks/         # Google Colab notebook for scaling Identity-Orthogonal SAEs to ESM-2 3B (Layer 33)
├── pymol/             # Atomic case-study extraction, PyMOL rendering scripts, AF2 PDBs, and interactive .pse sessions
├── results/           # Complete verified JSON and CSV numerical ledgers (master_paper2_metrics.json, etc.)
├── figures/           # Final 300-DPI main (Figs. 1–8) and supplementary (Figs. S1–S2) figures
└── paper/             # Manuscript PDF and Supplementary Information PDF
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. All-layer W-curve across ESM-2 (35M/150M/650M) and ESM-C (600M)
python experiments/exp_p3_multifamily_all_layers.py

# 2. Train 3-seed Identity-Orthogonal TopK & Matryoshka SAEs (ESM-2 150M L27 & 650M L30)
python experiments/exp_p1_identity_orthogonal_sae.py
python experiments/exp_p2_650m_l30_orth_sae_and_allostery.py

# 3. 15-fold AA+fold-residualized 3D atlas, symmetric <mask> allostery, and ProteinGym LOFO benchmark
python experiments/exp_p4_15fold_biophysical_atlas.py
python experiments/exp_p5_cross_fold_transfer_dms.py
python experiments/exp_round2_lab_in_the_loop_repairs.py
```

For interactive 3D inspection of calmodulin (`M72L`), GFP (`N144A`), and DHFR universal 3D switches, open any `.pse` file in `pymol/sessions/` using open-source [PyMOL](https://www.pymol.org/).

## Acknowledgments

3D protein visualizations and interactive `.pse` sessions were generated with open-source [PyMOL](https://www.pymol.org/).
