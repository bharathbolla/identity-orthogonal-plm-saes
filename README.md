# Beyond Sequence Identity: Orthogonal Sparse Autoencoders Isolate 3D Structural and Allosteric Circuits in Protein Language Models

Official code, verified experiment metrics, interactive 3D PyMOL sessions, and ESM-2 3B Google Colab extension template for **Identity-Orthogonal Sparse Autoencoders (Orth-SAEs)** evaluating local-confound removal, masked-partner model coupling, and structural feature discovery in protein language models (ESM-2 & ESM-C).

## Overview

Standard sparse autoencoders (SAEs) trained on raw protein language model (PLM) hidden states devote substantial capacity to encoding local amino-acid identity, flanking sequence windows, and chain position rather than non-local structural context. **Identity-Orthogonal Sparse Autoencoders (Orth-SAEs)** project out a training-derived rank-105 additive linear local sequence-and-position subspace ($h_{\mathrm{ctx}} = (I - P_{\mathrm{local}})(h - \mu)$) immediately prior to dictionary learning, separating local sequence bookkeeping for controlled interpretation while recombining both channels for conditional output reconstruction.

### Headline Verified Results

- **Conserved Four-Phase W-Curve & Final-Layer 3D Contact Coupling (ESM-2 35M/150M/650M & ESM-C 600M):** Held-out local subspace energy drops from `100.0%` at the input embedding to `13.5%–14.1%` at `66%–73%` depth before rebounding at the output layer (`43.8%–59.9%`). Late-layer conditional non-local recovery peaks at `+9.80 pp` (ESM-2 650M block 30, transductive per-layer sweep) and `+10.85 pp` (ESM-C 600M block 31, strictly train-only sweep; `11.5×` above gibberish), with final-layer off-site responses `5.8×–8.3×` stronger at 3D contacts (`<8 Å`, `|j−m| ≥ 6`) than at nearest-separation non-contacts (`>14 Å`).
- **Zero Single-AA-Pure Features & Symmetric `<mask>` Model Coupling:** Pre-SAE projection reduces single-amino-acid-pure features (`≥90%` purity) to **`0.00%`** across all `13,431` active seed-0 orthogonal latents (vs. `0.98%–1.28%` in Raw-Matryoshka), lowers seed-0 matched projected-output residual FVU at both 150M and 650M scales (full 3-seed native-target FVU mean ± SD in Supplementary Table S1), and cuts decoder nuisance energy `12×–36×`. Across 9 held-out non-GB1 proteins (`156` contact-paired mutations), recombining Orth-Matryoshka with the separated local channel improves masked-partner logit projection over the local channel alone on `8/9` proteins (`+6.25 pp` median paired gain, nominal Wilcoxon `p = 0.012`; Holm-adjusted `p = 0.070` across 7 contrasts; no significant difference detected vs. symmetric coupled Raw-Matryoshka, `p = 0.73`), while nearest-separation non-contacts show a median dense logit-norm ratio of `0.396×` relative to 3D contacts. Illustrative PyMOL case studies visualize **CALM1 M72L → `<mask>` Val56 (`78.8%`)** and **GFP N144A → `<mask>` Asn170 (`101.8%` directional overshoot)**.
- **Exploratory 15-Protein Additive-Covariate Structural Atlas:** Under additive AA+protein OLS adjustment across 15 AlphaFold2 proteins (`3,181` residues), `37.3%–52.3%` of active orthogonal latents show strong adjusted structural associations (`|d_resid| ≥ 0.50`, `2.3×–3.2×` above a single within-protein permutation null; comparable to Raw-Matryoshka `43.4%–46.3%`), highlighting multi-protein contact hubs (`#38`, `#1073`), Cβ core-burial (`#648`), α-helix (`#954`), and low-pLDDT confidence (`#1201`) features across CALM1, GFP, and DHFR.
- **Leave-One-Protein-Out (LOPO) ProteinGym DMS Transfer (`5,250` variants, 15 distinct proteins):** Coupling the separated local frame with compact `1×` Orth-Matryoshka prefixes outperforms `1×` Raw-Matryoshka on `13/15` held-out proteins (`+0.0075` mean Δ Spearman ρ, unadjusted `p = 0.0054`), whereas the incremental gain over the separated local channel alone (`+0.0022 Δρ`, `9/15`, `p = 0.39`) is non-significant and no sparse probe surpasses ESM-2 650M wild-type-marginal (WT-marginal) likelihoods after Holm correction.

## Repository Structure

```text
├── experiments/       # Core PyTorch/ESM experiment execution scripts (SWISS-PROT W-curves, 3-seed SAEs, causal/atlas/DMS suites)
├── notebooks/         # Google Colab extension template for scaling Identity-Orthogonal SAEs to ESM-2 3B (Layer 33; not executed for manuscript metrics)
├── pymol/             # Atomic case-study extraction, PyMOL rendering scripts, AF2 PDBs, and interactive .pse sessions
├── results/           # Complete verified JSON and CSV numerical ledgers (master_paper2_metrics.json, etc.)
├── figures/           # Final 300-DPI main (Figs. 1–8) and supplementary (Figs. S1–S2) figures
└── paper/             # Standard Preprint PDF and Supplementary Information PDF
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. All-layer W-curve across ESM-2 (35M/150M/650M) and ESM-C (600M)
python experiments/exp_p3_multifamily_all_layers.py

# 2. Train 3-seed Identity-Orthogonal TopK & Matryoshka SAEs (ESM-2 150M L27 & 650M L30)
python experiments/exp_p1_identity_orthogonal_sae.py
python experiments/exp_p2_650m_l30_orth_sae_and_allostery.py

# 3. 15-protein additive-adjusted structural atlas, symmetric <mask> coupling, and ProteinGym LOPO benchmark
python experiments/exp_p4_15fold_biophysical_atlas.py
python experiments/exp_p5_cross_fold_transfer_dms.py
python experiments/exp_round2_lab_in_the_loop_repairs.py
```

For interactive 3D inspection of calmodulin (`M72L`), GFP (`N144A`), and DHFR structural features, open any `.pse` file in `pymol/sessions/` using open-source [PyMOL](https://www.pymol.org/).

## Acknowledgments

3D protein visualizations and interactive `.pse` sessions were generated with open-source [PyMOL](https://www.pymol.org/).
