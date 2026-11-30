<div align="center">

# Beyond Sequence Identity: Orthogonal Sparse Autoencoders Isolate 3D Structural and Allosteric Circuits in Protein Language Models

**Mechanistic interpretability, pre-SAE linear local-confound projection, symmetric `<mask>` activation patching, exploratory 3D structural atlases, and ProteinGym LOPO benchmarks across ESM-2 & ESM-C.**

[![Preprint PDF](https://img.shields.io/badge/Paper-Preprint_PDF-0F2942?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](paper/Beyond_Sequence_Identity_Orthogonal_PLM_SAEs.pdf)
[![Supplementary](https://img.shields.io/badge/Supplement-Note_S1_+_Tables_S1--S7-047857?style=for-the-badge&logo=readthedocs&logoColor=white)](paper/Supplementary_Information.pdf)
[![Colab 3B](https://img.shields.io/badge/Colab_Template-ESM--2_3B-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](notebooks/Paper2_Colab_ESM2_3B_IdentityOrthogonal_SAE.ipynb)
[![PyMOL](https://img.shields.io/badge/3D_Sessions-Open--Source_PyMOL-7C3AED?style=for-the-badge)](pymol/sessions/)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=for-the-badge)](LICENSE)

</div>

<p align="center">
  <img src="figures/fig1_v4_ccis_overview.png" width="96%" alt="Graphical Overview of Identity-Orthogonal Sparse Autoencoders in Protein Language Models"/>
</p>
<p align="center">
  <em><b>Figure 1. Graphical Overview.</b> Pre-SAE orthogonal projection separates a training-derived rank-105 additive local sequence-and-position subspace before sparse dictionary learning, eliminating single-amino-acid-pure latents (0/13,431) while allowing controlled recombination with the local channel for symmetric masked-partner patching and exploratory 3D structural mapping.</em>
</p>

---

## Why Identity-Orthogonal Sparse Autoencoders?

Protein language models (PLMs) such as **ESM-2** and **ESM-C** infer 3D contacts and mutational effects directly from single sequences, yet standard sparse autoencoders (SAEs) trained on raw hidden states allocate substantial capacity to **local sequence bookkeeping**—memorizing the center amino acid, immediate $\pm 2$ flanking residues, and relative chain position—rather than non-local folded context.

**Identity-Orthogonal SAEs (Orth-SAEs)** resolve this confound geometrically *before* dictionary learning begins:

1. **Estimate a frozen local sequence-and-position subspace strictly on native training sequences:** For each residue at index $i$ in a sequence of length $L$, we build a 110-column linear design vector $x_i$ concatenating:
   - a 20-D one-hot indicator of the center amino acid,
   - four 21-D one-hot indicators for immediate flanking offsets $i-2, i-1, i+1, i+2$ (20 amino acids + boundary sentinel), and
   - six positional scalars $\left[\frac{i}{L-1},\; \left(\frac{i}{L-1}\right)^2,\; \mathbb{I}(i<5),\; \mathbb{I}(L-1-i<5),\; \log L,\; \frac{1}{L}\right]$.
2. **Construct an exact orthonormal projector $P_{\mathrm{local}}$:** After centering hidden states $h_i \in \mathbb{R}^D$ by the training-buffer mean $\mu$, we fit ridge regression ($\lambda = 10^{-4}$), stack the center-AA mean basis with the ridge coefficient rows, and compute thin SVD to obtain $Q \in \mathbb{R}^{D \times r}$ (observed rank $r = 105$, $\max \|Q^\top Q - I\| \approx 3.6 \times 10^{-7}$).
3. **Orthogonally partition hidden states (Pythagorean split):**
   $$h - \mu \;=\; \underbrace{P_{\mathrm{local}}(h - \mu)}_{h_{\mathrm{local}}\text{ (bypassed local frame)}} \;\oplus\; \underbrace{(I - P_{\mathrm{local}})(h - \mu)}_{h_{\mathrm{ctx}}\text{ (non-local residual fed to Orth-SAE)}}, \qquad P_{\mathrm{local}} = Q Q^\top$$
4. **Train global TopK ($k=32$) and nested Matryoshka SAEs solely on $h_{\mathrm{ctx}}$, then recombine for conditional patching:**
   - For **interpretation**, the dictionary never sees local identity or flanking/terminal coordinates ($0.00\%$ single-AA-pure latents; $12\times\text{–}36\times$ lower decoder nuisance energy).
   - For **causal output reconstruction**, downstream transformer blocks require both the local frame and the non-local update, so we recombine both channels symmetrically: $\Delta \hat{h}_{\mathrm{coupled}} = P_{\mathrm{local}}\Delta h + \Delta \hat{h}_{\mathrm{ctx}}$.

<details>
<summary><b>Click to expand: Geometric Residualization &amp; 5-Step Masked-Partner Patching Walkthrough (Supplementary Figs. S1 &amp; S2)</b></summary>
<br/>
<p align="center">
  <img src="figures/supp_fig_s1_orthogonal_residualization.png" width="94%" alt="Supplementary Figure S1: Orthogonal Residualization Geometry"/>
</p>
<p align="center">
  <em><b>Supplementary Fig. S1.</b> Geometric view of rank-105 pre-SAE orthogonal projection and exact energy conservation.</em>
</p>
<p align="center">
  <img src="figures/supp_fig_s2_pipeline_5step.png" width="94%" alt="Supplementary Figure S2: 5-Step Coupled Patching Pipeline"/>
</p>
<p align="center">
  <em><b>Supplementary Fig. S2.</b> End-to-end five-step symmetric <code>&lt;mask&gt;</code> patching walkthrough illustrated on human calmodulin (M72L → <code>&lt;mask&gt;</code> Val56).</em>
</p>
</details>

---

## Core Mechanistic Findings

### 1. Conserved Four-Phase W-Curve & Late-Layer 3D Contact Coupling

Across **111 transformer blocks** spanning four models from two independent architectures (**ESM-2 35M / 150M / 650M** and **ESM-C 600M**), held-out local subspace energy follows a conserved **four-phase W-shaped trajectory**: dropping from `100.0%` at the input embedding down to a mid-network trough of `13.5%–14.1%` at `66%–73%` depth (`4.7%–5.3%` above a rank-105 Haar-random baseline), before rebounding sharply at the output layer (`43.8%–59.9%`) to decode tokens.

<p align="center">
  <img src="figures/fig3_v4_ccis_wcurve.png" width="96%" alt="Figure 3: Four-Phase W-Curve and Final-Layer 3D Contact Coupling across ESM-2 and ESM-C"/>
</p>
<p align="center">
  <em><b>Figure 3.</b> (A) Held-out local subspace energy across all 111 layers of ESM-2 and ESM-C (150 disjoint Swiss-Prot test proteins, 35,907 residues). (B) Late-layer conditional non-local recovery peaking at ESM-2 650M block 30 (+9.80 pp, transductive sweep) and ESM-C 600M block 31 (+10.85 pp, train-only sweep; 11.5× above scrambled gibberish). (C) Final-layer off-site responses are 5.8×–8.3× stronger at 3D contacts (&lt;8 Å, |j−m| ≥ 6) than at nearest-separation non-contacts (&gt;14 Å).</em>
</p>

| Model (Blocks, Dim.) | Input Emb. Local Energy | Trough Block (Depth) | Trough Raw Local Energy | Final Block Raw Energy | Late Contextual Peak &amp; Protocol |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **ESM-2 35M** (12L, 480D) | `100.0%` | L08 (73%) | `39.6%` | `55.5%` | Small-scale baseline |
| **ESM-2 150M** (30L, 640D) | `100.0%` | L21 (72%) | `27.5%` | `52.0%` | **L27 (93%):** 3-seed train-only SAEs |
| **ESM-2 650M** (33L, 1280D) | `100.0%` | L21 (66%) | `13.5%` | `43.8%` | **L30 (94%):** `+9.80 pp` (transductive sweep); train-only SAEs |
| **ESM-C 600M** (36L, 1152D) | `100.0%` | L25 (71%) | `14.1%` | `59.9%` | **L31 (89%):** `+10.85 pp` (strictly train-only; `11.5×` vs. gibberish) |

---

### 2. Atomic 3D Masked-Partner Patching (Calmodulin & GFP)

To test whether sparse orthogonal latents mediate conditional logit shifts across 3D space without local amino-acid leakage at the readout site, we place a `<mask>` token at a distant 3D contact partner $c^*$ (`<8 Å`, $|c^* - m| \ge 6$), introduce a point mutation at $m$, and patch only the reconstructed block-30 representation at $c^*$ before running the two remaining blocks (`L31–L32`), final LayerNorm, and LM head. Recovery is measured via the exact 20-AA directional logit projection:

$$\mathrm{Recovery}\,(\%) \;=\; 100 \cdot \frac{\Delta l_{\mathrm{patch}} \cdot \Delta l_{\mathrm{full}}}{\|\Delta l_{\mathrm{full}}\|_2^2}$$

<p align="center">
  <img src="figures/fig4_v4_ccis_pymol_allostery.png" width="96%" alt="Figure 4: Atomic 3D PyMOL Case Studies on CALM1 M72L and GFP N144A"/>
</p>
<p align="center">
  <em><b>Figure 4.</b> Illustrative atomic 3D case studies (selected from mutations with dense recovery &gt;20% and favorable Orth-Mat separation) rendered in open-source PyMOL: <b>CALM1 M72L → <code>&lt;mask&gt;</code> Val56</b> (4.06 Å, 16 aa apart; Coupled Orth-Mat <code>78.8%</code> vs. Local alone <code>33.2%</code> vs. Coupled Raw-Mat <code>−22.9%</code> opposite-direction shift) and <b>GFP N144A → <code>&lt;mask&gt;</code> Asn170</b> (3.24 Å, 26 aa apart; Coupled Orth-Mat <code>101.8%</code> directional overshoot vs. Local alone <code>40.3%</code> vs. Coupled Raw-Mat <code>13.7%</code>).</em>
</p>

---

### 3. Cohort Masked Coupling, Residual FVU & Dictionary Health

Across all **9 held-out non-GB1 proteins (`156` contact-paired mutations, seed-0 ESM-2 650M block 30)**:
- **Coupled vs. Local Alone:** Recombining Orth-Matryoshka with the separated local frame lifts median directional logit projection from `6.06%` (local alone) to `10.83%` (**`+6.25 pp`** median paired difference, **8/9 proteins positive**, nominal exact Wilcoxon `p = 0.012`; Holm-adjusted `p = 0.070` across 7 stored contrasts).
- **Symmetric Raw Control:** Comparing coupled Orth-Matryoshka (`10.83%`) against symmetric coupled Raw-Matryoshka (`11.42%`) detects **no significant difference (`p = 0.73`)**—confirming pre-SAE projection removes local-identity leakage without degrading conditional output reconstruction.
- **Spatial Specificity:** At nearest-separation non-contacts (`>14 Å`; `67/156` exact separation matches, max mismatch `17 aa`), the median dense masked logit-norm shift drops to **`0.396×`** of the 3D-contact shift (`‖Δl_NC‖ / ‖Δl_C‖`).
- **Protein-Specific Routing:** Cross-protein top-24 $|\Delta z|$ Jaccard overlap across 10 real proteins is **`0.044` (Orth-TopK)** and **`0.107` (Orth-Matryoshka)**—**`4.0×` to `7.3×` lower** than between scrambled gibberish sequences.

<p align="center">
  <img src="figures/fig5_v4_ccis_cohort.png" width="96%" alt="Figure 5: Cohort Masked Coupling, Seed-0 Residual FVU, and Cross-Protein Routing"/>
</p>
<p align="center">
  <em><b>Figure 5.</b> (A) 9-protein symmetric <code>&lt;mask&gt;</code> coupling cohort (156 mutations, seed-0). (B) Seed-0 matched projected-output residual FVU across 150M L27 and 650M L30. (C) Seed-0 top-24 |Δz| Jaccard routing overlap across 10 real proteins vs. scrambled gibberish controls.</em>
</p>

| Architecture (Scale, Width) | 3-Seed Native FVU (Mean ± SD) | Seed-0 Matched Resid. FVU (↓) | 3-Seed Dead Latents (%) | Decoder Nuisance Energy (↓) | Seed-0 Single-AA-Pure (≥90%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw-Matryoshka** (150M L27, 5,120) | `0.4460 ± 0.0008` | `0.608` | `0.36% ± 0.05%` | `0.1934` (`1.0×`) | `25 / 1,959` (`1.28%`) |
| **Orth-TopK** (150M L27, 5,120) | `0.5579 ± 0.0017` | `0.547` | `0.00% ± 0.00%` | `0.0053` (**`36.4×` lower**) | **`0 / 4,165` (`0.00%`)** |
| **Orth-Matryoshka** (150M L27, 5,120) | `0.5794 ± 0.0013` | `0.565` | `0.42% ± 0.10%` | `0.0746` (**`2.6×` lower**) | **`0 / 2,153` (`0.00%`)** |
| **Raw-Matryoshka** (650M L30, 10,240) | `0.5968 ± 0.0007` | `0.717` | `1.47% ± 0.12%` | `0.1006` (`1.0×`) | `26 / 2,645` (`0.98%`) |
| **Orth-TopK** (650M L30, 10,240) | `0.7082 ± 0.0001` | `0.695` | `0.08% ± 0.02%` | `0.0085` (**`11.8×` lower**) | **`0 / 4,026` (`0.00%`)** |
| **Orth-Matryoshka** (650M L30, 10,240) | `0.7147 ± 0.0007` | `0.700` | `0.81% ± 0.02%` | `0.0435` (**`2.3×` lower**) | **`0 / 3,087` (`0.00%`)** |

---

### 4. Exploratory 15-Protein 3D Structural Atlas & Multi-Protein PyMOL Switches

Auditing seed-0 features active on $\ge 10$ residues across **15 AlphaFold2 proteins (`3,181` residues)** using additive AA+protein OLS covariate adjustment confirms `0 / 13,431 (0.00%)` single-AA-pure features across all four orthogonal families, while `37.3%–52.3%` show strong adjusted structural associations ($|d_{\mathrm{resid}}| \ge 0.50$, **`2.3×–3.2×`** above a single within-protein permutation null; comparable to Raw-Matryoshka `43.4%–46.3%`).

<p align="center">
  <img src="figures/fig6_v4_ccis_pymol_switches.png" width="96%" alt="Figure 6: PyMOL 3D Visualizations of Multi-Protein Structural Switches"/>
</p>
<p align="center">
  <em><b>Figure 6.</b> Exploratory multi-protein structural features (active across ≥5 proteins, ≥30 residues, &lt;45% from any single protein) projected onto CALM1, GFP, and DHFR structures in open-source PyMOL: long-range 3D contact hubs (<code>150M #38</code>, <code>650M #1073</code>), 10 Å Cβ core burial (<code>150M #648</code>), α-helix geometry (<code>150M #954</code>), and low-pLDDT confidence segments (<code>650M #1201</code>).</em>
</p>

<p align="center">
  <img src="figures/fig7_v4_ccis_atlas.png" width="96%" alt="Figure 7: 15-Protein Exploratory Structural Atlas Summary"/>
</p>
<p align="center">
  <em><b>Figure 7.</b> (A) Strong AA+protein-adjusted structural association fractions vs. single within-protein permutation nulls across all 6 seed-0 SAE families. (B) Matryoshka coarse-to-fine hierarchy showing higher median |d_resid| in wider 8× tail features relative to compact 1× prefixes at 150M L27.</em>
</p>

---

### 5. ProteinGym DMS Transfer (LOPO) & Transparent Scope Bounds

On **5,250 experimental ProteinGym mutations** across **15 distinct proteins** (`350` variants per target; zero-shot baseline = ESM-2 650M **wild-type-marginal [WT-marginal]** log-odds likelihood):
- **Coupled Compact Prefix vs. Raw Prefix (LOPO):** Recombining the separated local frame with compact `1×` Orth-Matryoshka prefixes outperforms `1×` Raw-Matryoshka on **`13/15` held-out proteins** (`+0.0075` mean $\Delta\rho$, unadjusted `p = 0.0054`).
- **Incremental Gain vs. Local-Only & Zero-Shot Bounds:** The incremental LOPO gain of `Coupled Orth` over the separated **local channel alone (`105D`)** is `+0.0022` $\Delta\rho$ (`9/15` proteins, `p = 0.39`, non-significant), and **no sparse probe family significantly surpasses WT-marginal ESM-2 650M** after Holm-Bonferroni correction across the six baseline comparisons. Orthogonal SAEs therefore serve best as **controlled mechanistic interpretability tools** rather than replacements for dense variant-effect predictors.

<p align="center">
  <img src="figures/fig8_v4_ccis_dms.png" width="96%" alt="Figure 8: ProteinGym DMS Benchmark across 15 Distinct Proteins"/>
</p>
<p align="center">
  <em><b>Figure 8.</b> Experimental ProteinGym benchmark (5,250 variants, 15 distinct proteins, seed-0). (A) Same-protein 5-part GroupKFold holdout vs. WT-marginal ESM-2 650M. (B) Leave-One-Protein-Out (LOPO) transfer explicitly comparing Coupled Orth against both 1× Raw-Matryoshka (<code>+0.0075 Δρ</code>, 13/15, <code>p = 0.0054</code>) and Local-only 105D (<code>+0.0022 Δρ</code>, 9/15, <code>p = 0.39</code>, ns).</em>
</p>

<details>
<summary><b>Click to expand: Corpus Splits, Prefix Extraction Buffers &amp; Dataset Design (Figure 2)</b></summary>
<br/>
<p align="center">
  <img src="figures/fig2_v4_ccis_benchmarks.png" width="94%" alt="Figure 2: Native Swiss-Prot Corpus Buffers and 15-Protein Evaluation Benchmarks"/>
</p>
<p align="center">
  <em><b>Figure 2.</b> Exact sequential prefix buffers extracted from the 1,600-protein reviewed Swiss-Prot cache (133 proteins for the 111-layer W-curve; 440/436 proteins for 131,072-token 150M/650M SAE training), 150 disjoint Swiss-Prot test proteins (35,907 residues), and the 15-protein AlphaFold2 / ProteinGym evaluation cohort (0% exact sequence overlap; max 5-mer ≤ 9.4%).</em>
</p>
</details>

---

## Interactive 3D PyMOL Sessions

All 3D structural figures can be rotated, inspected at atomic resolution, and re-rendered locally using open-source **[PyMOL](https://www.pymol.org/)**:

| Protein &amp; Phenomenon | Interactive `.pse` Session | AlphaFold2 PDB |
| :--- | :--- | :--- |
| **CALM1 (`M72L → <mask> Val56`, 4.06 Å)** | [`CALM1_allostery_overview.pse`](pymol/sessions/CALM1_allostery_overview.pse) · [`CALM1_M72L_mutated.pse`](pymol/sessions/CALM1_M72L_mutated.pse) | [`CALM1.pdb`](pymol/structures/CALM1.pdb) |
| **GFP (`N144A → <mask> Asn170`, 3.24 Å)** | [`GFP_allostery_overview.pse`](pymol/sessions/GFP_allostery_overview.pse) | [`GFP.pdb`](pymol/structures/GFP.pdb) |
| **Multi-Protein Structural Switches (CALM1 / GFP / DHFR)** | [`CALM1_switches_3d.pse`](pymol/sessions/CALM1_switches_3d.pse) · [`GFP_switches_3d.pse`](pymol/sessions/GFP_switches_3d.pse) · [`DHFR_switches_3d.pse`](pymol/sessions/DHFR_switches_3d.pse) | [`DHFR.pdb`](pymol/structures/DHFR.pdb) |

---

## Repository Structure

```text
├── experiments/       # Core PyTorch/ESM execution scripts (W-curves, 3-seed SAEs, causal/atlas/DMS suites)
│   ├── exp_p0_go_nogo_probe.py                  # Preliminary local-subspace feasibility probe
│   ├── exp_p1_identity_orthogonal_sae.py        # 3-seed ESM-2 150M L27 Orth-TopK, Orth-Mat & Raw-Mat SAEs
│   ├── exp_p1b_esm2_650m_depth_sweep.py         # All-layer ESM-2 650M causal patching depth sweep
│   ├── exp_p2_650m_l30_orth_sae_and_allostery.py# 3-seed ESM-2 650M L30 SAEs & masked-partner patching
│   ├── exp_p3_multifamily_all_layers.py         # 111-layer W-curve across ESM-2 (35M/150M/650M) & ESM-C 600M
│   ├── exp_p4_15fold_biophysical_atlas.py       # 15-protein additive AA+protein-adjusted structural atlas
│   ├── exp_p5_cross_fold_transfer_dms.py        # 15-protein ProteinGym GroupKFold & LOPO benchmark
│   └── exp_round2_lab_in_the_loop_repairs.py    # Symmetric coupled controls, matched FVU, Jaccard & Holm tests
├── notebooks/         # Google Colab extension template for scaling Orth-SAEs to ESM-2 3B (L33; unexecuted template)
├── pymol/             # Atomic case-study extraction, PyMOL rendering script, AF2 PDBs & interactive .pse sessions
├── results/           # Complete verified JSON and CSV numerical ledgers (master_paper2_metrics.json, etc.)
├── figures/           # Publication 300-DPI main (Figs. 1–8) and supplementary (Figs. S1–S2) figures
└── paper/             # Standard Preprint PDF (15 pp) and Supplementary Information PDF (6 pp)
```

---

## Quick Start

```bash
git clone https://github.com/bharathbolla/identity-orthogonal-plm-saes.git
cd identity-orthogonal-plm-saes
pip install -r requirements.txt

# 1. 111-layer W-curve across ESM-2 (35M / 150M / 650M) and ESM-C (600M)
python experiments/exp_p3_multifamily_all_layers.py

# 2. Train 3-seed Identity-Orthogonal TopK & Matryoshka SAEs (ESM-2 150M L27 & 650M L30)
python experiments/exp_p1_identity_orthogonal_sae.py
python experiments/exp_p2_650m_l30_orth_sae_and_allostery.py

# 3. 15-protein structural atlas, ProteinGym LOPO benchmark & symmetric coupled controls
python experiments/exp_p4_15fold_biophysical_atlas.py
python experiments/exp_p5_cross_fold_transfer_dms.py
python experiments/exp_round2_lab_in_the_loop_repairs.py

# 4. (Optional) Extract atomic case studies & regenerate PyMOL 3D renders
python pymol/extract_pymol_case_studies.py
pymol -cq pymol/render_pymol_3d_figures.py
```

---

## Citation

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@misc{bolla2026orthogonalplmsaes,
  title={Beyond Sequence Identity: Orthogonal Sparse Autoencoders Isolate 3D Structural and Allosteric Circuits in Protein Language Models},
  author={Bharath Bolla},
  year={2026},
  url={https://github.com/bharathbolla/identity-orthogonal-plm-saes}
}
```

</details>

---

## Acknowledgments & License

- 3D protein structure visualizations and interactive `.pse` sessions were generated with open-source **[PyMOL](https://www.pymol.org/)**.
- Released under the [MIT License](LICENSE).
