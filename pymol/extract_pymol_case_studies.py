#!/usr/bin/env python3
"""
Extract real AF2 3D PDB files for CALM1, GFP, and DHFR plus:
  1. Exact real Stage-P2 evaluation mutations where Orth-Matryoshka recovers <mask> 3D allostery
     strongly (with exact mutated site m, closest 3D contact c* < 8 A, matched non-contact nc* > 14 A,
     C-beta distances, and exact WT/mutant sequence windows!).
  2. Exact activated residue positions (1-indexed PDB resseq) on CALM1, GFP, and DHFR for our verified
     cross-fold Orth-Matryoshka pure-3D switches:
       - 650M #1073 (pan-fold 3D contact hub, 13/15 folds, d=+1.68)
       - 150M #38   (pan-fold 3D contact hub, 15/15 folds, d=+1.43)
       - 650M #648  (positive 10 A core burial, 11/15 folds, d=+1.41)
       - 650M #954  (alpha-helix geometry, 11/15 folds, d=+1.30)
       - 650M #1201 (local flexibility / low pLDDT, 8/15 folds, d=-2.33)

Saves extracted PDBs and `pymol_case_studies.json` into `Paper2_Beyond_Alphabet_Contextual_PLM_SAEs/pymol_assets/`.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, EsmForMaskedLM

ROOT = Path(r"H:\Projects\Research\Mech Interpretabil;ity of Biological FM\Papers and Submissions\BICOB-2027")
P1_SCRIPTS = ROOT / "BICOB_2027_Final_Experiments" / "scripts"
P2 = ROOT / "Paper2_Beyond_Alphabet_Contextual_PLM_SAEs"
P2_SCRIPTS = P2 / "scripts"
P2_CKPT = P2 / "checkpoints"
ASSETS = P2 / "pymol_assets"
ASSETS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P1_SCRIPTS))
sys.path.insert(0, str(P2_SCRIPTS))
import exp_round2_reviewer_repairs as r2
import exp_p0_go_nogo_probe as p0
import exp_p1_identity_orthogonal_sae as p1mod
import exp_p2_650m_l30_orth_sae_and_allostery as p2mod

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = p0.load_pg_folds()

    z_ref = zipfile.ZipFile(r2.STAGE2B_ZIP)
    ref_df = pd.read_csv(z_ref.open("Stage-2B Ablation Results/cache/DMS_substitutions_reference.csv"))
    ref_map = {row["DMS_id"]: row for _, row in ref_df.iterrows()}
    z_af2 = zipfile.ZipFile(p0.PG_AF2_ZIP)
    af2_names = {Path(n).name: n for n in z_af2.namelist() if n.endswith(".pdb")}

    targets = [
        ("CALM1_HUMAN_Weile_2017", "CALM1"),
        ("GFP_AEQVI_Sarkisyan_2016", "GFP"),
        ("DYR_ECOLI_Nguyen_2023", "DHFR"),
    ]

    pdb_paths = {}
    for dms_id, short in targets:
        pdb_file = str(ref_map[dms_id]["pdb_file"]).strip()
        out_pdb = ASSETS / f"{short}.pdb"
        out_pdb.write_bytes(z_af2.read(af2_names[pdb_file]))
        pdb_paths[short] = str(out_pdb)
        print(f"Extracted {out_pdb} ({out_pdb.stat().st_size:,} bytes)")

    # Load ESM-2 650M L30 & Orth_Matryoshka_650M + Raw_Matryoshka_650M
    tok650 = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D", local_files_only=True)
    mod650 = EsmForMaskedLM.from_pretrained("facebook/esm2_t33_650M_UR50D", torch_dtype=torch.float16, local_files_only=True).to(device).eval()
    aa650 = torch.tensor([tok650.convert_tokens_to_ids(a) for a in AA_LIST], device=device)
    l30 = mod650.esm.encoder.layer[30]

    ckpt650 = torch.load(P2_CKPT / "esm2_650M_L30_p2_3seed_checkpoints.pt", map_location="cpu", weights_only=False)
    mu650 = torch.tensor(ckpt650["mu_tr"][0], device=device, dtype=torch.float32)
    Q650 = torch.tensor(ckpt650["Q_nuis"], device=device, dtype=torch.float32)
    m650 = ckpt650["metrics"]
    sae_om650 = p2mod.SingleSeedSAE650M(1280, 10240, 32, 42, matryoshka=True).to(device).eval()
    sae_om650.load_state_dict(ckpt650["seed0_state_dicts"]["Orth_Matryoshka_650M"], strict=True)
    sae_rm650 = p2mod.SingleSeedSAE650M(1280, 10240, 32, 42, matryoshka=True).to(device).eval()
    sae_rm650.load_state_dict(ckpt650["seed0_state_dicts"]["Raw_Matryoshka_650M"], strict=True)

    def fwd_l30(input_ids, attn_mask, p_pos=None, p_vec=None):
        cache = {}
        def hfn(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            cache["h"] = h.detach().float()
            if p_pos is not None:
                hn = h.clone()
                hn[0, 1 + p_pos] = (hn[0, 1 + p_pos].float() + p_vec).to(hn.dtype)
                return (hn,) + o[1:] if isinstance(o, tuple) else hn
            return o
        hnd = l30.register_forward_hook(hfn)
        try:
            lg = mod650(input_ids=input_ids, attention_mask=attn_mask).logits.detach().float()
        finally:
            hnd.remove()
        return lg, cache["h"]

    # 1. Pick best intuitive real <mask> allostery mutation on CALM1 and GFP!
    case_studies = {}
    for dms_id, short in [("CALM1_HUMAN_Weile_2017", "CALM1"), ("GFP_AEQVI_Sarkisyan_2016", "GFP")]:
        f = folds[dms_id]
        wt_seq = f["wt_seq"]
        cb = f["cb_coords"]
        best_cand = None
        for (mstr, pos0, wa, ma, mseq, sc) in f["eval"][:20]:
            dists = np.linalg.norm(cb - cb[pos0], axis=1)
            contacts = [j for j in range(len(cb)) if abs(j - pos0) >= 6 and dists[j] < 8.0]
            ncs = [j for j in range(len(cb)) if abs(j - pos0) >= 6 and dists[j] > 14.0]
            if not contacts or not ncs:
                continue
            c_star = min(contacts, key=lambda j: dists[j])
            nc_star = min(ncs, key=lambda j: abs(abs(j - pos0) - abs(c_star - pos0)))
            tw = tok650(wt_seq, return_tensors="pt", truncation=True, max_length=514).to(device)
            tm = tok650(mseq, return_tensors="pt", truncation=True, max_length=514).to(device)
            tw.input_ids[0, 1 + c_star] = tok650.mask_token_id
            tm.input_ids[0, 1 + c_star] = tok650.mask_token_id
            lg_w, h_w = fwd_l30(tw.input_ids, tw.attention_mask)
            lg_m, h_m = fwd_l30(tm.input_ids, tm.attention_mask)
            d_tgt = lg_m[0, 1 + c_star, :][aa650] - lg_w[0, 1 + c_star, :][aa650]
            den = float(torch.dot(d_tgt, d_tgt).item())
            if den < 1e-4:
                continue
            hw_c = h_w[0, 1 + c_star : 2 + c_star]
            hm_c = h_m[0, 1 + c_star : 2 + c_star]
            dh = (hm_c - hw_c)[0]
            dh_nu = (dh @ Q650) @ Q650.T

            def rec_of(pv):
                lg_p, _ = fwd_l30(tw.input_ids, tw.attention_mask, c_star, pv)
                de = lg_p[0, 1 + c_star, :][aa650] - lg_w[0, 1 + c_star, :][aa650]
                return 100.0 * float(torch.dot(de, d_tgt).item()) / den

            # Orth-Mat coupled vs Raw-Mat coupled vs P_nuis alone vs Dense
            hw_o = (hw_c - mu650) - ((hw_c - mu650) @ Q650) @ Q650.T
            hm_o = (hm_c - mu650) - ((hm_c - mu650) @ Q650) @ Q650.T
            dz_o = (sae_om650.encode(hm_o / m650["Orth_Matryoshka_650M"]["norm_scale"]) - sae_om650.encode(hw_o / m650["Orth_Matryoshka_650M"]["norm_scale"]))[0]
            dv_o = (dz_o @ sae_om650.W_dec) * m650["Orth_Matryoshka_650M"]["norm_scale"]
            dv_o_p = dv_o - (dv_o @ Q650) @ Q650.T

            dz_r = (sae_rm650.encode((hm_c - mu650) / m650["Raw_Matryoshka_650M"]["norm_scale"]) - sae_rm650.encode((hw_c - mu650) / m650["Raw_Matryoshka_650M"]["norm_scale"]))[0]
            dv_r = (dz_r @ sae_rm650.W_dec) * m650["Raw_Matryoshka_650M"]["norm_scale"]
            dv_r_p = dv_r - (dv_r @ Q650) @ Q650.T

            r_dn = rec_of(dh)
            r_nu = rec_of(dh_nu)
            r_om = rec_of(dh_nu + dv_o_p)
            r_rm = rec_of(dh_nu + dv_r_p)
            score_sel = (r_om - r_nu) + 0.5 * (r_om - r_rm) if r_dn > 20.0 else -999.0
            cand = {
                "short": short, "dms_id": dms_id, "pdb_path": pdb_paths[short], "seq_len": len(wt_seq),
                "mutant": mstr, "mut_pos1": pos0 + 1, "wt_aa": wa, "mut_aa": ma, "dms_score": round(float(sc), 3),
                "wt_window": wt_seq[max(0, pos0 - 5) : min(len(wt_seq), pos0 + 6)],
                "c_star_pos1": c_star + 1, "c_star_aa": wt_seq[c_star], "c_star_dist_a": round(float(dists[c_star]), 2),
                "c_star_seq_sep": int(abs(c_star - pos0)),
                "nc_star_pos1": nc_star + 1, "nc_star_aa": wt_seq[nc_star], "nc_star_dist_a": round(float(dists[nc_star]), 2),
                "nc_star_seq_sep": int(abs(nc_star - pos0)),
                "rec_dense_pct": round(r_dn, 1), "rec_pnuis_pct": round(r_nu, 1),
                "rec_orth_mat_coupled_pct": round(r_om, 1), "rec_raw_mat_coupled_pct": round(r_rm, 1),
                "select_score": round(score_sel, 2),
            }
            if best_cand is None or cand["select_score"] > best_cand["select_score"]:
                best_cand = cand
        case_studies[short] = best_cand
        print(f"Selected {short} case study:", best_cand)

    # 2. Extract exact active residues for pan-fold 3D switches on CALM1, GFP, and DHFR!
    switch_maps = {}
    for dms_id, short in targets:
        seq = folds[dms_id]["wt_seq"]
        t = tok650(seq, return_tensors="pt", truncation=True, max_length=514).to(device)
        _, h = fwd_l30(t.input_ids, t.attention_mask)
        h_s = h[0, 1 : 1 + len(seq)]
        ho = (h_s - mu650) - ((h_s - mu650) @ Q650) @ Q650.T
        z650 = sae_om650.encode(ho / m650["Orth_Matryoshka_650M"]["norm_scale"]).cpu().numpy()
        switch_maps[short] = {
            "pdb_path": pdb_paths[short], "seq_len": len(seq),
            "f650_1073_3d_hub": [int(i + 1) for i in np.where(z650[:, 1073] > 0)[0]],
            "f650_648_core_burial": [int(i + 1) for i in np.where(z650[:, 648] > 0)[0]],
            "f650_954_alpha_helix": [int(i + 1) for i in np.where(z650[:, 954] > 0)[0]],
            "f650_1201_flexibility": [int(i + 1) for i in np.where(z650[:, 1201] > 0)[0]],
        }

    del mod650, sae_om650, sae_rm650
    torch.cuda.empty_cache()

    # Also get 150M #38 (15/15 pan-fold 3D contact hub) & #431 (core burial)!
    tok150 = AutoTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True)
    mod150 = EsmForMaskedLM.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True).to(device).eval()
    l27 = mod150.esm.encoder.layer[27]
    ckpt150 = torch.load(P2_CKPT / "esm2_150M_L27_p1_3seed_checkpoints.pt", map_location="cpu", weights_only=False)
    mu150 = torch.tensor(ckpt150["mu_tr"][0], device=device, dtype=torch.float32)
    Q150 = torch.tensor(ckpt150["Q_nuis"], device=device, dtype=torch.float32)
    m150 = ckpt150["metrics"]
    sae_om150 = p1mod.TrainableFusedMultiSeedSAE(640, 5120, 32, (42, 137, 2027), matryoshka=True).to(device).eval()
    sae_om150.load_state_dict(ckpt150["state_dicts"]["Orth_Matryoshka"], strict=True)

    for dms_id, short in targets:
        seq = folds[dms_id]["wt_seq"]
        t = tok150(seq, return_tensors="pt", truncation=True, max_length=514).to(device)
        cache = {}
        hnd = l27.register_forward_hook(lambda _m, _i, o: cache.setdefault("h", (o[0] if isinstance(o, tuple) else o).detach()))
        try:
            _ = mod150(input_ids=t.input_ids, attention_mask=t.attention_mask)
        finally:
            hnd.remove()
        hs = cache["h"][0, 1 : 1 + len(seq)].float()
        ho = (hs - mu150) - ((hs - mu150) @ Q150) @ Q150.T
        z150 = sae_om150.encode_all(ho / m150["Orth_Matryoshka"]["norm_scale"])[0].cpu().numpy()
        switch_maps[short]["f150_38_panfold_hub"] = [int(i + 1) for i in np.where(z150[:, 38] > 0)[0]]
        switch_maps[short]["f150_431_core_burial"] = [int(i + 1) for i in np.where(z150[:, 431] > 0)[0]]
        print(f"Switch counts on {short}:", {k: len(v) for k, v in switch_maps[short].items() if isinstance(v, list)})

    out = {"allosteric_case_studies": case_studies, "switch_residue_maps": switch_maps}
    out_p = ASSETS / "pymol_case_studies.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
