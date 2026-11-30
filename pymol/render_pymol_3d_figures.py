# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#     "pymol-open-source-whl",
# ]
# ///
"""
Render crisp, publication-grade headless PyMOL 3D protein structure panels + .pse sessions
for Paper 2 Version 2 using real AF2 structures and real Stage P2/P4 checkpoint data:
  1. CALM1 M72L allosteric overview (Met72 -> Val56 [4.06 A, sep 16] vs Glu88 [15.30 A, sep 16])
  2. CALM1 M72L wild-type vs. in-silico mutant side-chain zoom (Met72 vs Leu72 facing Val56)
  3. GFP N144A allosteric overview (Asn144 -> Asn170 [5.93 A, sep 26] vs Thr118 [29.16 A, sep 26])
  4. CALM1 3D switch mapping (#648 core burial + #954 alpha-helix + #38 pan-fold hub)
  5. GFP 3D switch mapping (#1073 3D hub + #38 pan-fold hub across beta-barrel)
  6. DHFR 3D switch mapping (#1073 3D hub + #38 pan-fold hub + #648 core burial)

Follows all pymol skill rules: PYOPENGL_PLATFORM=osmesa, finish_launching() before cmd import,
count_atoms verification, cmd.png() software rendering, .pse session export, cmd.quit().
"""
import json
import os
from pathlib import Path

os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import pymol  # type: ignore
pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()

from pymol import cmd  # type: ignore

P2 = Path(r"H:\Projects\Research\Mech Interpretabil;ity of Biological FM\Papers and Submissions\BICOB-2027\Paper2_Beyond_Alphabet_Contextual_PLM_SAEs")
ASSETS = P2 / "pymol_assets"
RENDERS = ASSETS / "renders"
RENDERS.mkdir(parents=True, exist_ok=True)

data = json.loads((ASSETS / "pymol_case_studies.json").read_text(encoding="utf-8"))
cases = data["allosteric_case_studies"]
smaps = data["switch_residue_maps"]


def setup_pub_style():
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("ray_shadow", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_flat_sheets", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_transparency", 0.15)
    cmd.set("stick_radius", 0.24)
    cmd.set("sphere_scale", 0.42)
    cmd.set("dash_gap", 0.22)
    cmd.set("dash_length", 0.30)
    cmd.set("dash_radius", 0.10)
    cmd.set("label_color", "black")
    cmd.set("label_size", 22)
    cmd.set("label_outline_color", "white")
    cmd.set("depth_cue", 0)


def load_verified(pdb_path: str, name: str):
    assert Path(pdb_path).exists(), f"Missing PDB: {pdb_path}"
    cmd.load(pdb_path, name)
    cmd.remove(f"{name} and hydro")
    n_at = cmd.count_atoms(name)
    if n_at == 0:
        print(f"ERROR: failed to load {pdb_path}")
        cmd.quit()
        raise SystemExit(1)
    print(f"Loaded {name} ({n_at} heavy atoms)")


def render_allosteric_pair(key: str):
    cs = cases[key]
    cmd.reinitialize()
    setup_pub_style()
    load_verified(cs["pdb_path"], "prot")

    cmd.hide("everything", "all")
    cmd.show("cartoon", "prot")
    cmd.color("gray85", "prot")
    cmd.color("palecyan", "prot and ss h")
    cmd.color("lightblue", "prot and ss s")

    m_res = cs["mut_pos1"]
    c_res = cs["c_star_pos1"]
    nc_res = cs["nc_star_pos1"]

    cmd.select("mut_site", f"prot and resi {m_res}")
    cmd.select("contact_site", f"prot and resi {c_res}")
    cmd.select("noncontact_site", f"prot and resi {nc_res}")

    # Show sticks + subtle surface highlights for the 3 key sites
    cmd.show("sticks", "mut_site or contact_site or noncontact_site")
    cmd.show("spheres", f"(prot and resi {m_res}+{c_res}+{nc_res} and name CB)")
    cmd.color("tv_red", "mut_site")
    cmd.color("forest", "contact_site")
    cmd.color("slate", "noncontact_site")
    cmd.util.cnc("mut_site or contact_site or noncontact_site")
    cmd.color("tv_red", "mut_site and elem C")
    cmd.color("forest", "contact_site and elem C")
    cmd.color("gray40", "noncontact_site and elem C")

    # Distance dashes: 3D contact (<8 A, bright orange-gold) vs matched non-contact (>14 A, gray)
    cmd.distance("dist_contact", f"prot and resi {m_res} and name CB", f"prot and resi {c_res} and name CB")
    cmd.distance("dist_noncontact", f"prot and resi {m_res} and name CB", f"prot and resi {nc_res} and name CB")
    cmd.color("brightorange", "dist_contact")
    cmd.color("gray50", "dist_noncontact")
    cmd.hide("labels", "dist_contact")
    cmd.hide("labels", "dist_noncontact")

    cmd.orient("prot")
    cmd.zoom("prot", buffer=2.5)
    out_png = RENDERS / f"{key}_allostery_overview.png"
    out_pse = RENDERS / f"{key}_allostery_overview.pse"
    cmd.png(str(out_png), width=1400, height=1050, dpi=300)
    cmd.save(str(out_pse))
    print(f"Rendered {out_png} + {out_pse}")

    # Zoomed WT vs in-silico mutant close-up on CALM1!
    if key == "CALM1":
        cmd.hide("everything", "dist_noncontact")
        cmd.zoom("mut_site or contact_site", buffer=5.8)
        cmd.clip("slab", 32)
        cmd.set("cartoon_transparency", 0.35)
        cmd.show("spheres", f"(prot and resi {c_res} and name CB)")
        cmd.set("sphere_transparency", 0.45, f"prot and resi {c_res}")
        out_wt = RENDERS / f"{key}_wt_closeup.png"
        cmd.png(str(out_wt), width=1100, height=950, dpi=300)
        print(f"Rendered {out_wt}")

        # Mutate M72 -> LEU cleanly via PyMOL slash-selection while verifying all heavy atoms remain!
        view = cmd.get_view()
        cmd.wizard("mutagenesis")
        cmd.get_wizard().set_mode("LEU")
        cmd.get_wizard().do_select(f"/prot///{m_res}/")
        cmd.get_wizard().apply()
        cmd.set_wizard()
        cmd.remove("prot and hydro")
        n_after = cmd.count_atoms("prot")
        resn_after = cmd.get_model(f"prot and resi {m_res} and name CA").atom[0].resn
        print(f"After M72L mutagenesis: resi {m_res} = {resn_after}, total heavy atoms = {n_after}")
        assert resn_after == "LEU" and n_after > 800, f"Mutagenesis failed: {resn_after}, {n_after}"
        cmd.hide("everything", "prot")
        cmd.show("cartoon", "prot")
        cmd.color("gray85", "prot")
        cmd.color("palecyan", "prot and ss h")
        cmd.set("cartoon_transparency", 0.35, "prot")
        cmd.show("sticks", f"prot and resi {m_res}+{c_res}")
        cmd.show("spheres", f"prot and resi {m_res}+{c_res} and name CB")
        cmd.util.cnc(f"prot and resi {m_res}+{c_res}")
        cmd.color("magenta", f"prot and resi {m_res} and elem C")
        cmd.color("forest", f"prot and resi {c_res} and elem C")
        cmd.set("sphere_transparency", 0.45, f"prot and resi {c_res}")
        cmd.set_view(view)
        out_mut = RENDERS / f"{key}_mut_closeup.png"
        out_mut_pse = RENDERS / f"{key}_M72L_mutated.pse"
        cmd.png(str(out_mut), width=1100, height=950, dpi=300)
        cmd.save(str(out_mut_pse))
        print(f"Rendered {out_mut} + {out_mut_pse}")


def render_switch_atlas(short: str):
    sm = smaps[short]
    cmd.reinitialize()
    setup_pub_style()
    load_verified(sm["pdb_path"], "prot")

    cmd.hide("everything", "all")
    cmd.show("cartoon", "prot")
    cmd.color("gray88", "prot")
    cmd.set("cartoon_transparency", 0.25)

    def highlight(res_list, sel_name, color_name, style="spheres"):
        if not res_list:
            return
        sel_expr = "prot and resi " + "+".join(str(r) for r in res_list)
        cmd.select(sel_name, sel_expr)
        cmd.color(color_name, sel_name)
        cmd.show("sticks", sel_name)
        if style == "spheres":
            cmd.show("spheres", f"{sel_name} and name CA")
            cmd.set("sphere_scale", 0.55, sel_name)

    # Order: helix (blue) -> core burial (orange) -> pan-fold 150M #38 hub (teal) -> 650M #1073 hub (forest green)
    highlight(sm.get("f650_954_alpha_helix", []), "sw_helix", "marine", style="sticks")
    highlight(sm.get("f650_648_core_burial", []), "sw_burial", "brightorange", style="spheres")
    highlight(sm.get("f150_38_panfold_hub", []), "sw_hub150", "deepteal", style="spheres")
    highlight(sm.get("f650_1073_3d_hub", []), "sw_hub650", "forest", style="spheres")
    if sm.get("f650_1201_flexibility"):
        highlight(sm["f650_1201_flexibility"], "sw_flex", "purple", style="spheres")

    cmd.orient("prot")
    cmd.zoom("prot", buffer=2.2)
    out_png = RENDERS / f"{short}_switches_3d.png"
    out_pse = RENDERS / f"{short}_switches_3d.pse"
    cmd.png(str(out_png), width=1300, height=1050, dpi=300)
    cmd.save(str(out_pse))
    print(f"Rendered {out_png} + {out_pse}")


render_allosteric_pair("CALM1")
render_allosteric_pair("GFP")
render_switch_atlas("CALM1")
render_switch_atlas("GFP")
render_switch_atlas("DHFR")
cmd.quit()
print("ALL PYMOL 3D RENDERS AND .PSE SESSIONS COMPLETE!")
