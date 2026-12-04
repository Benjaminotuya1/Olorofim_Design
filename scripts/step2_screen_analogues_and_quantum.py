"""
Paper 3 — Step 2 & 3:
  Multi-Objective Screening of 24 Rationally Designed Olorofim (F901318) Analogues:
    1. Multi-Target AutoDock Vina 1.2.7 Docking across:
       AfDHODH_WT, AfDHODH_G119V, AfDHODH_G119C, AfDHODH_G119S, and HsDHODH_6QU7
    2. 3D Quantum-Mechanical Electronic Structure & Photostability via RDKit Extended Huckel Theory
       (HOMO, LUMO, HOMO-LUMO Gap, Chemical Hardness, Electrophilicity, Estimated pi->pi* lambda)
    3. Clinical Safety / ADMET Profiling (MW, LogP, TPSA, QED, Lipinski, PAINS, Brenk/DILI alerts)
"""
import os, time, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, QED, FilterCatalog, rdEHTTools

warnings.filterwarnings("ignore")

from step1_prepare_and_validate_baseline import smiles_to_pdbqt, run_vina

BASE_DIR = "Paper3_Olorofim_Design"
PREP_DIR = os.path.join(BASE_DIR, "prepared")
LIG_DIR = os.path.join(BASE_DIR, "ligands_25")
DOCK_DIR = os.path.join(BASE_DIR, "docking_screen")
RES_DIR = os.path.join(BASE_DIR, "results")
for d in [LIG_DIR, DOCK_DIR, RES_DIR]:
    os.makedirs(d, exist_ok=True)

POCKET_CENTER = np.array([33.36, -11.56, -22.82])

# 25 Compounds: Parent Olorofim + 24 Rationally Designed Analogues across 4 Medicinal Chemistry Series
LIBRARY = [
    # Parent Reference
    ("Olorofim_Parent", "Parent", "Reference Olorofim (F901318)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCN(CC3)C4=NC=C(C=N4)F)C5=CC=CC=C5"),

    # Series A: Amine / Piperazine Bioisosteres & Steric-Relief Tweaks (CYP3A4 & Photo-oxidation soft spot)
    ("A1_Diazabicyclo", "Series_A_Amine", "Bridged 2,5-diazabicyclo[2.2.1]heptane",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CC4CC3CN4C5=NC=C(C=N5)F)C6=CC=CC=C6"),
    ("A2_33DiF_Pip", "Series_A_Amine", "3,3-Difluoropiperazine (lower amine pKa / CYP block)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCC(F)(F)N(C3)C4=NC=C(C=N4)F)C5=CC=CC=C5"),
    ("A3_2Me_Pip", "Series_A_Amine", "2-Methylpiperazine (alpha-C-H steric shield)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCN(C(C)C3)C4=NC=C(C=N4)F)C5=CC=CC=C5"),
    ("A4_Azetidine_NH", "Series_A_Amine", "3-Aminoazetidine (compact G119 steric relief)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CC(C3)NC4=NC=C(C=N4)F)C5=CC=CC=C5"),
    ("A5_Pyrrolidine_NH", "Series_A_Amine", "3-Aminopyrrolidine (5-membered steric relief)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCC(C3)NC4=NC=C(C=N4)F)C5=CC=CC=C5"),
    ("A6_Homopiperazine", "Series_A_Amine", "1,4-Diazepane (flexible 7-membered amine)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCCN(CC3)C4=NC=C(C=N4)F)C5=CC=CC=C5"),
    ("A7_Piperidine_CH", "Series_A_Amine", "Piperidin-4-yl (removes aniline-like N)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)C3CCN(CC3)C4=NC=C(C=N4)F)C5=CC=CC=C5"),
    ("A8_Piperazinone", "Series_A_Amine", "Piperazin-2-one (amide-locked CYP/photo shield)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCN(C(=O)C3)C4=NC=C(C=N4)F)C5=CC=CC=C5"),

    # Series B: 5-Fluoropyrimidine Electronic & Pi-System Tuning (including Pyridine comparison!)
    ("B1_5CF3_Pyrim", "Series_B_Heterocycle", "5-Trifluoromethylpyrimidine (EWG pi-stabilizer)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCN(CC3)C4=NC=C(C=N4)C(F)(F)F)C5=CC=CC=C5"),
    ("B2_5CN_Pyrim", "Series_B_Heterocycle", "5-Cyanopyrimidine (strong EWG)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCN(CC3)C4=NC=C(C=N4)C#N)C5=CC=CC=C5"),
    ("B3_5F_Pyridine", "Series_B_Heterocycle", "5-Fluoropyridin-2-yl (pyridine pi-system control)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCN(CC3)C4=NC=C(C=C4)F)C5=CC=CC=C5"),
    ("B4_45DiF_Pyrim", "Series_B_Heterocycle", "4,5-Difluoropyrimidine",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCN(CC3)C4=NC(F)=C(F)C=N4)C5=CC=CC=C5"),
    ("B5_5F_Pyrazine", "Series_B_Heterocycle", "5-Fluoropyrazin-2-yl",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCN(CC3)C4=CN=C(F)C=N4)C5=CC=CC=C5"),
    ("B6_Triazine_OMe", "Series_B_Heterocycle", "4-Methoxy-1,3,5-triazin-2-yl",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCN(CC3)C4=NC(=NC=N4)OC)C5=CC=CC=C5"),

    # Series C: Alpha-Ketoamide Photostability & Central Ring DILI-Mitigation Tweaks
    ("C1_MonoAmide", "Series_C_Linker", "Carboxamide (removes Norrish alpha-ketone)",
     "CC1=CC(=C(N1C)C(=O)NC2=CC=C(C=C2)N3CCN(CC3)C4=NC=C(C=N4)F)C5=CC=CC=C5"),
    ("C2_CF2_Amide", "Series_C_Linker", "Alpha-difluoroacetamide (photostable bioisostere)",
     "CC1=CC(=C(N1C)C(F)(F)C(=O)NC2=CC=C(C=C2)N3CCN(CC3)C4=NC=C(C=N4)F)C5=CC=CC=C5"),
    ("C3_NMe_Ketoamide", "Series_C_Linker", "N-Methyl-2-oxoacetamide",
     "CC1=CC(=C(N1C)C(=O)C(=O)N(C)C2=CC=C(C=C2)N3CCN(CC3)C4=NC=C(C=N4)F)C5=CC=CC=C5"),
    ("C4_MetaF_Central", "Series_C_Linker", "2-Fluoro central aniline (blocks DILI quinoneimine)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC(F)=C(C=C2)N3CCN(CC3)C4=NC=C(C=N4)F)C5=CC=CC=C5"),
    ("C5_Pyridine_Central", "Series_C_Linker", "Central pyridine spacer (lower LogP / DILI)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CN=C(C=C2)N3CCN(CC3)C4=NC=C(C=N4)F)C5=CC=CC=C5"),

    # Series D: Pyrrole Headgroup & Multi-Objective Hybrid Leads
    ("D1_DesMe_Pyrrole", "Series_D_Hybrid", "5-Desmethyl pyrrole (steric relief near G119)",
     "CN1C=CC(=C1C(=O)C(=O)NC2=CC=C(C=C2)N3CCN(CC3)C4=NC=C(C=N4)F)C5=CC=CC=C5"),
    ("D2_4F_PhPyrrole", "Series_D_Hybrid", "4-Fluorophenyl pyrrole (blocks CYP hydroxylation)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCN(CC3)C4=NC=C(C=N4)F)C5=CC=C(F)C=C5"),
    ("D3_3Pyr_Pyrrole", "Series_D_Hybrid", "3-Pyridyl pyrrole (lower LogP + HBA)",
     "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCN(CC3)C4=NC=C(C=N4)F)C5=CN=CC=C5"),
    ("D4_Hybrid_CF2_DiFPip", "Series_D_Hybrid", "Hybrid: CF2-amide + 3,3-difluoropiperazine",
     "CC1=CC(=C(N1C)C(F)(F)C(=O)NC2=CC=C(C=C2)N3CCC(F)(F)N(C3)C4=NC=C(C=N4)F)C5=CC=CC=C5"),
    ("D5_Hybrid_Azet_CF2", "Series_D_Hybrid", "Hybrid: CF2-amide + 3-aminoazetidine",
     "CC1=CC(=C(N1C)C(F)(F)C(=O)NC2=CC=C(C=C2)N3CC(C3)NC4=NC=C(C=N4)F)C5=CC=CC=C5"),
]


def compute_quantum_and_admet(smiles):
    mol2d = Chem.MolFromSmiles(smiles)
    if mol2d is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    # ADMET / Drug-likeness descriptors
    mw = Descriptors.MolWt(mol2d)
    logp = Descriptors.MolLogP(mol2d)
    tpsa = Descriptors.TPSA(mol2d)
    hbd = Descriptors.NumHDonors(mol2d)
    hba = Descriptors.NumHAcceptors(mol2d)
    rotb = Descriptors.NumRotatableBonds(mol2d)
    fsp3 = Descriptors.FractionCSP3(mol2d)
    qed_v = QED.qed(mol2d)
    lip_viol = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)

    # PAINS + Brenk structural alerts
    params_p = FilterCatalog.FilterCatalogParams()
    params_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(params_p)
    pains_n = len(pains_cat.GetMatches(mol2d))

    params_b = FilterCatalog.FilterCatalogParams()
    params_b.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(params_b)
    brenk_matches = [m.GetDescription() for m in brenk_cat.GetMatches(mol2d)]

    # 3D Conformer + MMFF94 + Quantum-Mechanical Extended Huckel Theory (EHT)
    mol3d = Chem.AddHs(mol2d)
    p3 = AllChem.ETKDGv3()
    p3.randomSeed = 42
    AllChem.EmbedMolecule(mol3d, p3)
    AllChem.MMFFOptimizeMolecule(mol3d, maxIters=500)

    passed, eht = rdEHTTools.RunMol(mol3d)
    if not passed:
        raise RuntimeError("RDKit EHT failed")
    orb_e = np.array(eht.GetOrbitalEnergies(), dtype=float)  # in eV
    n_elec = int(eht.numElectrons)
    homo_idx = (n_elec // 2) - 1
    lumo_idx = homo_idx + 1
    e_homo = float(orb_e[homo_idx])
    e_lumo = float(orb_e[lumo_idx])
    gap = e_lumo - e_homo
    hardness = gap / 2.0
    mu_chem = (e_homo + e_lumo) / 2.0
    electrophilicity = (mu_chem ** 2) / (2.0 * hardness + 1e-8)

    return {
        "MW": round(mw, 2), "LogP": round(logp, 2), "TPSA": round(tpsa, 2),
        "HBD": int(hbd), "HBA": int(hba), "RotB": int(rotb), "Fsp3": round(fsp3, 3),
        "QED": round(qed_v, 3), "Lipinski_Viol": lip_viol,
        "PAINS": pains_n, "Brenk_N": len(brenk_matches),
        "Brenk_Alerts": "; ".join(brenk_matches) if brenk_matches else "None",
        "E_HOMO_eV": round(e_homo, 4), "E_LUMO_eV": round(e_lumo, 4),
        "HOMO_LUMO_Gap_eV": round(gap, 4), "Hardness_eV": round(hardness, 4),
        "Electrophilicity_eV": round(electrophilicity, 3),
    }


def dock_one(cid, rname, rec_path, lig_path):
    out_p = os.path.join(DOCK_DIR, f"{cid}__{rname}.pdbqt")
    if os.path.exists(out_p) and os.path.getsize(out_p) > 200:
        with open(out_p) as f:
            for ln in f:
                if "REMARK VINA RESULT:" in ln:
                    return cid, rname, float(ln.split(":")[1].split()[0])
    sc = run_vina(rec_path, lig_path, POCKET_CENTER, out_p, box_size=22.0, exhaustiveness=12, seed=42)
    return cid, rname, sc


def main():
    print("=" * 95)
    print("PAPER 3 — STEP 2 & 3: MULTI-OBJECTIVE SCREENING OF 25 OROTOMIDES (DOCKING + EHT QUANTUM + ADMET)")
    print("=" * 95)

    receptors = {
        "Af_WT": os.path.join(PREP_DIR, "AfDHODH_WT.pdbqt"),
        "Af_G119V": os.path.join(PREP_DIR, "AfDHODH_G119V.pdbqt"),
        "Af_G119C": os.path.join(PREP_DIR, "AfDHODH_G119C.pdbqt"),
        "Af_G119S": os.path.join(PREP_DIR, "AfDHODH_G119S.pdbqt"),
        "Hs_6QU7": os.path.join(PREP_DIR, "HsDHODH_6QU7.pdbqt"),
    }

    # 1. Prepare all 25 ligands + compute EHT quantum & ADMET descriptors
    meta_rows = []
    lig_paths = {}
    t0 = time.time()
    for cid, series, desc, smi in LIBRARY:
        lp = os.path.join(LIG_DIR, f"{cid}.pdbqt")
        smiles_to_pdbqt(smi, lp)
        lig_paths[cid] = lp
        qa = compute_quantum_and_admet(smi)
        meta_rows.append({"ID": cid, "Series": series, "Modification": desc, "SMILES": smi, **qa})
    print(f"Prepared 25 3D ligands + EHT quantum electronics + ADMET in {time.time()-t0:.1f}s")

    # 2. Run all 25 x 5 = 125 AutoDock Vina 1.2.7 dockings in parallel across 4 threads!
    t1 = time.time()
    dock_scores = {cid: {} for cid, _, _, _ in LIBRARY}
    jobs = [(cid, rname, rpath, lig_paths[cid]) for cid, _, _, _ in LIBRARY for rname, rpath in receptors.items()]
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(dock_one, *j) for j in jobs]
        done = 0
        for f in as_completed(futs):
            cid, rname, sc = f.result()
            dock_scores[cid][rname] = sc
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"  Completed {done}/{len(jobs)} dockings ({time.time()-t1:.1f}s)")

    # 3. Assemble master screening table & compute Multi-Objective Rescue + Selectivity + Photostability gains
    df = pd.DataFrame(meta_rows)
    for rname in receptors.keys():
        df[rname] = [dock_scores[cid][rname] for cid in df["ID"]]

    # Reference parent values (compute Mean_Mut_Af BEFORE slicing p_row!)
    df["Mean_Mut_Af"] = df[["Af_G119V", "Af_G119C", "Af_G119S"]].mean(axis=1)
    p_row = df[df["ID"] == "Olorofim_Parent"].iloc[0]
    df["Rescue_G119V"] = df["Af_G119V"] - p_row["Af_G119V"]    # negative = BETTER mutant binding than Olorofim!
    df["Rescue_G119C"] = df["Af_G119C"] - p_row["Af_G119C"]
    df["Rescue_MeanMut"] = df["Mean_Mut_Af"] - p_row["Mean_Mut_Af"]
    # Relative Selectivity Gain vs Human HsDHODH (negative = MORE fungal-selective than Olorofim!)
    df["RelSel_WT_vs_Hs"] = (df["Af_WT"] - df["Hs_6QU7"]) - (p_row["Af_WT"] - p_row["Hs_6QU7"])
    df["RelSel_Mut_vs_Hs"] = (df["Mean_Mut_Af"] - df["Hs_6QU7"]) - (p_row["Mean_Mut_Af"] - p_row["Hs_6QU7"])
    # Photostability / Electronic hardness gain (positive = wider HOMO-LUMO gap than Olorofim!)
    df["Delta_Gap_eV"] = df["HOMO_LUMO_Gap_eV"] - p_row["HOMO_LUMO_Gap_eV"]

    # Composite Multi-Objective Score (higher = better: mutant rescue + relative selectivity + wider gap + higher QED - Brenk alerts)
    def z(s):
        return (s - s.mean()) / (s.std() + 1e-8)
    df["MO_Score"] = (
        -0.35 * z(df["Mean_Mut_Af"])
        - 0.25 * z(df["RelSel_Mut_vs_Hs"])
        + 0.20 * z(df["HOMO_LUMO_Gap_eV"])
        + 0.15 * z(df["QED"])
        - 0.05 * z(df["Brenk_N"])
    )
    df = df.sort_values("MO_Score", ascending=False).reset_index(drop=True)
    out_csv = os.path.join(RES_DIR, "olorofim_25_analogues_master_screen.csv")
    df.to_csv(out_csv, index=False)

    print("\n" + "=" * 95)
    print("TOP 10 MULTI-OBJECTIVE OROTOMIDE CANDIDATES vs. PARENT OLOROFIM")
    print("=" * 95)
    cols_show = ["ID", "Af_WT", "Af_G119V", "Af_G119C", "Hs_6QU7", "Rescue_MeanMut", "RelSel_Mut_vs_Hs", "HOMO_LUMO_Gap_eV", "QED", "Brenk_N", "MO_Score"]
    top_view = df.head(10)[cols_show]
    print(top_view.to_string(index=False))
    print("\nPARENT OLOROFIM REFERENCE ROW:")
    print(df[df["ID"] == "Olorofim_Parent"][cols_show].to_string(index=False))
    print(f"\nSaved complete 25-compound master table to {out_csv}")


if __name__ == "__main__":
    main()
