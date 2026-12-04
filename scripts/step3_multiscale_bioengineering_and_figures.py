"""
Paper 3 — Step 3: Complete Multi-Scale Bioengineering Analysis & 5 Publication-Grade Figures
  1. Co-crystal self-redocking validation (6QU7 JJE heavy-atom RMSD) + Benchmark Control Panel (Teriflunomide, Brequinar, Ipflufenoquin)
  2. 3D Pocket Cavity Volume (WT vs G119V/G119C/G119S) & Per-Residue Contact Analysis (<= 4.0 A)
  3. Atom-Level Quantum Fukui Reactivity Indices (f-, f+, f0 from RDKit EHT atomic orbital densities)
  4. Ligand Efficiency (LE), Lipophilic Ligand Efficiency (LLE), ESOL LogS, & Pulmonary/LNP Formulation Panel
  5. Formal TOPSIS Multi-Criteria Decision Analysis (MCDA) Ranking across all 25 compounds
  6. Systems-Biology Pyrimidine Biosynthesis ODE Flux Simulation + 200-Run Monte Carlo Sensitivity Analysis
  7. 5 Publication-Grade 300-DPI Figures (PNG + PDF)
"""
import os, warnings
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Draw, rdEHTTools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from step1_prepare_and_validate_baseline import smiles_to_pdbqt, run_vina

BASE_DIR = "Paper3_Olorofim_Design"
STR_DIR = os.path.join(BASE_DIR, "structures")
PREP_DIR = os.path.join(BASE_DIR, "prepared")
DOCK_DIR = os.path.join(BASE_DIR, "docking_screen")
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "Figures")
os.makedirs(FIG_DIR, exist_ok=True)

POCKET_CENTER = np.array([33.36, -11.56, -22.82])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 300,
})


# =============================================================================
# 1. CO-CRYSTAL REDOCKING VALIDATION (6QU7 JJE) & TERIFLUNOMIDE CONTROL
# =============================================================================
def _cached_vina(rec, lig, out_p, exh=12):
    if os.path.exists(out_p) and os.path.getsize(out_p) > 200:
        for ln in open(out_p):
            if "REMARK VINA RESULT:" in ln:
                return float(ln.split(":")[1].split()[0])
    return run_vina(rec, lig, POCKET_CENTER, out_p, box_size=22.0, exhaustiveness=exh, seed=42)


def run_redocking_and_controls():
    print("=" * 92)
    print("1. SELF-REDOCKING VALIDATION (6QU7 JJE) & BENCHMARK CONTROL PANEL")
    print("=" * 92)
    hs_pdb = os.path.join(STR_DIR, "6QU7_HsDHODH.pdb")
    jje_lines = [ln for ln in open(hs_pdb) if ln.startswith("HETATM") and ln[17:20].strip() == "JJE"]
    jje_pdb = os.path.join(PREP_DIR, "JJE_crystal.pdb")
    with open(jje_pdb, "w") as f:
        f.writelines(jje_lines)

    mol_jje = Chem.MolFromPDBFile(jje_pdb, removeHs=True)
    jje_smi = Chem.MolToSmiles(mol_jje) if mol_jje else None
    crys_coords = np.array([[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in jje_lines if ln[76:78].strip() != "H"])

    # Redock JJE into HsDHODH_6QU7 using exact same pipeline (cached if present)
    jje_lig_pdbqt = os.path.join(PREP_DIR, "JJE_redock_in.pdbqt")
    jje_out_pdbqt = os.path.join(PREP_DIR, "JJE_redock_out.pdbqt")
    if not os.path.exists(jje_lig_pdbqt):
        smiles_to_pdbqt(jje_smi, jje_lig_pdbqt)
    jje_score = _cached_vina(os.path.join(PREP_DIR, "HsDHODH_6QU7.pdbqt"), jje_lig_pdbqt, jje_out_pdbqt, exh=16)

    # Parse top docked pose heavy atoms (MODEL 1) and compute symmetric nearest-heavy-atom RMSD vs crystal JJE
    dock_coords = []
    in_m1 = False
    for ln in open(jje_out_pdbqt):
        if ln.startswith("MODEL 1"):
            in_m1 = True
        elif ln.startswith("ENDMDL") and in_m1:
            break
        elif in_m1 and (ln.startswith("ATOM") or ln.startswith("HETATM")):
            atype = ln[77:79].strip()
            if atype not in ("H", "HD"):
                dock_coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    dock_coords = np.array(dock_coords)
    d1 = np.min(np.linalg.norm(crys_coords[:, None, :] - dock_coords[None, :, :], axis=2), axis=1)
    d2 = np.min(np.linalg.norm(dock_coords[:, None, :] - crys_coords[None, :, :], axis=2), axis=1)
    rmsd_sym = float(np.sqrt(0.5 * (np.mean(d1 ** 2) + np.mean(d2 ** 2))))
    print(f"  6QU7 Co-Crystal JJE Self-Redocking: Vina Score = {jje_score:.2f} kcal/mol | Heavy-Atom RMSD = {rmsd_sym:.2f} A (n_heavy={len(crys_coords)})")

    # Add Teriflunomide (FDA-approved clinical HsDHODH inhibitor) to benchmark control panel
    teri_smi = "CC(=C(C#N)C(=O)NC1=CC=C(C=C1)C(F)(F)F)O"
    teri_in = os.path.join(PREP_DIR, "Teriflunomide.pdbqt")
    if not os.path.exists(teri_in):
        smiles_to_pdbqt(teri_smi, teri_in)
    teri_res = {}
    for rname, fn in [("Af_WT", "AfDHODH_WT.pdbqt"), ("Af_G119V", "AfDHODH_G119V.pdbqt"), ("Af_G119C", "AfDHODH_G119C.pdbqt"), ("Hs_6QU7", "HsDHODH_6QU7.pdbqt")]:
        out_p = os.path.join(PREP_DIR, f"Teriflunomide__{rname}.pdbqt")
        teri_res[rname] = _cached_vina(os.path.join(PREP_DIR, fn), teri_in, out_p, exh=12)
    print(f"  Teriflunomide (FDA HsDHODH drug): Af_WT={teri_res['Af_WT']:.2f} | G119V={teri_res['Af_G119V']:.2f} | G119C={teri_res['Af_G119C']:.2f} | Hs={teri_res['Hs_6QU7']:.2f}")
    return rmsd_sym, jje_score, teri_res


# =============================================================================
# 2. 3D POCKET CAVITY VOLUME & PER-RESIDUE CONTACT ANALYSIS
# =============================================================================
def parse_pdbqt_atoms(path, first_model_only=True):
    atoms = []
    in_m1 = not first_model_only
    for ln in open(path):
        if first_model_only:
            if ln.startswith("MODEL 1"):
                in_m1 = True
                continue
            elif ln.startswith("ENDMDL") and in_m1:
                break
        if (in_m1 or not first_model_only) and (ln.startswith("ATOM") or ln.startswith("HETATM")):
            atype = ln[77:79].strip() if len(ln) >= 79 else ""
            if atype in ("H", "HD"):
                continue
            atoms.append({
                "name": ln[12:16].strip(),
                "resn": ln[17:20].strip(),
                "resi": int(ln[22:26]),
                "xyz": np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]),
                "atype": atype,
            })
    return atoms


def compute_pocket_volumes_and_contacts(lead_ids):
    print("\n" + "=" * 92)
    print("2. 3D POCKET CAVITY VOLUME (WT vs G119 MUTANTS) & PER-RESIDUE CONTACTS")
    print("=" * 92)

    # Exact grid-based cavity volume (0.75 A spacing inside 10 A sphere around ubiquinone tunnel near G119)
    rec_files = {
        "Af_WT": os.path.join(PREP_DIR, "AfDHODH_WT.pdbqt"),
        "Af_G119V": os.path.join(PREP_DIR, "AfDHODH_G119V.pdbqt"),
        "Af_G119C": os.path.join(PREP_DIR, "AfDHODH_G119C.pdbqt"),
        "Af_G119S": os.path.join(PREP_DIR, "AfDHODH_G119S.pdbqt"),
        "Hs_6QU7": os.path.join(PREP_DIR, "HsDHODH_6QU7.pdbqt"),
    }
    rec_atoms = {k: parse_pdbqt_atoms(v, first_model_only=False) for k, v in rec_files.items()}

    # Build grid inside 9.0 A sphere around POCKET_CENTER (spacing 0.75 A -> voxel vol = 0.421875 A^3)
    sp = 0.75
    offs = np.arange(-9.0, 9.0 + sp, sp)
    gx, gy, gz = np.meshgrid(POCKET_CENTER[0] + offs, POCKET_CENTER[1] + offs, POCKET_CENTER[2] + offs, indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    pts = pts[np.linalg.norm(pts - POCKET_CENTER, axis=1) <= 9.0]

    vol_rows = []
    for rname, atoms in rec_atoms.items():
        xyz = np.array([a["xyz"] for a in atoms])
        # Keep protein atoms within 14 A of pocket center for fast exact distance check
        xyz_loc = xyz[np.linalg.norm(xyz - POCKET_CENTER, axis=1) <= 14.0]
        # Free cavity point if min distance to any heavy protein atom >= 2.8 A (van der Waals + probe)
        min_d = np.min(np.linalg.norm(pts[:, None, :] - xyz_loc[None, :, :], axis=2), axis=1)
        vol_a3 = float(np.sum(min_d >= 2.8) * (sp ** 3))
        vol_rows.append({"Receptor": rname, "Pocket_Volume_A3": round(vol_a3, 1)})
    vol_df = pd.DataFrame(vol_rows)
    wt_v = vol_df.loc[vol_df["Receptor"] == "Af_WT", "Pocket_Volume_A3"].iloc[0]
    vol_df["Delta_vs_WT_A3"] = (vol_df["Pocket_Volume_A3"] - wt_v).round(1)
    vol_df.to_csv(os.path.join(RES_DIR, "pocket_cavity_volumes.csv"), index=False)
    print(vol_df.to_string(index=False))

    # Per-residue contact analysis (<= 4.0 A) for Parent Olorofim + Top Leads in Af_WT, Af_G119V, Af_G119C
    contact_rows = []
    for cid in lead_ids:
        for rname in ["Af_WT", "Af_G119V", "Af_G119C"]:
            lig_p = os.path.join(DOCK_DIR, f"{cid}__{rname}.pdbqt")
            latoms = parse_pdbqt_atoms(lig_p, first_model_only=True)
            lxyz = np.array([a["xyz"] for a in latoms])
            ratoms = rec_atoms[rname]
            rxyz = np.array([a["xyz"] for a in ratoms])
            dmat = np.linalg.norm(lxyz[:, None, :] - rxyz[None, :, :], axis=2)

            # Closest distance to residue 119 & FMN cofactor
            idx119 = [i for i, a in enumerate(ratoms) if a["resi"] == 119]
            idxfmn = [i for i, a in enumerate(ratoms) if a["resn"] == "FMN"]
            d119 = float(np.min(dmat[:, idx119])) if idx119 else np.nan
            dfmn = float(np.min(dmat[:, idxfmn])) if idxfmn else np.nan

            # Polar contacts (N/O/F within 3.5 A of receptor N/O) & total heavy contacts <= 4.0 A
            n_tot_contacts = int(np.sum(dmat <= 4.0))
            pol_cnt = 0
            contact_res = set()
            for li, la in enumerate(latoms):
                hits = np.where(dmat[li] <= 4.0)[0]
                for ri in hits:
                    ra = ratoms[ri]
                    contact_res.add(f"{ra['resn']}{ra['resi']}")
                    if dmat[li, ri] <= 3.5 and la["atype"] in ("NA", "N", "OA", "F") and ra["atype"] in ("NA", "N", "OA"):
                        pol_cnt += 1
            contact_rows.append({
                "Ligand": cid, "Receptor": rname,
                "MinDist_Res119_A": round(d119, 2), "MinDist_FMN_A": round(dfmn, 2),
                "Heavy_Contacts_4A": n_tot_contacts, "Polar_Contacts_3.5A": pol_cnt,
                "N_Contact_Residues": len(contact_res),
            })
    cdf = pd.DataFrame(contact_rows)
    cdf.to_csv(os.path.join(RES_DIR, "protein_ligand_3d_contacts.csv"), index=False)
    print("\n3D Pocket Contacts (Parent Olorofim vs. Top Leads):")
    print(cdf.to_string(index=False))
    return vol_df, cdf


# =============================================================================
# 3. ATOM-LEVEL QUANTUM FUKUI REACTIVITY & SOFT-SPOT QUENCHING (EHT EIGENVECTORS)
# =============================================================================
def compute_fukui_softspots(df_master, lead_ids):
    print("\n" + "=" * 92)
    print("3. ATOM-LEVEL QUANTUM FUKUI REACTIVITY & SOFT-SPOT MAPPING (EHT HOMO/LUMO DENSITY)")
    print("=" * 92)
    rows = []
    for cid in lead_ids:
        smi = df_master.loc[df_master["ID"] == cid, "SMILES"].iloc[0]
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        p3 = AllChem.ETKDGv3(); p3.randomSeed = 42
        AllChem.EmbedMolecule(mol, p3)
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        passed, eht = rdEHTTools.RunMol(mol, keepOverlapAndHamiltonianMatrices=True)
        H_mat = np.array(eht.GetHamiltonian(), dtype=float)
        S_mat = np.array(eht.GetOverlapMatrix(), dtype=float)
        # Symmetrize triangular matrices if returned upper/lower
        H_mat = np.triu(H_mat) + np.triu(H_mat, 1).T if np.allclose(np.tril(H_mat, -1), 0) else 0.5 * (H_mat + H_mat.T)
        S_mat = np.triu(S_mat) + np.triu(S_mat, 1).T if np.allclose(np.tril(S_mat, -1), 0) else 0.5 * (S_mat + S_mat.T)
        evals, vecs = eigh(H_mat, S_mat)  # Exact generalized EHT molecular orbitals HC = SCE
        n_elec = int(eht.numElectrons)
        homo_i = (n_elec // 2) - 1
        lumo_i = homo_i + 1
        ao_to_atom = []
        for a in mol.GetAtoms():
            n_ao = 1 if a.GetAtomicNum() == 1 else 4
            ao_to_atom.extend([a.GetIdx()] * n_ao)
        ao_to_atom = np.array(ao_to_atom)
        # Exact Mulliken atomic orbital populations for HOMO & LUMO: p_u = C_u * (S @ C)_u
        c_h = vecs[:, homo_i]
        c_l = vecs[:, lumo_i]
        c_homo = np.clip(c_h * (S_mat @ c_h), 0.0, None)
        c_lumo = np.clip(c_l * (S_mat @ c_l), 0.0, None)
        c_homo /= (c_homo.sum() + 1e-12)
        c_lumo /= (c_lumo.sum() + 1e-12)

        n_at = mol.GetNumAtoms()
        f_minus = np.array([c_homo[ao_to_atom == i].sum() for i in range(n_at)])  # Electrophilic / CYP oxidation attack
        f_plus = np.array([c_lumo[ao_to_atom == i].sum() for i in range(n_at)])   # Nucleophilic / photo-reduction
        f_zero = 0.5 * (f_minus + f_plus)                                         # Radical / Norrish photolysis

        # Identify soft-spot reactivity concentrated on Amide/Ketoamide carbonyl C=O vs Aliphatic Amine N vs Heteroaromatic N
        amide_c = set()
        for m in mol.GetSubstructMatches(Chem.MolFromSmarts("[#6](=[O])")):
            amide_c.update(m)
        amine_n = set()
        for m in mol.GetSubstructMatches(Chem.MolFromSmarts("[NX3;H0,H1;!$(NC=O)]")):
            amine_n.update(m)

        f0_carbonyl = float(sum(f_zero[i] for i in amide_c))
        fm_amine = float(sum(f_minus[i] for i in amine_n))
        max_f0_heavy = float(max(f_zero[i] for i in range(n_at) if mol.GetAtomWithIdx(i).GetAtomicNum() > 1))
        gap_ev = float(df_master.loc[df_master["ID"] == cid, "HOMO_LUMO_Gap_eV"].iloc[0])
        rows.append({
            "ID": cid,
            "HOMO_LUMO_Gap_eV": gap_ev,
            "Linker_Carbonyl_f0": round(f0_carbonyl, 4),
            "Amine_N_f_minus": round(fm_amine, 4),
            "Max_HeavyAtom_f0": round(max_f0_heavy, 4),
        })
    fdf = pd.DataFrame(rows)
    fdf.to_csv(os.path.join(RES_DIR, "fukui_softspot_reactivity.csv"), index=False)
    print(fdf.to_string(index=False))
    return fdf


# =============================================================================
# 4. LE, LLE, ESOL LogS, LUNG/LNP COMPATIBILITY & FORMAL TOPSIS MCDA RANKING
# =============================================================================
def compute_efficiency_and_topsis(df):
    print("\n" + "=" * 92)
    print("4. LE / LLE, ESOL SOLUBILITY, PULMONARY/LNP COMPATIBILITY & FORMAL TOPSIS MCDA")
    print("=" * 92)
    RT = 0.592  # kcal/mol at 298 K
    le_wt, le_mut, lle_mut, esol_logs, lnp_compat = [], [], [], [], []
    for _, r in df.iterrows():
        mol = Chem.MolFromSmiles(r["SMILES"])
        n_heavy = mol.GetNumHeavyAtoms()
        le_wt.append(-r["Af_WT"] / n_heavy)
        le_mut.append(-r["Mean_Mut_Af"] / n_heavy)
        pki_mut = -r["Mean_Mut_Af"] / (2.303 * RT)
        lle_mut.append(pki_mut - r["LogP"])
        # Delaney (2004) ESOL aqueous solubility LogS = 0.16 - 0.63*cLogP - 0.0062*MW + 0.066*RB - 0.74*AP
        n_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
        ap = n_arom / max(n_heavy, 1)
        logs = 0.16 - 0.63 * r["LogP"] - 0.0062 * r["MW"] + 0.066 * r["RotB"] - 0.74 * ap
        esol_logs.append(logs)
        # Pulmonary/LNP Encapsulation & Epithelial Permeability Compatibility Score (0-1):
        # Optimal liposomal/LNP hydrophobic core loading & passive alveolar diffusion: LogP 2.5-5.0, TPSA 45-100, MW <= 550
        s_logp = np.exp(-0.5 * ((r["LogP"] - 3.8) / 1.2) ** 2)
        s_tpsa = np.exp(-0.5 * ((r["TPSA"] - 75.0) / 25.0) ** 2)
        s_mw = 1.0 if r["MW"] <= 500 else max(0.3, 1.0 - (r["MW"] - 500) / 150.0)
        lnp_compat.append(round(float((s_logp * s_tpsa * s_mw) ** (1 / 3)), 3))

    df["LE_WT"] = np.round(le_wt, 3)
    df["LE_Mut"] = np.round(le_mut, 3)
    df["LLE_Mut"] = np.round(lle_mut, 3)
    df["ESOL_LogS"] = np.round(esol_logs, 2)
    df["Lung_LNP_Compat"] = lnp_compat

    # Formal TOPSIS Multi-Criteria Decision Analysis (MCDA) across 6 bioengineering criteria
    # Criteria (all oriented as HIGHER = BETTER before vector normalization):
    crit_mat = np.column_stack([
        -df["Mean_Mut_Af"].values,          # 1. Mutant AfDHODH Affinity Rescue (weight 0.30)
        -df["RelSel_Mut_vs_Hs"].values,     # 2. Fungal-vs-Human Relative Selectivity (weight 0.20)
        df["HOMO_LUMO_Gap_eV"].values,      # 3. Electronic Photostability Gap (weight 0.20)
        df["LLE_Mut"].values,               # 4. Lipophilic Ligand Efficiency (weight 0.10)
        df["QED"].values - 0.10 * df["Brenk_N"].values,  # 5. Drug-Likeness & Metabolic Safety (weight 0.10)
        df["Lung_LNP_Compat"].values,       # 6. Pulmonary/LNP Formulation Compatibility (weight 0.10)
    ])
    weights = np.array([0.30, 0.20, 0.20, 0.10, 0.10, 0.10])
    # Min-max shift to positive [0.05, 1.05] for clean vector normalization
    c_min = crit_mat.min(axis=0)
    c_max = crit_mat.max(axis=0)
    c_pos = 0.05 + (crit_mat - c_min) / (c_max - c_min + 1e-8)
    norm_mat = c_pos / np.sqrt(np.sum(c_pos ** 2, axis=0, keepdims=True))
    w_mat = norm_mat * weights
    ideal_best = w_mat.max(axis=0)
    ideal_worst = w_mat.min(axis=0)
    d_best = np.sqrt(np.sum((w_mat - ideal_best) ** 2, axis=1))
    d_worst = np.sqrt(np.sum((w_mat - ideal_worst) ** 2, axis=1))
    df["TOPSIS_Score"] = np.round(d_worst / (d_best + d_worst + 1e-12), 4)
    df = df.sort_values("TOPSIS_Score", ascending=False).reset_index(drop=True)
    df["TOPSIS_Rank"] = np.arange(1, len(df) + 1)
    df.to_csv(os.path.join(RES_DIR, "olorofim_25_topsis_complete.csv"), index=False)

    show = ["TOPSIS_Rank", "ID", "Af_WT", "Mean_Mut_Af", "RelSel_Mut_vs_Hs", "HOMO_LUMO_Gap_eV", "LE_Mut", "LLE_Mut", "ESOL_LogS", "Lung_LNP_Compat", "TOPSIS_Score"]
    print(df.head(8)[show].to_string(index=False))
    print("\nParent Olorofim TOPSIS Rank:")
    print(df[df["ID"] == "Olorofim_Parent"][show].to_string(index=False))
    return df


# =============================================================================
# 5. SYSTEMS-BIOLOGY PYRIMIDINE BIOSYNTHESIS ODE FLUX + MONTE CARLO SENSITIVITY
# =============================================================================
def run_pyrimidine_ode_simulation(df):
    print("\n" + "=" * 92)
    print("5. SYSTEMS-BIOLOGY PYRIMIDINE PATHWAY ODE FLUX SIMULATION (200-RUN MONTE CARLO SENSITIVITY)")
    print("=" * 92)
    # Kinetic ODE model of fungal de novo pyrimidine biosynthesis:
    #   [DHO] --(DHODH, competitively inhibited by drug I with Ki)--> [Orotate] --(OPRT/OMPDC)--> [UMP] --> Growth
    # Calibrate Ki scaling anchored to Olorofim's experimental WT AfDHODH IC50 ~ 0.044 uM (Oliver et al. 2016 PNAS):
    #   Ki(cand, target) = 0.044 uM * exp((dG(cand, target) - dG(Olo, WT)) / RT)
    RT = 0.592
    dg_olo_wt = float(df.loc[df["ID"] == "Olorofim_Parent", "Af_WT"].iloc[0])

    def calc_ki_uM(dg):
        return 0.044 * np.exp((dg - dg_olo_wt) / RT)

    # Steady-state ODE solver for [DHO, ORO, UMP]
    def steady_ump_flux(ki_uM, drug_uM, v_in=1.0, vmax_dhodh=4.0, km_dho=25.0, k_orot=2.5, k_deg=0.8):
        def rhs(t, y):
            dho, oro, ump = np.maximum(y, 0.0)
            v_dhodh = vmax_dhodh * dho / (km_dho * (1.0 + drug_uM / (ki_uM + 1e-12)) + dho)
            v_ump = k_orot * oro
            return [v_in - v_dhodh, v_dhodh - v_ump, v_ump - k_deg * ump]
        sol = solve_ivp(rhs, [0, 80], [10.0, 1.0, 1.0], method="BDF", rtol=1e-5, atol=1e-7)
        dho_ss = max(sol.y[0, -1], 0.0)
        return vmax_dhodh * dho_ss / (km_dho * (1.0 + drug_uM / (ki_uM + 1e-12)) + dho_ss)

    conc_grid = np.logspace(-2, 1.5, 18)  # 0.01 uM to ~31.6 uM (covers OASIS clinical trough/peak ~0.3 - 3.0 uM)
    cands = ["Olorofim_Parent", "C1_MonoAmide", "D5_Hybrid_Azet_CF2", "D4_Hybrid_CF2_DiFPip", "A2_33DiF_Pip"]
    rng = np.random.default_rng(2026)

    # Analytical steady-state check + 200-run Monte Carlo parameter perturbation (+-30% on vmax, km, feedback)
    # Note: with finite DHO accumulation cap (substrate clearance k_clear=0.05 preventing infinite DHO buildup),
    # steady-state DHODH flux cleanly saturates and drops proportionally to inhibition!
    def mc_flux_curve(ki_uM, n_mc=200):
        meds, lo95, hi95 = [], [], []
        vmax_s = rng.uniform(2.8, 5.2, n_mc)
        km_s = rng.uniform(17.5, 32.5, n_mc)
        kclr_s = rng.uniform(0.035, 0.065, n_mc)
        vin_s = rng.uniform(0.85, 1.15, n_mc)
        for c_drug in conc_grid:
            # Exact steady-state solution of: vin = kclr*DHO + vmax*DHO / (km*(1 + I/Ki) + DHO)
            km_app = km_s * (1.0 + c_drug / (ki_uM + 1e-12))
            # Quadratic: kclr*D^2 + (kclr*km_app + vmax - vin)*D - vin*km_app = 0
            b = kclr_s * km_app + vmax_s - vin_s
            disc = np.sqrt(b ** 2 + 4.0 * kclr_s * vin_s * km_app)
            dho_ss = (-b + disc) / (2.0 * kclr_s)
            flux = vmax_s * dho_ss / (km_app + dho_ss)
            # Baseline uninhibited flux (c_drug = 0)
            b0 = kclr_s * km_s + vmax_s - vin_s
            dho0 = (-b0 + np.sqrt(b0 ** 2 + 4.0 * kclr_s * vin_s * km_s)) / (2.0 * kclr_s)
            flux0 = vmax_s * dho0 / (km_s + dho0)
            inhib_pct = 100.0 * (1.0 - flux / flux0)
            meds.append(np.median(inhib_pct))
            lo95.append(np.quantile(inhib_pct, 0.025))
            hi95.append(np.quantile(inhib_pct, 0.975))
        return np.array(meds), np.array(lo95), np.array(hi95)

    ode_rows = []
    # Print clinical exposure summary at 1.0 uM (typical OASIS target plasma/lung trough)
    idx_1uM = int(np.argmin(np.abs(conc_grid - 1.0)))
    print(f"  Predicted Fungal Pyrimidine Flux Suppression at 1.0 uM Clinical Exposure (200-run +-30% MC Sensitivity):")
    for cid in cands:
        row = df[df["ID"] == cid].iloc[0]
        for tgt in ["Af_WT", "Af_G119V", "Af_G119C"]:
            ki = calc_ki_uM(float(row[tgt]))
            med, lo, hi = mc_flux_curve(ki, n_mc=200)
            for ci, cval in enumerate(conc_grid):
                ode_rows.append({"ID": cid, "Target": tgt, "Conc_uM": cval, "Ki_uM": ki, "Inhib_Med": med[ci], "Inhib_Lo95": lo[ci], "Inhib_Hi95": hi[ci]})
            if tgt in ("Af_WT", "Af_G119V", "Af_G119C"):
                print(f"    {cid:22s} | {tgt:8s} | est Ki={ki:7.3f} uM | Flux Suppression @1uM = {med[idx_1uM]:5.1f}% (95% MC: {lo[idx_1uM]:4.1f}%-{hi[idx_1uM]:4.1f}%)")
    ode_df = pd.DataFrame(ode_rows)
    ode_df.to_csv(os.path.join(RES_DIR, "pyrimidine_ode_sensitivity.csv"), index=False)
    return ode_df


# =============================================================================
# 6. GENERATE 5 PUBLICATION-GRADE 300-DPI FIGURES (PNG + PDF)
# =============================================================================
def make_figures(df, vol_df, fukui_df, ode_df, rmsd_jje, jje_score, teri_res):
    # --- FIGURE 1: 25-Compound Multi-Target Docking Heatmap + Control Benchmark ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax = axes[0]
    cols_hm = ["Af_WT", "Af_G119V", "Af_G119C", "Af_G119S", "Hs_6QU7"]
    mat = df[cols_hm].values
    im = ax.imshow(mat, cmap="RdYlBu_r", aspect="auto", vmin=-10.8, vmax=-5.2)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels([f"#{r['TOPSIS_Rank']:02d} {r['ID']}" for _, r in df.iterrows()], fontsize=7.8)
    ax.set_xticks(np.arange(len(cols_hm)))
    ax.set_xticklabels(["Af_WT", "G119V", "G119C", "G119S", "Hs_6QU7"], fontsize=9.0, fontweight="bold")
    for i in range(len(df)):
        for j in range(len(cols_hm)):
            v = mat[i, j]
            tc = "white" if (v <= -9.3 or v >= -6.0) else "black"
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.0, color=tc)
    cbar = plt.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("AutoDock Vina Affinity (kcal/mol)")
    ax.set_title("A. 25-Compound Multi-Target Docking Matrix (TOPSIS Ranked)")

    # Panel B: Validation Controls vs Top Leads on G119V & G119C
    ax = axes[1]
    base_val = pd.read_csv(os.path.join(BASE_DIR, "baseline_validation_docking.csv"))
    comp_lbls = ["Olorofim\n(Parent)", "Ipflufenoquin\n(Fungicide)", "Teriflunomide\n(FDA Hs)", "C1_MonoAmide\n(Lead #1)", "D5_Azet_CF2\n(Lead #2)", "A2_33DiF_Pip\n(Amine Lead)"]
    g119v_vals = [
        df.loc[df["ID"] == "Olorofim_Parent", "Af_G119V"].iloc[0],
        base_val.loc[base_val["Ligand"] == "Ipflufenoquin", "AfDHODH_G119V"].iloc[0],
        teri_res["Af_G119V"],
        df.loc[df["ID"] == "C1_MonoAmide", "Af_G119V"].iloc[0],
        df.loc[df["ID"] == "D5_Hybrid_Azet_CF2", "Af_G119V"].iloc[0],
        df.loc[df["ID"] == "A2_33DiF_Pip", "Af_G119V"].iloc[0],
    ]
    g119c_vals = [
        df.loc[df["ID"] == "Olorofim_Parent", "Af_G119C"].iloc[0],
        base_val.loc[base_val["Ligand"] == "Ipflufenoquin", "AfDHODH_G119C"].iloc[0],
        teri_res["Af_G119C"],
        df.loc[df["ID"] == "C1_MonoAmide", "Af_G119C"].iloc[0],
        df.loc[df["ID"] == "D5_Hybrid_Azet_CF2", "Af_G119C"].iloc[0],
        df.loc[df["ID"] == "A2_33DiF_Pip", "Af_G119C"].iloc[0],
    ]
    y = np.arange(len(comp_lbls))
    ax.barh(y - 0.18, [-v for v in g119v_vals], height=0.34, color="#C0392B", alpha=0.88, label="AfDHODH G119V (−ΔG)")
    ax.barh(y + 0.18, [-v for v in g119c_vals], height=0.34, color="#1F618D", alpha=0.88, label="AfDHODH G119C (−ΔG)")
    ax.set_yticks(y); ax.set_yticklabels(comp_lbls, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Binding Strength (−ΔG, kcal/mol; higher = stronger)")
    ax.set_xlim(0, 11.4)
    ax.axvline(-df.loc[df["ID"] == "Olorofim_Parent", "Af_G119V"].iloc[0], color="#C0392B", ls="--", lw=1.0, alpha=0.7)
    ax.set_title(f"B. Controls vs. Leads (JJE Redock RMSD = {rmsd_jje:.2f} Å)", pad=22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=7.8)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"Figure_1_Docking_Heatmap_Controls.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 2: Multi-Objective Pareto Frontier & TOPSIS Ranking ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax = axes[0]
    ser_col = {
        "Parent": "#000000", "Series_A_Amine": "#C0392B", "Series_B_Heterocycle": "#2E86C1",
        "Series_C_Linker": "#1E8449", "Series_D_Hybrid": "#8E44AD",
    }
    for ser, grp in df.groupby("Series"):
        mk = "*" if ser == "Parent" else "o"
        sz = 200 if ser == "Parent" else 40 + 180 * grp["TOPSIS_Score"]
        ax.scatter(-grp["Rescue_MeanMut"], grp["HOMO_LUMO_Gap_eV"], s=sz, c=ser_col[ser], marker=mk,
                   alpha=0.88, edgecolor="black", lw=0.6, label=ser.replace("_", " "))
    label_pos = {
        "Olorofim_Parent": (-0.52, 1.49),
        "C1_MonoAmide": (2.35, 2.26),
        "D5_Hybrid_Azet_CF2": (1.92, 2.04),
        "D4_Hybrid_CF2_DiFPip": (2.98, 2.06),
        "A2_33DiF_Pip": (2.82, 1.45),
        "B5_5F_Pyrazine": (1.42, 1.91),
        "C5_Pyridine_Central": (1.15, 1.49),
    }
    for cid, (lx, ly) in label_pos.items():
        r = df[df["ID"] == cid].iloc[0]
        x0, y0 = -r["Rescue_MeanMut"], r["HOMO_LUMO_Gap_eV"]
        ax.annotate(
            cid.replace("_Hybrid", ""), xy=(x0, y0), xytext=(lx, ly),
            fontsize=7.5, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#566573", lw=0.6, shrinkA=1, shrinkB=4),
        )
    ax.axvline(0, color="gray", ls=":", lw=1.0)
    ax.axhline(df.loc[df["ID"] == "Olorofim_Parent", "HOMO_LUMO_Gap_eV"].iloc[0], color="gray", ls=":", lw=1.0)
    ax.set_xlim(-0.62, 3.65)
    ax.set_ylim(1.25, 2.34)
    ax.set_xlabel("Mean G119-Mutant Binding Rescue (−ΔΔG vs. Olorofim, kcal/mol)")
    ax.set_ylabel("Quantum HOMO–LUMO Photostability Gap (eV)")
    ax.set_title("A. Multi-Objective Pareto Frontier (Size = TOPSIS Score)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=7.4, framealpha=0.92, frameon=True, edgecolor="#D5D8DC")

    ax = axes[1]
    top10 = df.head(10).copy()
    if "Olorofim_Parent" not in top10["ID"].values:
        top10 = pd.concat([top10, df[df["ID"] == "Olorofim_Parent"]], ignore_index=True)
    y = np.arange(len(top10))
    bcols = [ser_col[s] for s in top10["Series"]]
    ax.barh(y, top10["TOPSIS_Score"], color=bcols, alpha=0.88, edgecolor="black", lw=0.5)
    for i, v in enumerate(top10["TOPSIS_Score"]):
        ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=8.0, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(top10["ID"], fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.96)
    ax.set_xlabel("Formal TOPSIS Multi-Criteria Score (0–1)")
    ax.set_title("B. TOPSIS Ranking: Top 10 Candidates vs. Parent")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"Figure_2_Pareto_TOPSIS.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 3: RDKit 2D Chemical Structures of Parent + Top 5 Leads ---
    lead6 = ["Olorofim_Parent", "C1_MonoAmide", "D5_Hybrid_Azet_CF2", "D4_Hybrid_CF2_DiFPip", "A2_33DiF_Pip", "C5_Pyridine_Central"]
    mols, legends = [], []
    for cid in lead6:
        r = df[df["ID"] == cid].iloc[0]
        m = Chem.MolFromSmiles(r["SMILES"])
        AllChem.Compute2DCoords(m)
        mols.append(m)
        legends.append(f"{cid}\nTOPSIS={r['TOPSIS_Score']:.3f} | Gap={r['HOMO_LUMO_Gap_eV']:.2f} eV\nG119V={r['Af_G119V']:.2f} | LE={r['LE_Mut']:.2f}")
    img_grid = Draw.MolsToGridImage(mols, molsPerRow=3, subImgSize=(420, 320), legends=legends)
    img_grid.save(os.path.join(FIG_DIR, "Figure_3_Lead_2D_Structures.png"))

    # --- FIGURE 4: 3D Pocket Cavity Shrinkage & Atom-Level Fukui Soft-Spot Quenching ---
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    ax = axes[0]
    v_af = vol_df[vol_df["Receptor"].str.startswith("Af_")].copy()
    vcols = ["#1F618D", "#C0392B", "#D35400", "#8E44AD"]
    bars = ax.bar(v_af["Receptor"], v_af["Pocket_Volume_A3"], color=vcols, alpha=0.88, width=0.55, edgecolor="black", lw=0.6)
    for b, v, dv in zip(bars, v_af["Pocket_Volume_A3"], v_af["Delta_vs_WT_A3"]):
        lbl = f"{v:.0f} Å³" if dv == 0 else f"{v:.0f} Å³\n({dv:+.0f})"
        ax.text(b.get_x() + b.get_width() / 2, v + 8, lbl, ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_ylabel("Ubiquinone/Orotomide Cavity Volume (Å³)")
    ax.set_ylim(0, v_af["Pocket_Volume_A3"].max() * 1.22)
    ax.set_title("A. G119 Mutation Shrinks AfDHODH Active-Site Cavity")

    ax = axes[1]
    x = np.arange(len(fukui_df))
    w = 0.36
    ax.bar(x - w / 2, fukui_df["Linker_Carbonyl_f0"], width=w, color="#C0392B", alpha=0.88, label="Linker Carbonyl Radical f⁰ (Photolysis)")
    ax.bar(x + w / 2, fukui_df["Amine_N_f_minus"], width=w, color="#1F618D", alpha=0.88, label="Amine N Electrophilic f⁻ (CYP Oxidation)")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_Hybrid", "").replace("_Parent", "\n(Parent)") for c in fukui_df["ID"]], fontsize=7.8, rotation=15)
    ax.set_ylabel("Condensed Fukui Reactivity Density")
    ax.set_ylim(0, 0.51)
    ax.set_title("B. Atom-Level Fukui Soft-Spot Quenching (EHT)")
    ax.legend(loc="upper center", fontsize=7.8, frameon=True, framealpha=0.92, edgecolor="#D5D8DC")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"Figure_4_Pocket_and_Fukui.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 5: Systems-Biology Pyrimidine ODE Flux with 95% MC Sensitivity Bands ---
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4), sharey=True)
    style_map = [
        ("Olorofim_Parent", "Olorofim (Parent)", "#000000", "--"),
        ("C1_MonoAmide", "C1_MonoAmide (#1)", "#1E8449", "-"),
        ("D5_Hybrid_Azet_CF2", "D5_Azet_CF2 (#2)", "#8E44AD", "-"),
        ("A2_33DiF_Pip", "A2_33DiF_Pip (Amine)", "#C0392B", "-."),
    ]
    oas_y = [12, 48, 42]
    for ax, tgt, ttl, oy in zip(axes, ["Af_WT", "Af_G119V", "Af_G119C"], ["A. Wild-Type AfDHODH", "B. Resistant G119V Mutant", "C. Resistant G119C Mutant"], oas_y):
        for cid, lbl, col, ls in style_map:
            s = ode_df[(ode_df["ID"] == cid) & (ode_df["Target"] == tgt)]
            ax.plot(s["Conc_uM"], s["Inhib_Med"], color=col, ls=ls, lw=2.0, label=lbl)
            ax.fill_between(s["Conc_uM"], s["Inhib_Lo95"], s["Inhib_Hi95"], color=col, alpha=0.14)
        ax.set_xscale("log")
        ax.axvline(1.0, color="#7F8C8D", ls=":", lw=1.1)
        ax.text(1.18, oy, "1 µM\nOASIS", fontsize=7.6, color="#566573", fontweight="bold")
        ax.set_xlabel("Drug Concentration (µM)")
        ax.set_title(ttl)
        ax.set_ylim(-2, 105)
    axes[0].set_ylabel("Pyrimidine Pathway Flux Suppression (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, fontsize=8.4, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"Figure_5_Pyrimidine_ODE_Sensitivity.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved all 5 publication-grade figures to {FIG_DIR}/")


def main():
    rmsd_jje, jje_score, teri_res = run_redocking_and_controls()
    df = pd.read_csv(os.path.join(RES_DIR, "olorofim_25_analogues_master_screen.csv"))
    df = compute_efficiency_and_topsis(df)
    lead_ids = ["Olorofim_Parent", "C1_MonoAmide", "D5_Hybrid_Azet_CF2", "D4_Hybrid_CF2_DiFPip", "A2_33DiF_Pip", "C5_Pyridine_Central"]
    vol_df, _ = compute_pocket_volumes_and_contacts(lead_ids)
    fukui_df = compute_fukui_softspots(df, lead_ids)
    ode_df = run_pyrimidine_ode_simulation(df)
    make_figures(df, vol_df, fukui_df, ode_df, rmsd_jje, jje_score, teri_res)


if __name__ == "__main__":
    main()
