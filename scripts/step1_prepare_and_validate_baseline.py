"""
Paper 3 — Step 1: Structural Alignment, Mutant Construction (G119V, G119C, G119S),
and Baseline AutoDock Vina 1.2.7 Validation for Olorofim (F901318), Ipflufenoquin, and Brequinar
across AfDHODH (WT, G119V, G119C, G119S) and Human HsDHODH (PDB 6QU7).
"""
import os, subprocess, warnings
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, PDBIO, Superimposer
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1
from Bio.Align import PairwiseAligner
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

warnings.filterwarnings("ignore")

BASE_DIR = "Paper3_Olorofim_Design"
STR_DIR = os.path.join(BASE_DIR, "structures")
PREP_DIR = os.path.join(BASE_DIR, "prepared")
DOCK_DIR = os.path.join(BASE_DIR, "docking_baseline")
VINA_EXE = os.path.join(BASE_DIR, "vina_1.2.7_win.exe")
for d in [PREP_DIR, DOCK_DIR]:
    os.makedirs(d, exist_ok=True)


def get_chain_residues(chain):
    return [r for r in chain if r.id[0] == " " and is_aa(r, standard=True) and "CA" in r]


def align_af_to_hs():
    parser = PDBParser(QUIET=True)
    s_hs = parser.get_structure("hs", os.path.join(STR_DIR, "6QU7_HsDHODH.pdb"))
    s_af = parser.get_structure("af", os.path.join(STR_DIR, "AF_Q4X169_AfDHODH.pdb"))

    ch_hs = s_hs[0]["A"]
    ch_af = s_af[0]["A"]
    res_hs = get_chain_residues(ch_hs)
    res_af = get_chain_residues(ch_af)

    seq_hs = "".join(seq1(r.get_resname()) for r in res_hs)
    seq_af = "".join(seq1(r.get_resname()) for r in res_af)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    aln = aligner.align(seq_hs, seq_af)[0]

    # Collect aligned CA atoms (restricting to high-confidence AfDHODH core pLDDT >= 80)
    fixed_atoms, moving_atoms = [], []
    hs_idx = af_idx = 0
    for (hs_s, hs_e), (af_s, af_e) in zip(*aln.aligned):
        for k in range(hs_e - hs_s):
            rh = res_hs[hs_s + k]
            ra = res_af[af_s + k]
            if ra["CA"].get_bfactor() >= 80.0:
                fixed_atoms.append(rh["CA"])
                moving_atoms.append(ra["CA"])

    sup = Superimposer()
    sup.set_atoms(fixed_atoms, moving_atoms)
    sup.apply(s_af.get_atoms())
    print(f"Aligned AfDHODH (Q4X169) -> HsDHODH (6QU7) on {len(fixed_atoms)} conserved core CA atoms: RMSD = {sup.rms:.3f} A")

    # Pocket center from co-crystallized ubiquinone-site inhibitor JJE in 6QU7
    jje_coords = np.array([a.get_coord() for r in ch_hs if r.get_resname() == "JJE" for a in r.get_atoms()])
    pocket_center = jje_coords.mean(axis=0)
    pocket_span = jje_coords.max(axis=0) - jje_coords.min(axis=0)

    # Check exact distance from G119 CA in aligned AfDHODH to pocket center and nearest JJE atom
    r119 = [r for r in res_af if r.id[1] == 119][0]
    g119_ca = r119["CA"].get_coord()
    d_center = np.linalg.norm(g119_ca - pocket_center)
    d_min = np.min(np.linalg.norm(jje_coords - g119_ca, axis=1))
    print(f"Ubiquinone/Orotomide pocket center (from 6QU7 JJE): {pocket_center.round(2)} | JJE span: {pocket_span.round(1)} A")
    print(f"AfDHODH Gly119 CA distance -> pocket center = {d_center:.2f} A | nearest JJE atom = {d_min:.2f} A")

    # Save aligned AfDHODH WT PDB (trim N-terminal mitochondrial signal peptide res 1-75 which is disordered pLDDT<50)
    io = PDBIO()
    io.set_structure(s_af)
    wt_pdb = os.path.join(PREP_DIR, "AfDHODH_WT_aligned.pdb")
    io.save(wt_pdb)
    return s_hs, s_af, pocket_center


def ad4_atom_type(atom_name, elem, resname):
    e = elem.strip().upper()
    an = atom_name.strip().upper()
    if e == "H":
        return "HD"
    if e == "O":
        return "OA"
    if e == "S":
        return "SA" if resname == "CYS" else "S"
    if e == "P":
        return "P"
    if e == "F":
        return "F"
    if e == "N":
        return "N"
    if e == "C":
        if resname in ("PHE", "TYR", "TRP", "HIS") and an not in ("C", "CA", "CB"):
            return "A"
        return "C"
    return e if e else "C"


def build_g119_mutant_lines(pdb_lines, mut_code):
    """
    Replace GLY 119 with VAL, CYS, or SER using exact tetrahedral L-amino-acid geometry
    derived from backbone N, CA, C coordinates of residue 119.
    """
    if mut_code == "WT":
        return pdb_lines

    coords = {}
    for ln in pdb_lines:
        if ln.startswith("ATOM") and int(ln[22:26]) == 119:
            an = ln[12:16].strip()
            coords[an] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    N, CA, C = coords["N"], coords["CA"], coords["C"]
    # Unit vectors CA->N and CA->C
    u_n = (N - CA) / np.linalg.norm(N - CA)
    u_c = (C - CA) / np.linalg.norm(C - CA)
    bis = -(u_n + u_c)
    bis /= np.linalg.norm(bis)
    perp = np.cross(u_n, u_c)
    perp /= np.linalg.norm(perp)
    # Exact L-amino acid CA->CB direction (54.7 deg from bisector along +perp)
    u_cb = np.cos(np.radians(54.7)) * bis + np.sin(np.radians(54.7)) * perp
    u_cb /= np.linalg.norm(u_cb)
    CB = CA + 1.53 * u_cb

    # Build distal heavy atoms pointing cleanly along tetrahedral rotamer (trans to N)
    u_rot1 = -u_n * 0.85 + u_cb * 0.52
    u_rot1 /= np.linalg.norm(u_rot1)
    u_rot2 = -u_c * 0.85 + u_cb * 0.52
    u_rot2 /= np.linalg.norm(u_rot2)

    res3 = {"G119V": "VAL", "G119C": "CYS", "G119S": "SER"}[mut_code]
    extra = [(" CB ", "C", CB)]
    if mut_code == "G119V":
        extra.append((" CG1", "C", CB + 1.53 * u_rot1))
        extra.append((" CG2", "C", CB + 1.53 * u_rot2))
    elif mut_code == "G119C":
        extra.append((" SG ", "S", CB + 1.81 * u_rot1))
    elif mut_code == "G119S":
        extra.append((" OG ", "O", CB + 1.43 * u_rot1))

    out = []
    inserted = False
    for ln in pdb_lines:
        if ln.startswith("ATOM") and int(ln[22:26]) == 119:
            new_ln = ln[:17] + f"{res3:>3s}" + ln[20:]
            out.append(new_ln)
            if ln[12:16].strip() == "O" and not inserted:
                for an, el, pt in extra:
                    out.append(
                        f"ATOM  {9990:5d} {an:4s} {res3:>3s} A{119:4d}    "
                        f"{pt[0]:8.3f}{pt[1]:8.3f}{pt[2]:8.3f}  1.00 95.00          {el:>2s}\n"
                    )
                inserted = True
        else:
            out.append(ln)
    return out


def write_receptor_pdbqt(pdb_lines, fmn_oro_lines, out_pdbqt, min_res=1):
    """Write clean AutoDock Vina receptor PDBQT preserving protein + FMN/ORO catalytic cofactors."""
    lines_out = []
    serial = 1
    for ln in pdb_lines:
        if ln.startswith("ATOM"):
            resnum = int(ln[22:26])
            if resnum < min_res:
                continue
            an = ln[12:16]
            resn = ln[17:20].strip()
            el = ln[76:78].strip() if len(ln) >= 78 and ln[76:78].strip() else an.strip()[0]
            if el == "H":
                continue
            atype = ad4_atom_type(an, el, resn)
            lines_out.append(f"ATOM  {serial:5d} {an:4s} {resn:>3s} A{resnum:4d}    {ln[30:54]}  1.00  0.00     0.000 {atype:<2s}\n")
            serial += 1
    for ln in fmn_oro_lines:
        an = ln[12:16]
        resn = ln[17:20].strip()
        resnum = int(ln[22:26])
        el = ln[76:78].strip() if len(ln) >= 78 and ln[76:78].strip() else an.strip()[0]
        if el == "H":
            continue
        atype = ad4_atom_type(an, el, resn)
        lines_out.append(f"HETATM{serial:5d} {an:4s} {resn:>3s} A{resnum:4d}    {ln[30:54]}  1.00  0.00     0.000 {atype:<2s}\n")
        serial += 1
    with open(out_pdbqt, "w") as f:
        f.writelines(lines_out)


def _rdkit_ad4_type(atom):
    sym = atom.GetSymbol()
    if sym == "H":
        return "HD"
    if sym == "C":
        return "A" if atom.GetIsAromatic() else "C"
    if sym == "N":
        # Acceptor if sp2/aromatic non-quaternary or lone-pair available
        if atom.GetFormalCharge() <= 0 and atom.GetTotalValence() <= 3:
            return "NA"
        return "N"
    if sym == "O":
        return "OA"
    if sym == "S":
        return "SA" if atom.GetTotalValence() <= 2 else "S"
    if sym in ("F", "Cl", "Br", "I", "P"):
        return sym
    return sym


def smiles_to_pdbqt(smiles, out_pdbqt):
    """Pure-RDKit 3D ETKDGv3 + MMFF94 + Gasteiger charges + exact AutoDock4 torsion-tree PDBQT writer."""
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(mol, params)
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    AllChem.ComputeGasteigerCharges(mol)
    conf = mol.GetConformer()

    # Keep all heavy atoms + polar hydrogens (H bonded to N, O, S); merge non-polar H charges onto parent C
    keep_idx = set()
    charges = {}
    for a in mol.GetAtoms():
        q = float(a.GetProp("_GasteigerCharge")) if a.HasProp("_GasteigerCharge") else 0.0
        if not np.isfinite(q):
            q = 0.0
        charges[a.GetIdx()] = q
    for a in mol.GetAtoms():
        if a.GetAtomicNum() > 1:
            keep_idx.add(a.GetIdx())
        else:
            nbr = a.GetNeighbors()[0]
            if nbr.GetSymbol() in ("N", "O", "S"):
                keep_idx.add(a.GetIdx())
            else:
                charges[nbr.GetIdx()] += charges[a.GetIdx()]

    # Identify rotatable single non-ring bonds between heavy atoms (excluding terminal groups & amide C-N)
    rot_smarts = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")
    amide_smarts = Chem.MolFromSmarts("[C](=[O])-[N]")
    amide_bonds = set()
    for m in mol.GetSubstructMatches(amide_smarts):
        amide_bonds.add(tuple(sorted((m[0], m[2]))))

    rot_bonds = set()
    for a1, a2 in mol.GetSubstructMatches(rot_smarts):
        pair = tuple(sorted((a1, a2)))
        if pair in amide_bonds:
            continue
        # Ensure neither atom is terminal heavy (degree in heavy graph > 1)
        d1 = sum(1 for nb in mol.GetAtomWithIdx(a1).GetNeighbors() if nb.GetAtomicNum() > 1)
        d2 = sum(1 for nb in mol.GetAtomWithIdx(a2).GetNeighbors() if nb.GetAtomicNum() > 1)
        if d1 > 1 and d2 > 1:
            rot_bonds.add(pair)

    # Build rigid components (connected components after removing rot_bonds)
    adj_rigid = {i: [] for i in keep_idx}
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in keep_idx and v in keep_idx and tuple(sorted((u, v))) not in rot_bonds:
            adj_rigid[u].append(v)
            adj_rigid[v].append(u)

    comp_id = {}
    comps = []
    for i in sorted(keep_idx):
        if i not in comp_id:
            cid = len(comps)
            stack, members = [i], []
            comp_id[i] = cid
            while stack:
                cur = stack.pop()
                members.append(cur)
                for nb in adj_rigid[cur]:
                    if nb not in comp_id:
                        comp_id[nb] = cid
                        stack.append(nb)
            comps.append(sorted(members))

    # Build tree of rigid components connected by rotatable bonds; pick largest component as ROOT
    root_cid = int(np.argmax([len(c) for c in comps]))
    comp_edges = {c: [] for c in range(len(comps))}
    for u, v in sorted(rot_bonds):
        cu, cv = comp_id[u], comp_id[v]
        if cu != cv:
            comp_edges[cu].append((cv, u, v))
            comp_edges[cv].append((cu, v, u))

    lines = ["REMARK  Generated by pure-RDKit AD4 torsion-tree writer\n"]
    serial_map = {}
    serial_counter = [1]

    def fmt_atom(aidx):
        a = mol.GetAtomWithIdx(aidx)
        pos = conf.GetAtomPosition(aidx)
        s = serial_counter[0]
        serial_counter[0] += 1
        serial_map[aidx] = s
        aname = f"{a.GetSymbol()}{s % 100}"
        atype = _rdkit_ad4_type(a)
        q = charges[aidx]
        return f"ATOM  {s:5d} {aname:<4s} LIG A   1    {pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00    {q:6.3f} {atype:<2s}\n"

    visited = {root_cid}
    lines.append("ROOT\n")
    for aidx in comps[root_cid]:
        lines.append(fmt_atom(aidx))
    lines.append("ENDROOT\n")

    n_tors = [0]

    def dfs_branch(parent_cid):
        for child_cid, u_parent, v_child in comp_edges[parent_cid]:
            if child_cid in visited:
                continue
            visited.add(child_cid)
            n_tors[0] += 1
            # Ensure v_child is written first inside the branch so serial_map[v_child] exists
            child_atoms = [v_child] + [x for x in comps[child_cid] if x != v_child]
            v_serial_pred = serial_counter[0]
            lines.append(f"BRANCH {serial_map[u_parent]:3d} {v_serial_pred:3d}\n")
            for aidx in child_atoms:
                lines.append(fmt_atom(aidx))
            dfs_branch(child_cid)
            lines.append(f"ENDBRANCH {serial_map[u_parent]:3d} {serial_map[v_child]:3d}\n")

    dfs_branch(root_cid)
    lines.append(f"TORSDOF {n_tors[0]}\n")
    with open(out_pdbqt, "w") as f:
        f.writelines(lines)


def run_vina(rec_pdbqt, lig_pdbqt, center, out_pdbqt, box_size=22.0, exhaustiveness=16, seed=42):
    cmd = [
        VINA_EXE,
        "--receptor", rec_pdbqt,
        "--ligand", lig_pdbqt,
        "--center_x", f"{center[0]:.3f}",
        "--center_y", f"{center[1]:.3f}",
        "--center_z", f"{center[2]:.3f}",
        "--size_x", f"{box_size:.1f}",
        "--size_y", f"{box_size:.1f}",
        "--size_z", f"{box_size:.1f}",
        "--exhaustiveness", str(exhaustiveness),
        "--seed", str(seed),
        "--num_modes", "5",
        "--out", out_pdbqt,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    for ln in proc.stdout.splitlines():
        s = ln.strip()
        if s.startswith("1 "):
            parts = s.split()
            return float(parts[1])
    raise RuntimeError("Could not parse Vina score:\n" + proc.stdout)


def main():
    print("=" * 95)
    print("PAPER 3 — STEP 1: STRUCTURAL ALIGNMENT & BASELINE DOCKING VALIDATION (AUTODOCK VINA 1.2.7)")
    print("=" * 95)

    _, _, pocket_center = align_af_to_hs()

    # Extract FMN + ORO cofactor lines from 6QU7 (in exact aligned reference frame!)
    hs_lines = open(os.path.join(STR_DIR, "6QU7_HsDHODH.pdb")).readlines()
    fmn_oro = [ln for ln in hs_lines if ln.startswith("HETATM") and ln[17:20].strip() in ("FMN", "ORO")]
    af_wt_lines = open(os.path.join(PREP_DIR, "AfDHODH_WT_aligned.pdb")).readlines()

    # Build 5 receptors: AfDHODH_WT, G119V, G119C, G119S (trimming disordered N-term 1-75) + HsDHODH_6QU7
    receptors = {}
    for tag in ["AfDHODH_WT", "AfDHODH_G119V", "AfDHODH_G119C", "AfDHODH_G119S"]:
        mcode = "WT" if tag == "AfDHODH_WT" else tag.split("_")[1]
        mlines = build_g119_mutant_lines(af_wt_lines, mcode)
        rp = os.path.join(PREP_DIR, f"{tag}.pdbqt")
        write_receptor_pdbqt(mlines, fmn_oro, rp, min_res=76)
        receptors[tag] = rp

    hs_rp = os.path.join(PREP_DIR, "HsDHODH_6QU7.pdbqt")
    write_receptor_pdbqt(hs_lines, fmn_oro, hs_rp, min_res=1)
    receptors["HsDHODH_6QU7"] = hs_rp

    # 3 Reference Ligands (Olorofim, Ipflufenoquin agricultural cross-resistance fungicide, Brequinar HsDHODH control)
    ligands = {
        "Olorofim": "CC1=CC(=C(N1C)C(=O)C(=O)NC2=CC=C(C=C2)N3CCN(CC3)C4=NC=C(C=N4)F)C5=CC=CC=C5",
        "Brequinar": "CC1=C(C=C2C(=N1)C=CC(=C2C(=O)O)C3=CC=C(C=C3)C4=CC=CC=C4F)F",
        "Ipflufenoquin": "CC(C)C1=NC2=C(C=C(C=C2)F)C(=C1C(=O)OC)OC3=CC=C(C=C3)F",
    }
    lig_paths = {}
    for lname, smi in ligands.items():
        lp = os.path.join(PREP_DIR, f"{lname}.pdbqt")
        smiles_to_pdbqt(smi, lp)
        lig_paths[lname] = lp

    # Dock all 3 benchmark ligands across all 5 receptors (3 seeds averaged for precision!)
    rows = []
    print("\nRunning AutoDock Vina 1.2.7 (exhaustiveness=16, 3 seeds per complex)...")
    for lname, lp in lig_paths.items():
        row = {"Ligand": lname}
        for rname, rp in receptors.items():
            scores = []
            for sd in (42, 101, 2026):
                out_p = os.path.join(DOCK_DIR, f"{lname}__{rname}_s{sd}.pdbqt")
                sc = run_vina(rp, lp, pocket_center, out_p, box_size=22.0, exhaustiveness=16, seed=sd)
                scores.append(sc)
            row[rname] = np.mean(scores)
            row[rname + "_sd"] = np.std(scores)
        row["ddG_G119V"] = row["AfDHODH_G119V"] - row["AfDHODH_WT"]  # positive = loss of binding (resistance!)
        row["ddG_G119C"] = row["AfDHODH_G119C"] - row["AfDHODH_WT"]
        row["ddG_Selectivity_WT_vs_Hs"] = row["AfDHODH_WT"] - row["HsDHODH_6QU7"]  # negative = fungal-selective!
        rows.append(row)
        print(f"  {lname:14s} | Af_WT={row['AfDHODH_WT']:6.2f} | G119V={row['AfDHODH_G119V']:6.2f} (ddG={row['ddG_G119V']:+.2f}) | G119C={row['AfDHODH_G119C']:6.2f} (ddG={row['ddG_G119C']:+.2f}) | G119S={row['AfDHODH_G119S']:6.2f} | Hs={row['HsDHODH_6QU7']:6.2f} | Sel(Af-Hs)={row['ddG_Selectivity_WT_vs_Hs']:+.2f}")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(os.path.join(BASE_DIR, "baseline_validation_docking.csv"), index=False)
    print(f"\nSaved baseline validation to {BASE_DIR}/baseline_validation_docking.csv")


if __name__ == "__main__":
    main()
