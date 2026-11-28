# Multi-Scale In Silico Redesign of Olorofim Against G119-Mutant *Aspergillus fumigatus* DHODH

**Author:** Benjamin Goodluck Otuya (ORCID: [0009-0005-9583-6728](https://orcid.org/0009-0005-9583-6728))  
**Affiliation:** Department of Biochemistry, Ahmadu Bello University, Zaria, Kaduna State, Nigeria  
**Target Journal:** *Computational Biology and Chemistry* (Elsevier)

## Overview
This repository provides the complete, reproducible computational bioengineering pipeline and all empirical outputs for the multi-scale *in silico* redesign of **olorofim (F901318)** to overcome `AfDHODH` `G119V/G119C/G119S` resistance mutations and quench 2-oxoacetamide photochemical/metabolic soft spots.

### Key Findings
- **3D Cavity Collapse:** `G119V`, `G119C`, and `G119S` constrict the `AfDHODH` ubiquinone pocket from **429.5 Å³** to **364.1–375.5 Å³** (−54.0 to −65.4 Å³), sterically ejecting parent olorofim in `G119C` (13.56 Å from `C119`).
- **Quantum Fukui Soft-Spot Quenching:** Replacing the 2-oxoacetamide dicarbonyl with a mono-amide (`C1_MonoAmide`, TOPSIS = 0.871, rank #1) or α,α-difluoroamide-azetidine (`D5_Hybrid_Azet_CF2`, TOPSIS = 0.833, rank #2) widens the EHT HOMO–LUMO gap by **+0.76 to +0.80 eV** and quenches linker radical Fukui density $f^0$ by **96.3–99.6%**.
- **Systems-Biology Pyrimidine ODE Rescue (200-run ±30% MC):** At 1.0 µM clinical exposure, predicted fungal pyrimidine flux suppression in `G119V` increases from **13.6%** (parent olorofim) to **94.2%** (`C1_MonoAmide`) and **85.6%** (`D5_Hybrid_Azet_CF2`).

## Repository Structure
- `Olorofim_Multiscale_Redesign_Full_Pipeline.ipynb`: Interactive all-in-one Jupyter notebook reproducing tables and summary figures.
- `scripts/`: Standalone Python pipeline scripts (`step1`–`step3`).
- `results/`: Complete CSV datasets (25-compound TOPSIS screen, 3D cavity volumes & contacts, EHT Fukui indices, and pyrimidine ODE sensitivity).
- `figures/`: Publication-ready 300-DPI figures (`Figure_1`–`Figure_5`).

## License
MIT License.
