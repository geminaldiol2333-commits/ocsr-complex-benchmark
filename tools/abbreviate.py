# -*- coding: utf-8 -*-
"""
OCSR-complex v3.0 Protecting-Group & Functional-Group Abbreviation Engine
(Superatoms).

Supports 36 standard organic chemistry abbreviations with:
  - Largest-match-first priority (e.g. OTBDPS > OTBS > OTMS; NHFmoc > NHCbz > NHBoc)
  - Chirality-preserving collapse (keeps exact neighbor-list index order around
    chiral parent atoms so 2D wedges & round-trip CIP codes are 100% invariant)
  - Directional left/right labels (e.g. `BocHN` vs `NHBoc`, `TBSO` vs `OTBS`,
    `EtO2C` vs `CO2Et`) chosen from the entering 2D bond vector
  - Exact round-trip superatom expansion (`expand_superatoms` and
    `expand_prediction_smiles`) for both ChemDraw QA and `eval_ocsr.py`
  - CDXML subscript formatting (`CO2Et`, `CF3`, `NO2`, `SO2Me`)
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


@dataclass(frozen=True)
class AbbrevSpec:
    key: str
    right_label: str       # used when entering bond comes from the left (vx >= -0.15)
    left_label: str        # used when entering bond comes from the right (vx < -0.15)
    fragment_smiles: str   # dummy-anchored fragment, e.g. "*O[Si](C)(C)C(C)(C)C"
    smarts: str            # SMARTS with atom 0 = attachment core atom (not in group), atom 1 = group root
    heavy_count: int       # heavy atoms in the substituent (excluding atom 0)


# Ordered largest / most-specific first so greedily collapsing avoids partial hits
ABBREV_SPECS: Tuple[AbbrevSpec, ...] = (
    # --- Silyl ethers ---
    AbbrevSpec("OTBDPS", "OTBDPS", "TBDPSO", "*O[Si](c1ccccc1)(c1ccccc1)C(C)(C)C",
               "[!#1]!@-[OX2;D2][Si;D4]([c;D3]1[cH][cH][cH][cH][cH]1)([c;D3]2[cH][cH][cH][cH][cH]2)[CX4;D4]([CH3])([CH3])[CH3]", 18),
    AbbrevSpec("OTIPS", "OTIPS", "TIPSO", "*O[Si](C(C)C)(C(C)C)C(C)C",
               "[!#1]!@-[OX2;D2][Si;D4]([CH;D3]([CH3])[CH3])([CH;D3]([CH3])[CH3])[CH;D3]([CH3])[CH3]", 11),
    AbbrevSpec("OTBS", "OTBS", "TBSO", "*O[Si](C)(C)C(C)(C)C",
               "[!#1]!@-[OX2;D2][Si;D4]([CH3])([CH3])[CX4;D4]([CH3])([CH3])[CH3]", 8),
    AbbrevSpec("OTES", "OTES", "TESO", "*O[Si](CC)(CC)CC",
               "[!#1]!@-[OX2;D2][Si;D4]([CH2;D2][CH3])([CH2;D2][CH3])[CH2;D2][CH3]", 8),
    AbbrevSpec("OTMS", "OTMS", "TMSO", "*O[Si](C)(C)C",
               "[!#1]!@-[OX2;D2][Si;D4]([CH3])([CH3])[CH3]", 5),
    AbbrevSpec("TBS", "TBS", "TBS", "*[Si](C)(C)C(C)(C)C",
               "[!#1;!#8]!@-[Si;D4]([CH3])([CH3])[CX4;D4]([CH3])([CH3])[CH3]", 7),
    AbbrevSpec("TMS", "TMS", "TMS", "*[Si](C)(C)C",
               "[!#1;!#8]!@-[Si;D4]([CH3])([CH3])[CH3]", 4),

    # --- Carbamate / amide / sulfonamide N-protecting groups ---
    AbbrevSpec("NHFmoc", "NHFmoc", "FmocHN", "*NC(=O)OCC1c2ccccc2-c2ccccc12",
               "[!#1]!@-[NH1;D2][CX3;D3](=[OX1])[OX2;D2][CH2;D2][CH1;D3]1c2[cH][cH][cH][cH]c2-c2[cH][cH][cH][cH]c12", 18),
    AbbrevSpec("Fmoc", "Fmoc", "Fmoc", "*C(=O)OCC1c2ccccc2-c2ccccc12",
               "[NX3]!@-[CX3;D3](=[OX1])[OX2;D2][CH2;D2][CH1;D3]1c2[cH][cH][cH][cH]c2-c2[cH][cH][cH][cH]c12", 17),
    AbbrevSpec("NHCbz", "NHCbz", "CbzHN", "*NC(=O)OCc1ccccc1",
               "[!#1]!@-[NH1;D2][CX3;D3](=[OX1])[OX2;D2][CH2;D2][c;D3]1[cH][cH][cH][cH][cH]1", 11),
    AbbrevSpec("Cbz", "Cbz", "Cbz", "*C(=O)OCc1ccccc1",
               "[NX3]!@-[CX3;D3](=[OX1])[OX2;D2][CH2;D2][c;D3]1[cH][cH][cH][cH][cH]1", 10),
    AbbrevSpec("NHBoc", "NHBoc", "BocHN", "*NC(=O)OC(C)(C)C",
               "[!#1]!@-[NH1;D2][CX3;D3](=[OX1])[OX2;D2][CX4;D4]([CH3])([CH3])[CH3]", 8),
    AbbrevSpec("Boc", "Boc", "Boc", "*C(=O)OC(C)(C)C",
               "[NX3]!@-[CX3;D3](=[OX1])[OX2;D2][CX4;D4]([CH3])([CH3])[CH3]", 7),
    AbbrevSpec("NHTs", "NHTs", "TsHN", "*NS(=O)(=O)c1ccc(C)cc1",
               "[!#1]!@-[NH1;D2][SX4;D4](=[OX1])(=[OX1])[c;D3]1[cH][cH][c;D3]([CH3])[cH][cH]1", 11),
    AbbrevSpec("NHTf", "NHTf", "TfHN", "*NS(=O)(=O)C(F)(F)F",
               "[!#1]!@-[NH1;D2][SX4;D4](=[OX1])(=[OX1])[CX4;D4](F)(F)F", 8),
    AbbrevSpec("NHAc", "NHAc", "AcHN", "*NC(=O)C",
               "[!#1]!@-[NH1;D2][CX3;D3](=[OX1])[CH3]", 4),
    AbbrevSpec("NHBz", "NHBz", "BzHN", "*NC(=O)c1ccccc1",
               "[!#1]!@-[NH1;D2][CX3;D3](=[OX1])[c;D3]1[cH][cH][cH][cH][cH]1", 9),

    # --- Sulfonates & esters / acyl ---
    AbbrevSpec("OTs", "OTs", "TsO", "*OS(=O)(=O)c1ccc(C)cc1",
               "[!#1]!@-[OX2;D2][SX4;D4](=[OX1])(=[OX1])[c;D3]1[cH][cH][c;D3]([CH3])[cH][cH]1", 11),
    AbbrevSpec("Ts", "Ts", "Ts", "*S(=O)(=O)c1ccc(C)cc1",
               "[NX3]!@-[SX4;D4](=[OX1])(=[OX1])[c;D3]1[cH][cH][c;D3]([CH3])[cH][cH]1", 10),
    AbbrevSpec("OTf", "OTf", "TfO", "*OS(=O)(=O)C(F)(F)F",
               "[!#1]!@-[OX2;D2][SX4;D4](=[OX1])(=[OX1])[CX4;D4](F)(F)F", 8),
    AbbrevSpec("OMs", "OMs", "MsO", "*OS(=O)(=O)C",
               "[!#1]!@-[OX2;D2][SX4;D4](=[OX1])(=[OX1])[CH3]", 5),
    AbbrevSpec("Ms", "Ms", "Ms", "*S(=O)(=O)C",
               "[NX3]!@-[SX4;D4](=[OX1])(=[OX1])[CH3]", 4),
    AbbrevSpec("OPMB", "OPMB", "PMBO", "*OCc1ccc(OC)cc1",
               "[!#1]!@-[OX2;D2][CH2;D2][c;D3]1[cH][cH][c;D3]([OX2;D2][CH3])[cH][cH]1", 10),
    AbbrevSpec("OBn", "OBn", "BnO", "*OCc1ccccc1",
               "[!#1]!@-[OX2;D2][CH2;D2][c;D3]1[cH][cH][cH][cH][cH]1", 8),
    AbbrevSpec("Bn", "Bn", "Bn", "*Cc1ccccc1",
               "[NX3]!@-[CH2;D2][c;D3]1[cH][cH][cH][cH][cH]1", 7),
    AbbrevSpec("OBz", "OBz", "BzO", "*OC(=O)c1ccccc1",
               "[!#1]!@-[OX2;D2][CX3;D3](=[OX1])[c;D3]1[cH][cH][cH][cH][cH]1", 9),
    AbbrevSpec("OPiv", "OPiv", "PivO", "*OC(=O)C(C)(C)C",
               "[!#1]!@-[OX2;D2][CX3;D3](=[OX1])[CX4;D4]([CH3])([CH3])[CH3]", 7),
    AbbrevSpec("OMOM", "OMOM", "MOMO", "*OCOC",
               "[!#1]!@-[OX2;D2][CH2;D2][OX2;D2][CH3]", 4),
    AbbrevSpec("OAc", "OAc", "AcO", "*OC(=O)C",
               "[!#1]!@-[OX2;D2][CX3;D3](=[OX1])[CH3]", 4),

    # --- Carboxylate esters & common substituents ---
    AbbrevSpec("CO2tBu", "CO2tBu", "tBuO2C", "*C(=O)OC(C)(C)C",
               "[#6]!@-[CX3;D3](=[OX1])[OX2;D2][CX4;D4]([CH3])([CH3])[CH3]", 7),
    AbbrevSpec("CO2Et", "CO2Et", "EtO2C", "*C(=O)OCC",
               "[#6]!@-[CX3;D3](=[OX1])[OX2;D2][CH2;D2][CH3]", 5),
    AbbrevSpec("CO2Me", "CO2Me", "MeO2C", "*C(=O)OC",
               "[#6]!@-[CX3;D3](=[OX1])[OX2;D2][CH3]", 4),
    AbbrevSpec("Ph", "Ph", "Ph", "*c1ccccc1",
               "[!#1]!@-[c;D3]1[cH][cH][cH][cH][cH]1", 6),
    AbbrevSpec("tBu", "tBu", "tBu", "*C(C)(C)C",
               "[!#1;!#8]!@-[CX4;D4]([CH3])([CH3])[CH3]", 4),
    AbbrevSpec("CF3", "CF3", "F3C", "*C(F)(F)F",
               "[!#1]!@-[CX4;D4](F)(F)F", 4),
    AbbrevSpec("OMe", "OMe", "MeO", "*OC",
               "[!#1]!@-[OX2;D2][CH3]", 2),
)

SPEC_BY_KEY: Dict[str, AbbrevSpec] = {s.key: s for s in ABBREV_SPECS}
LABEL_TO_SPEC: Dict[str, AbbrevSpec] = {}
for _s in ABBREV_SPECS:
    LABEL_TO_SPEC[_s.key] = _s
    LABEL_TO_SPEC[_s.right_label] = _s
    LABEL_TO_SPEC[_s.left_label] = _s
    LABEL_TO_SPEC[_s.right_label.upper()] = _s
    LABEL_TO_SPEC[_s.left_label.upper()] = _s
# Common literature synonyms
_EXTRA_SYNONYMS = {
    "TBDMS": "TBS", "OTBDMS": "OTBS", "TBDMSO": "OTBS",
    "COOMe": "CO2Me", "MeOOC": "CO2Me",
    "COOEt": "CO2Et", "EtOOC": "CO2Et",
    "COOtBu": "CO2tBu", "tBuOOC": "CO2tBu",
    "AcO": "OAc", "BzO": "OBz", "BnO": "OBn",
    "CBz": "Cbz", "Z": "Cbz", "NHZ": "NHCbz", "ZHN": "NHCbz",
    "BOC": "Boc", "t-Bu": "tBu", "tert-Bu": "tBu",
}
for _alias, _target in _EXTRA_SYNONYMS.items():
    if _target in SPEC_BY_KEY:
        LABEL_TO_SPEC[_alias] = SPEC_BY_KEY[_target]
        LABEL_TO_SPEC[_alias.upper()] = SPEC_BY_KEY[_target]

_COMPILED_SPECS: List[Tuple[AbbrevSpec, Chem.Mol]] = [
    (spec, Chem.MolFromSmarts(spec.smarts)) for spec in ABBREV_SPECS
]


def find_collapsible_groups(
    mol: Chem.Mol,
    *,
    max_groups: int = 4,
    min_remaining_heavy: int = 6,
    include_small: bool = False,
) -> List[Tuple[AbbrevSpec, int, Tuple[int, ...]]]:
    """
    Find non-overlapping pendent protecting/functional groups suitable for
    superatom collapse.
    Returns list of (AbbrevSpec, parent_atom_idx, group_atom_indices_tuple).
    """
    if mol is None or mol.GetNumHeavyAtoms() <= min_remaining_heavy:
        return []
    claimed: Set[int] = set()
    claimed_parents: Set[int] = set()
    chosen: List[Tuple[AbbrevSpec, int, Tuple[int, ...]]] = []
    remaining = mol.GetNumHeavyAtoms()

    for spec, pat in _COMPILED_SPECS:
        if pat is None:
            continue
        if not include_small and spec.key in ("OMe", "CF3", "Ph", "tBu") and len(chosen) >= 2:
            continue
        for match in mol.GetSubstructMatches(pat):
            if len(chosen) >= max_groups:
                return chosen
            parent_idx = match[0]
            group_atoms = tuple(match[1:])
            group_set = set(group_atoms)
            if parent_idx in claimed or (group_set & claimed):
                continue
            # Avoid collapsing two substituents on the exact same parent carbon
            # if it is a stereocenter (cleaner visually & unambiguously reversible)
            if parent_idx in claimed_parents:
                continue
            # Ensure the matched group is strictly pendent: only ONE bond connects
            # group_set to the rest of the molecule (via parent_idx -> group_atoms[0])
            external_bonds = []
            for idx in group_atoms:
                atom = mol.GetAtomWithIdx(idx)
                for nb in atom.GetNeighbors():
                    nb_idx = nb.GetIdx()
                    if nb_idx not in group_set:
                        external_bonds.append((idx, nb_idx))
            if len(external_bonds) != 1 or external_bonds[0][1] != parent_idx:
                continue
            # Never collapse if the remaining core would get too tiny
            if remaining - len(group_atoms) + 1 < min_remaining_heavy:
                continue
            chosen.append((spec, parent_idx, group_atoms))
            claimed.update(group_set)
            claimed_parents.add(parent_idx)
            remaining -= (len(group_atoms) - 1)
    return chosen


def collapse_to_superatoms(
    mol: Chem.Mol,
    *,
    max_groups: int = 4,
    min_remaining_heavy: int = 6,
    include_small: bool = False,
) -> Tuple[Chem.Mol, List[str]]:
    """
    Collapse eligible protecting/functional groups into dummy-atom superatoms
    while preserving 100% of parent stereocenters & exact neighbor bond order!

    How chirality preservation works:
      Instead of removing the attachment atom and appending a new dummy at the
      end of the atom list (which changes neighbor-index parity around chiral
      parents), we mutate the group's root atom `group_atoms[0]` IN PLACE into
      atomic number 0 (`*`) and delete only `group_atoms[1:]`. Because the
      relative index order of all neighbors of `parent_idx` is untouched,
      RDKit's `CHI_TETRAHEDRAL_CW/CCW` tag stays 100% identical!
    """
    groups = find_collapsible_groups(
        mol,
        max_groups=max_groups,
        min_remaining_heavy=min_remaining_heavy,
        include_small=include_small,
    )
    if not groups:
        return Chem.Mol(mol), []

    rw = Chem.RWMol(mol)
    atoms_to_delete: List[int] = []
    applied_keys: List[str] = []

    for spec, parent_idx, group_atoms in groups:
        root_idx = group_atoms[0]
        # Mutate root atom in-place into superatom placeholder '*'
        root_atom = rw.GetAtomWithIdx(root_idx)
        root_atom.SetAtomicNum(0)
        root_atom.SetFormalCharge(0)
        root_atom.SetIsAromatic(False)
        root_atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        root_atom.SetNumExplicitHs(0)
        root_atom.SetNoImplicit(True)
        root_atom.SetProp("_abbrev_key", spec.key)
        root_atom.SetProp("_abbrev_right", spec.right_label)
        root_atom.SetProp("_abbrev_left", spec.left_label)
        root_atom.SetProp("_abbrev_smiles", spec.fragment_smiles)
        root_atom.SetProp("molFileAlias", spec.right_label)
        # Ensure bond between parent and root is a single non-aromatic bond
        b = rw.GetBondBetweenAtoms(parent_idx, root_idx)
        if b is not None:
            b.SetBondType(Chem.BondType.SINGLE)
            b.SetIsAromatic(False)
        atoms_to_delete.extend(group_atoms[1:])
        applied_keys.append(spec.key)

    # Delete non-root substituent atoms in descending index order so remaining indices
    # keep their exact relative ordering (preserving every tetrahedral ChiralTag!)
    for idx in sorted(set(atoms_to_delete), reverse=True):
        rw.RemoveAtom(idx)

    out = rw.GetMol()
    try:
        Chem.SanitizeMol(
            out,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
        )
    except Exception:
        pass
    out.SetProp("_v3_abbreviated_groups", ",".join(applied_keys))
    return out, applied_keys


def apply_directional_abbrev_labels(mol: Chem.Mol) -> None:
    """
    Update `molFileAlias` on every superatom dummy according to its 2D entering
    bond vector (`vx < -0.15` -> left label like `BocHN`/`TBSO`, else right
    label like `NHBoc`/`OTBS`).
    """
    if mol is None or mol.GetNumConformers() == 0:
        return
    conf = mol.GetConformer()
    for atom in mol.GetAtoms():
        if not atom.HasProp("_abbrev_key"):
            continue
        p = conf.GetAtomPosition(atom.GetIdx())
        vx = 1.0
        nbs = list(atom.GetNeighbors())
        if nbs:
            q = conf.GetAtomPosition(nbs[0].GetIdx())
            dx, dy = p.x - q.x, p.y - q.y
            dist = (dx * dx + dy * dy) ** 0.5
            if dist > 1e-6:
                vx = dx / dist
        label = atom.GetProp("_abbrev_left") if vx < -0.15 else atom.GetProp("_abbrev_right")
        atom.SetProp("molFileAlias", label)
        atom.SetProp("_abbrev_label", label)


def expand_superatoms(mol: Chem.Mol) -> Optional[Chem.Mol]:
    """
    Expand all dummy-atom superatoms (identified by `_abbrev_smiles`,
    `_abbrev_key`, or `molFileAlias`) back into a full-atom RDKit Mol while
    preserving parent tetrahedral chirality!
    """
    if mol is None:
        return None
    dummy_specs: List[Tuple[int, AbbrevSpec]] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 0:
            continue
        spec: Optional[AbbrevSpec] = None
        if atom.HasProp("_abbrev_key"):
            spec = SPEC_BY_KEY.get(atom.GetProp("_abbrev_key"))
        if spec is None and atom.HasProp("molFileAlias"):
            alias = atom.GetProp("molFileAlias").strip()
            spec = LABEL_TO_SPEC.get(alias) or LABEL_TO_SPEC.get(alias.upper())
        if spec is None and atom.HasProp("_abbrev_label"):
            alias = atom.GetProp("_abbrev_label").strip()
            spec = LABEL_TO_SPEC.get(alias) or LABEL_TO_SPEC.get(alias.upper())
        if spec is None:
            return None  # unknown dummy atom -> cannot expand safely
        dummy_specs.append((atom.GetIdx(), spec))

    if not dummy_specs:
        return Chem.Mol(mol)

    rw = Chem.RWMol(mol)
    # Replace each dummy in-place with the root atom of its fragment, and append
    # the remaining fragment atoms. Because the root atom keeps `dummy_idx`, the
    # neighbor index order around every chiral parent stays 100% invariant!
    for dummy_idx, spec in dummy_specs:
        frag = Chem.MolFromSmiles(spec.fragment_smiles)
        if frag is None:
            return None
        star_idx = next((a.GetIdx() for a in frag.GetAtoms() if a.GetAtomicNum() == 0), None)
        if star_idx is None:
            return None
        star_nbs = list(frag.GetAtomWithIdx(star_idx).GetNeighbors())
        if len(star_nbs) != 1:
            return None
        frag_root_idx = star_nbs[0].GetIdx()
        frag_root = frag.GetAtomWithIdx(frag_root_idx)

        # Mutate dummy_idx in-place into frag_root
        dst = rw.GetAtomWithIdx(dummy_idx)
        dst.SetAtomicNum(frag_root.GetAtomicNum())
        dst.SetFormalCharge(frag_root.GetFormalCharge())
        dst.SetIsAromatic(frag_root.GetIsAromatic())
        dst.SetChiralTag(frag_root.GetChiralTag())
        dst.SetNumExplicitHs(0)
        dst.SetNoImplicit(False)
        for prop in ("_abbrev_key", "_abbrev_right", "_abbrev_left", "_abbrev_smiles",
                     "_abbrev_label", "molFileAlias"):
            if dst.HasProp(prop):
                dst.ClearProp(prop)

        # Copy remaining fragment atoms & bonds
        idx_map: Dict[int, int] = {frag_root_idx: dummy_idx}
        for fa in frag.GetAtoms():
            fi = fa.GetIdx()
            if fi in (star_idx, frag_root_idx):
                continue
            new_a = Chem.Atom(fa.GetAtomicNum())
            new_a.SetFormalCharge(fa.GetFormalCharge())
            new_a.SetIsAromatic(fa.GetIsAromatic())
            new_a.SetChiralTag(fa.GetChiralTag())
            idx_map[fi] = rw.AddAtom(new_a)
        for fb in frag.GetBonds():
            u, v = fb.GetBeginAtomIdx(), fb.GetEndAtomIdx()
            if u == star_idx or v == star_idx:
                continue
            rw.AddBond(idx_map[u], idx_map[v], fb.GetBondType())
            if fb.GetIsAromatic():
                rw.GetBondBetweenAtoms(idx_map[u], idx_map[v]).SetIsAromatic(True)

    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
        Chem.AssignStereochemistry(out, force=True, cleanIt=True)
    except Exception:
        return None
    return out


def expand_prediction_smiles(smiles: str) -> str:
    """
    Expand CXSMILES superatom aliases (e.g. `*[C@H](C)O |$OTBS$|`) or RDKit
    abbreviated mols into full-atom canonical isomeric SMILES for fair scoring.
    If the input has no superatoms, returns it unchanged.
    """
    raw = (smiles or "").strip()
    if not raw or ("*" not in raw and "$" not in raw):
        return raw
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        return raw
    # Map CXSMILES atomLabel -> molFileAlias if present
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0 and not atom.HasProp("molFileAlias"):
            for p in ("atomLabel", "_MolFileRLabel", "dummyLabel"):
                if atom.HasProp(p):
                    atom.SetProp("molFileAlias", atom.GetProp(p))
                    break
    expanded = expand_superatoms(mol)
    if expanded is None:
        return raw
    try:
        return Chem.MolToSmiles(expanded, isomericSmiles=True)
    except Exception:
        return raw


def _append_formula_runs(t_elem: ET.Element, label: str, template_s: Optional[ET.Element]) -> None:
    """Populate a CDXML `<t>` node with normal text and subscripted formula digits."""
    base_attrib = dict(template_s.attrib) if template_s is not None else {"font": "3", "size": "10"}
    base_attrib.pop("face", None)
    # Split into runs of digits vs non-digits (chemical subscripts like CO2Et, CF3, NO2)
    for part in re.findall(r"\d+|\D+", label):
        s_el = ET.SubElement(t_elem, "s", dict(base_attrib))
        if part.isdigit():
            s_el.set("face", "32")  # ChemDraw CDXML face bit 32 = Subscript
        s_el.text = part


def patch_cdxml_abbreviations(cdxml: str) -> Tuple[str, int]:
    """
    Format superatom alias `<n>` nodes in CDXML so ChemDraw renders clean
    chemical labels (e.g. subscripted `CO2Et`, `CF3`) and protects them from
    carbon-label stripping.
    """
    try:
        root = ET.fromstring(cdxml)
    except ET.ParseError:
        return cdxml, 0

    patched = 0
    for node in root.iter("n"):
        # ChemDraw imports V2000 alias atoms with NodeType="Unspecified" or Nickname
        t_node = node.find("t")
        if t_node is None:
            continue
        text = "".join(part.text or "" for part in t_node.iter("s")).strip()
        if text not in LABEL_TO_SPEC:
            continue
        first_s = t_node.find("s")
        # Rebuild `<s>` runs with proper formula subscripts if digits exist
        if any(ch.isdigit() for ch in text):
            for child in list(t_node):
                t_node.remove(child)
            _append_formula_runs(t_node, text, first_s)
        node.set("NodeType", "Nickname")
        patched += 1
    if not patched:
        return cdxml, 0
    return ET.tostring(root, encoding="unicode"), patched
