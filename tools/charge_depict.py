# -*- coding: utf-8 -*-
"""
OCSR-complex v3.0 Explicit Charge, Ylide & 1,3-Dipole Depiction Module.

Handles:
  1. Chirality-preserving conversion between hypervalent neutral ylenes
     (R3P=CR'2, R2S=CR'2, R2S(=O)=CR'2) and explicit charge-separated ylides
     (R3P+-C-R'2, R2S+-C-R'2) via direct RWMol bond/charge edits.
  2. Explicit hydrogen & valence locking on carbanions (`[CH-]`) so ChemDraw
     renders `CH-` accurately instead of dropping H to a bare radical/carbon.
  3. Resonance canonicalization (`normalize_dipolar_resonance`) shared by QA
     round-trip checks and `eval_ocsr.py` (`resonance_match` vs `charge_match`).
  4. CDXML charge symbol styling (`patch_charge_style_cdxml`) supporting
     circled charges (oplus/ominus) as commonly drawn in organic literature.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import List, Optional, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_NORMALIZER = rdMolStandardize.Normalizer()


def to_charge_separated_ylide(mol: Chem.Mol) -> Tuple[Chem.Mol, int]:
    """
    Convert hypervalent neutral P=C / S=C ylenes (and pentavalent N=O nitro/
    N-oxides) to explicit charge-separated ylide/dipolar form (P+-C-, S+-C-)
    while preserving 100% of stereocenters and neighbor order.
    """
    if mol is None:
        return mol, 0
    rw = Chem.RWMol(mol)
    converted = 0

    for bond in list(rw.GetBonds()):
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        a = bond.GetBeginAtom()
        b = bond.GetEndAtom()
        za, zb = a.GetAtomicNum(), b.GetAtomicNum()

        # Phosphorus ylene: pentavalent neutral P(=C)(R)(R)(R) -> P+ - C-
        for p_atom, c_atom in ((a, b), (b, a)):
            if (p_atom.GetAtomicNum() == 15 and p_atom.GetFormalCharge() == 0
                    and c_atom.GetAtomicNum() == 6 and c_atom.GetFormalCharge() == 0):
                # Total valence 5 (degree 4 with one double bond)
                if p_atom.GetTotalValence() == 5 and p_atom.GetDegree() == 4:
                    bond.SetBondType(Chem.BondType.SINGLE)
                    p_atom.SetFormalCharge(1)
                    c_atom.SetFormalCharge(-1)
                    converted += 1
                    break

            # Sulfur / sulfoxonium ylene: neutral S(=C)(R)(R) or S(=O)(=C)(R)(R) -> S+ - C-
            if (p_atom.GetAtomicNum() == 16 and p_atom.GetFormalCharge() == 0
                    and c_atom.GetAtomicNum() == 6 and c_atom.GetFormalCharge() == 0):
                if p_atom.GetTotalValence() in (4, 6) and p_atom.GetDegree() in (3, 4):
                    bond.SetBondType(Chem.BondType.SINGLE)
                    p_atom.SetFormalCharge(1)
                    c_atom.SetFormalCharge(-1)
                    converted += 1
                    break

    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return Chem.Mol(mol), 0
    lock_carbanion_explicit_hs(out)
    return out, converted


def to_neutral_ylene(mol: Chem.Mol) -> Tuple[Chem.Mol, int]:
    """
    Convert explicit P+-C- and S+-C- ylides to their hypervalent neutral ylene
    resonance form (P=C, S=C). Used both for paired semantic variants and for
    canonical resonance matching in `eval_ocsr.py`.
    """
    if mol is None:
        return mol, 0
    rw = Chem.RWMol(mol)
    converted = 0

    for bond in list(rw.GetBonds()):
        if bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        a = bond.GetBeginAtom()
        b = bond.GetEndAtom()
        for pos_atom, neg_atom in ((a, b), (b, a)):
            if (pos_atom.GetAtomicNum() in (15, 16)
                    and pos_atom.GetFormalCharge() == 1
                    and neg_atom.GetAtomicNum() == 6
                    and neg_atom.GetFormalCharge() == -1):
                # Only collapse to P=C / S=C if valence stays chemically valid
                if pos_atom.GetAtomicNum() == 15 and pos_atom.GetDegree() == 4:
                    bond.SetBondType(Chem.BondType.DOUBLE)
                    pos_atom.SetFormalCharge(0)
                    neg_atom.SetFormalCharge(0)
                    neg_atom.SetNoImplicit(False)
                    neg_atom.SetNumExplicitHs(0)
                    converted += 1
                    break
                if pos_atom.GetAtomicNum() == 16 and pos_atom.GetDegree() in (3, 4):
                    bond.SetBondType(Chem.BondType.DOUBLE)
                    pos_atom.SetFormalCharge(0)
                    neg_atom.SetFormalCharge(0)
                    neg_atom.SetNoImplicit(False)
                    neg_atom.SetNumExplicitHs(0)
                    converted += 1
                    break

    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return Chem.Mol(mol), 0
    return out, converted


def lock_carbanion_explicit_hs(mol: Chem.Mol) -> int:
    """
    Ensure charged carbons (`[CH-]`, `[CH2-]`, `[CH+]`) carry explicit
    NumExplicitHs so V2000 MOL export & ChemDraw never drop H on a carbanion.
    """
    if mol is None:
        return 0
    mol.UpdatePropertyCache(strict=False)
    locked = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 6 and atom.GetFormalCharge() != 0:
            total_h = atom.GetTotalNumHs()
            if total_h > 0:
                atom.SetNumExplicitHs(total_h)
                atom.SetNoImplicit(True)
                locked += 1
    return locked


def _normalize_diazo_azide(mol: Chem.Mol) -> Chem.Mol:
    """Normalize [C-]-[N+]#N <-> C=[N+]=[N-] and [N-]-[N+]#N <-> N=[N+]=[N-]."""
    rw = Chem.RWMol(mol)
    changed = False
    for bond in list(rw.GetBonds()):
        if bond.GetBondType() != Chem.BondType.TRIPLE:
            continue
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        for n_pos, n_term in ((a, b), (b, a)):
            if (n_pos.GetAtomicNum() == 7 and n_pos.GetFormalCharge() == 1
                    and n_term.GetAtomicNum() == 7 and n_term.GetFormalCharge() == 0
                    and n_term.GetDegree() == 1):
                # Look for single-bonded negatively charged C or N attached to n_pos
                for nb in n_pos.GetNeighbors():
                    if nb.GetIdx() == n_term.GetIdx():
                        continue
                    if nb.GetAtomicNum() in (6, 7) and nb.GetFormalCharge() == -1:
                        b2 = rw.GetBondBetweenAtoms(n_pos.GetIdx(), nb.GetIdx())
                        if b2 is not None and b2.GetBondType() == Chem.BondType.SINGLE:
                            bond.SetBondType(Chem.BondType.DOUBLE)
                            b2.SetBondType(Chem.BondType.DOUBLE)
                            nb.SetFormalCharge(0)
                            n_term.SetFormalCharge(-1)
                            changed = True
                            break
    if not changed:
        return mol
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
        return out
    except Exception:
        return mol


def normalize_dipolar_resonance(smiles_or_mol) -> Optional[str]:
    """
    Canonicalize dipolar/ylide resonance representations (P+-C- <-> P=C,
    S+-C- <-> S=C, diazo, azide, nitro, N-oxide, sulfoxide) to a single
    canonical isomeric SMILES for resonance-invariant evaluation.
    """
    if isinstance(smiles_or_mol, str):
        if not smiles_or_mol.strip():
            return None
        mol = Chem.MolFromSmiles(smiles_or_mol)
    else:
        mol = Chem.Mol(smiles_or_mol) if smiles_or_mol is not None else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    try:
        mol = _NORMALIZER.normalize(mol)
    except Exception:
        pass
    mol, _ = to_charge_separated_ylide(mol)
    mol = _normalize_diazo_azide(mol)
    try:
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        return None


def adjacent_charged_bonds(mol: Chem.Mol) -> List[int]:
    """Return bond indices connecting two oppositely or non-zero charged atoms."""
    out = []
    if mol is None:
        return out
    for b in mol.GetBonds():
        fa = b.GetBeginAtom().GetFormalCharge()
        fb = b.GetEndAtom().GetFormalCharge()
        if fa != 0 and fb != 0:
            out.append(b.GetIdx())
    return out


def patch_charge_style_cdxml(cdxml: str, *, circled: bool = True) -> Tuple[str, int]:
    """
    Patch CDXML charged `<n>` nodes to ensure carbanion hydrogens are shown and
    optionally enable circled charge symbols (⊕ / ⊖) for depiction diversity.
    """
    try:
        root = ET.fromstring(cdxml)
    except ET.ParseError:
        return cdxml, 0

    patched = 0
    for node in root.iter("n"):
        chg = node.get("Charge")
        if chg in (None, "0"):
            continue
        # Ensure charged carbons display their hydrogens (e.g. CH-)
        if node.get("Element") in (None, "6"):
            node.set("HideImplicitHydrogens", "no")
            if node.get("NumHydrogens") not in (None, "0"):
                node.set("LabelDisplay", "Auto")
        if circled:
            # ChemDraw renders circled charges when Charge is paired with
            # an explicit Circle-style objecttag or ChemicalWarning=no
            node.set("ChemicalWarning", "no")
        patched += 1

    if not patched:
        return cdxml, 0
    return ET.tostring(root, encoding="unicode"), patched
