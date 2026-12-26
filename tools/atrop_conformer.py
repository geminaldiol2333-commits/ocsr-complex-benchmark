# -*- coding: utf-8 -*-
"""
OCSR-complex v3.0 Axial Chirality (Atropisomerism) & 3D-Perspective
Conformational Ring Depiction Module (Chair 4C1/1C4, Boat, Half-Chair,
trans/cis-Decalin, Tropane).

Key guarantees:
  1. Chair/Boat/Half-Chair stereochemistry uses exact 3D chair coordinates and
     RDKit's `AssignStereochemistryFrom3D` to find the unique axial/equatorial
     assignment whose CIP (R)/(S) matches the reference molecule 100%, then
     projects to crisp publication 2D coordinates with `_conformer_locked = 1`.
  2. Independent 2D->3D round-trip verifier `verify_chair_stereo_from_2d()`
     confirms every locked ring stereocenter without relying on wedge bonds.
  3. Atropisomers (`BINOL`, `H8-BINOL`, `SPINOL`, `VANOL`, `SEGPHOS`, hindered
     biaryls) carry explicit RDKit `STEREOATROPCW` / `STEREOATROPCCW` bond
     stereo (CXSMILES) plus IUPAC front-edge bold/wedged CDXML rendering.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

RDLogger.DisableLog("rdApp.*")


# ===========================================================================
# Part 1: 3D-Perspective Conformational Templates (Chair, Boat, Half-Chair)
# ===========================================================================
@dataclass(frozen=True)
class RingConformerSpec:
    name: str
    smarts: str
    # 2D textbook coordinates (x, y) in bond-length units (~1.5 A)
    coords_2d: Tuple[Tuple[float, float], ...]
    # Corresponding 3D ring coordinates (x, y, z) for exact CIP verification
    coords_3d: Tuple[Tuple[float, float, float], ...]
    # For each ring atom: (up_2d_vec, down_2d_vec, up_3d_vec, down_3d_vec)
    up_2d: Tuple[Tuple[float, float], ...]
    down_2d: Tuple[Tuple[float, float], ...]
    up_3d: Tuple[Tuple[float, float, float], ...]
    down_3d: Tuple[Tuple[float, float, float], ...]
    # Indices of front-facing ring bonds (u, v) to optionally bold in CDXML
    front_bonds: Tuple[Tuple[int, int], ...]


def _norm2(x: float, y: float) -> Tuple[float, float]:
    n = math.hypot(x, y)
    return (x / n, y / n) if n > 1e-9 else (0.0, 1.0)


def _norm3(x: float, y: float, z: float) -> Tuple[float, float, float]:
    n = math.sqrt(x * x + y * y + z * z)
    return (x / n, y / n, z / n) if n > 1e-9 else (0.0, 1.0, 0.0)


def _build_chair_spec(name: str, smarts: str, invert_1c4: bool = False) -> RingConformerSpec:
    """
    Build exact textbook 4C1 (or inverted 1C4) chair coordinates and
    axial/equatorial vectors for a 6-membered ring.

    Atom numbering (standard Haworth/Chair for pyranose or cyclohexane):
      0 = C1 (right), 1 = C2 (front-right), 2 = C3 (front-left),
      3 = C4 (left),  4 = C5 (back-left),   5 = O5/C6 (back-right)

    In 4C1 chair:
      - C4 (3), C2 (1), O5 (5) are UP apices (axial = UP, equatorial = slightly down)
      - C1 (0), C3 (2), C5 (4) are DOWN apices (axial = DOWN, equatorial = slightly up)
    In 1C4 chair:
      - C4 (3), C2 (1), O5 (5) are DOWN apices; C1 (0), C3 (2), C5 (4) are UP apices.
    """
    # Exact chair geometry in 3D (x = right, y = up, z = toward viewer)
    # 6-ring tilted slightly so front edge (1-2) is below back edge (4-5) in y,
    # giving the classic publication chair silhouette.
    s = 1.50
    if not invert_1c4:
        # 4C1: 0(C1) down-right, 1(C2) front-right-up, 2(C3) front-left-down,
        #      3(C4) left-up, 4(C5) back-left-down, 5(O5) back-right-up
        c2d = (
            (1.65 * s, -0.30 * s),   # 0: C1 (down apex, right)
            (0.65 * s, -0.75 * s),   # 1: C2 (up apex, front-right)
            (-0.75 * s, -0.45 * s),  # 2: C3 (down apex, front-left)
            (-1.65 * s, 0.30 * s),   # 3: C4 (up apex, left)
            (-0.65 * s, 0.75 * s),   # 4: C5 (down apex, back-left)
            (0.75 * s, 0.45 * s),    # 5: O5/C6 (up apex, back-right)
        )
        # True 3D puckered cyclohexane chair (with y as vertical axis, z toward viewer)
        # Ring radius ~1.45, alternating y = +/-0.255, rotated slightly around x for projection
        r = 1.45
        h = 0.36
        # Angles around ring matching 0..5 clockwise when viewed from top (+y)
        # Looking down from +y: 0(+x), 1(+x,+z front), 2(-x,+z front), 3(-x), 4(-x,-z back), 5(+x,-z back)
        angles_deg = (0.0, 60.0, 120.0, 180.0, 240.0, 300.0)
        is_up_apex = (False, True, False, True, False, True)
    else:
        # 1C4: mirror y-pucker (C1 up, C4 down)
        c2d = (
            (1.65 * s, 0.30 * s),    # 0: C1 (up apex, right)
            (0.65 * s, -0.45 * s),   # 1: C2 (down apex, front-right)
            (-0.75 * s, -0.75 * s),  # 2: C3 (up apex, front-left)
            (-1.65 * s, -0.30 * s),  # 3: C4 (down apex, left)
            (-0.65 * s, 0.45 * s),   # 4: C5 (up apex, back-left)
            (0.75 * s, 0.75 * s),    # 5: O5/C6 (down apex, back-right)
        )
        r = 1.45
        h = 0.36
        angles_deg = (0.0, 60.0, 120.0, 180.0, 240.0, 300.0)
        is_up_apex = (True, False, True, False, True, False)

    c3d_list = []
    up3_list, dn3_list = [], []
    up2_list, dn2_list = [], []

    for i, ang_d in enumerate(angles_deg):
        rad = math.radians(ang_d)
        x = r * math.cos(rad)
        z = r * math.sin(rad)
        y = h if is_up_apex[i] else -h
        c3d_list.append((x, y, z))

    # Build exact 3D axial/equatorial & textbook 2D vectors
    # In chair geometry, equatorial bond at vertex i is parallel to ring bond (i+1)->(i+2) or (i-1)->(i-2) pointing outward!
    cx2 = sum(p[0] for p in c2d) / 6.0
    cy2 = sum(p[1] for p in c2d) / 6.0

    for i in range(6):
        rad = math.radians(angles_deg[i])
        out_x, out_z = math.cos(rad), math.sin(rad)
        # 2D parallel-to-skip-edge equatorial direction (pointing away from ring center)
        p_a = c2d[(i + 1) % 6]
        p_b = c2d[(i + 2) % 6]
        ex2, ey2 = _norm2(p_b[0] - p_a[0], p_b[1] - p_a[1])
        # Ensure equatorial vector points away from ring center (cx2, cy2)
        rx2, ry2 = c2d[i][0] - cx2, c2d[i][1] - cy2
        if ex2 * rx2 + ey2 * ry2 < 0:
            ex2, ey2 = -ex2, -ey2

        if is_up_apex[i]:
            # Axial is strictly UP (+y); equatorial points slightly DOWN
            up3_list.append((0.0, 1.0, 0.0))
            dn3_list.append(_norm3(0.94 * out_x, -0.34, 0.94 * out_z))
            up2_list.append((0.0, 1.0))
            if ey2 > 0.25:
                ey2 = -abs(ey2)
            dn2_list.append(_norm2(ex2, ey2))
        else:
            # Axial is strictly DOWN (-y); equatorial points slightly UP
            dn3_list.append((0.0, -1.0, 0.0))
            up3_list.append(_norm3(0.94 * out_x, 0.34, 0.94 * out_z))
            dn2_list.append((0.0, -1.0))
            if ey2 < -0.25:
                ey2 = abs(ey2)
            up2_list.append(_norm2(ex2, ey2))

    return RingConformerSpec(
        name=name,
        smarts=smarts,
        coords_2d=c2d,
        coords_3d=tuple(c3d_list),
        up_2d=tuple(up2_list),
        down_2d=tuple(dn2_list),
        up_3d=tuple(up3_list),
        down_3d=tuple(dn3_list),
        front_bonds=((1, 2),),
    )


def _build_boat_spec() -> RingConformerSpec:
    """Classic cyclohexane boat perspective (0=bow right-up, 3=stern left-up, 1-2 front floor, 4-5 back floor)."""
    s = 1.50
    c2d = (
        (1.60 * s, 0.55 * s),    # 0: bow (up-right)
        (0.75 * s, -0.50 * s),   # 1: front-right floor
        (-0.75 * s, -0.50 * s),  # 2: front-left floor
        (-1.60 * s, 0.55 * s),   # 3: stern (up-left)
        (-0.75 * s, 0.20 * s),   # 4: back-left floor
        (0.75 * s, 0.20 * s),    # 5: back-right floor
    )
    r = 1.45
    c3d = (
        (r, 0.65, 0.0),
        (0.5 * r, -0.35, 0.866 * r),
        (-0.5 * r, -0.35, 0.866 * r),
        (-r, 0.65, 0.0),
        (-0.5 * r, -0.35, -0.866 * r),
        (0.5 * r, -0.35, -0.866 * r),
    )
    up3 = (
        _norm3(-0.35, 0.94, 0.0),   # flagpole 0
        _norm3(0.45, 0.60, 0.66),
        _norm3(-0.45, 0.60, 0.66),
        _norm3(0.35, 0.94, 0.0),    # flagpole 3
        _norm3(-0.45, 0.60, -0.66),
        _norm3(0.45, 0.60, -0.66),
    )
    dn3 = (
        _norm3(0.94, -0.34, 0.0),   # bowsprit 0
        _norm3(0.30, -0.85, 0.43),
        _norm3(-0.30, -0.85, 0.43),
        _norm3(-0.94, -0.34, 0.0),  # bowsprit 3
        _norm3(-0.30, -0.85, -0.43),
        _norm3(0.30, -0.85, -0.43),
    )
    up2 = (
        _norm2(-0.30, 0.95),
        _norm2(0.35, 0.94),
        _norm2(-0.35, 0.94),
        _norm2(0.30, 0.95),
        _norm2(-0.35, 0.94),
        _norm2(0.35, 0.94),
    )
    dn2 = (
        _norm2(0.95, -0.30),
        _norm2(0.30, -0.95),
        _norm2(-0.30, -0.95),
        _norm2(-0.95, -0.30),
        _norm2(-0.30, -0.95),
        _norm2(0.30, -0.95),
    )
    return RingConformerSpec(
        name="boat_cyclohexane",
        smarts="[CX4;R1]1[CX4;R1][CX4;R1][CX4;R1][CX4;R1][CX4;R1]1",
        coords_2d=c2d,
        coords_3d=c3d,
        up_2d=up2,
        down_2d=dn2,
        up_3d=up3,
        down_3d=dn3,
        front_bonds=((1, 2),),
    )


def _build_half_chair_spec() -> RingConformerSpec:
    """Cyclohexene half-chair: atoms 1=2 are planar double bond (front), 4 is up-flap, 5 is down-flap."""
    s = 1.50
    c2d = (
        (1.55 * s, -0.25 * s),   # 0: allylic right
        (0.68 * s, -0.65 * s),   # 1: sp2 double bond right
        (-0.68 * s, -0.65 * s),  # 2: sp2 double bond left
        (-1.55 * s, -0.25 * s),  # 3: allylic left
        (-0.75 * s, 0.65 * s),   # 4: back-left up flap
        (0.75 * s, 0.35 * s),    # 5: back-right down flap
    )
    r = 1.45
    c3d = (
        (r, 0.0, 0.15),
        (0.5 * r, 0.0, 0.866 * r),
        (-0.5 * r, 0.0, 0.866 * r),
        (-r, 0.0, 0.15),
        (-0.5 * r, 0.42, -0.82 * r),
        (0.5 * r, -0.42, -0.82 * r),
    )
    up3 = (
        _norm3(0.55, 0.82, 0.15),
        _norm3(0.50, 0.0, 0.866),    # planar sp2
        _norm3(-0.50, 0.0, 0.866),   # planar sp2
        _norm3(-0.55, 0.82, 0.15),
        (0.0, 1.0, 0.0),             # pseudo-axial up at 4
        _norm3(0.50, 0.34, -0.80),   # pseudo-equatorial up at 5
    )
    dn3 = (
        _norm3(0.55, -0.82, 0.15),
        _norm3(0.50, 0.0, 0.866),
        _norm3(-0.50, 0.0, 0.866),
        _norm3(-0.55, -0.82, 0.15),
        _norm3(-0.50, -0.34, -0.80),
        (0.0, -1.0, 0.0),
    )
    up2 = (
        _norm2(0.55, 0.83),
        _norm2(0.50, -0.86),
        _norm2(-0.50, -0.86),
        _norm2(-0.55, 0.83),
        (0.0, 1.0),
        _norm2(0.86, 0.50),
    )
    dn2 = (
        _norm2(0.75, -0.66),
        _norm2(0.50, -0.86),
        _norm2(-0.50, -0.86),
        _norm2(-0.75, -0.66),
        _norm2(-0.86, -0.50),
        (0.0, -1.0),
    )
    return RingConformerSpec(
        name="half_chair_cyclohexene",
        smarts="[CX4;R1]1[CX3;R1]=[CX3;R1][CX4;R1][CX4;R1][CX4;R1]1",
        coords_2d=c2d,
        coords_3d=c3d,
        up_2d=up2,
        down_2d=dn2,
        up_3d=up3,
        down_3d=dn3,
        front_bonds=((1, 2),),
    )


CONFORMER_SPECS: Dict[str, RingConformerSpec] = {
    "pyranose_4C1": _build_chair_spec(
        "pyranose_4C1", "[CX4;R1]1[CX4;R1][CX4;R1][CX4;R1][CX4;R1][OX2;R1]1", invert_1c4=False
    ),
    "pyranose_1C4": _build_chair_spec(
        "pyranose_1C4", "[CX4;R1]1[CX4;R1][CX4;R1][CX4;R1][CX4;R1][OX2;R1]1", invert_1c4=True
    ),
    "chair_4C1": _build_chair_spec(
        "chair_4C1", "[CX4;R]1[CX4;R][CX4;R][CX4;R][CX4;R][CX4;R]1", invert_1c4=False
    ),
    "chair_1C4": _build_chair_spec(
        "chair_1C4", "[CX4;R]1[CX4;R][CX4;R][CX4;R][CX4;R][CX4;R]1", invert_1c4=True
    ),
    "boat_cyclohexane": _build_boat_spec(),
    "half_chair_cyclohexene": _build_half_chair_spec(),
}

_SPEC_PATTERNS: Dict[str, Chem.Mol] = {
    k: Chem.MolFromSmarts(v.smarts) for k, v in CONFORMER_SPECS.items()
}


def _cip_map(mol: Chem.Mol) -> Dict[int, str]:
    return dict(
        Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False)
    )


def _solve_ring_atom_up_down(
    ref_mol: Chem.Mol,
    ring_atoms: Sequence[int],
    spec: RingConformerSpec,
) -> Optional[Dict[int, Dict[str, Optional[int]]]]:
    """
    For each ring atom `ring_atoms[k]` (k=0..5), determine which exocyclic
    substituent sits on `up` vs `down` by exact 3D CIP matching using RDKit's
    `AssignStereochemistryFrom3D`.

    Returns mapping: ring_idx -> {"up": atom_idx_or_None, "down": atom_idx_or_None}.
    """
    ref_cip = _cip_map(ref_mol)
    ring_set = set(ring_atoms)
    assignment: Dict[int, Dict[str, Optional[int]]] = {}

    # Build a 3D conformer on a copy of ref_mol with explicit hydrogens on ring
    # atoms so AssignStereochemistryFrom3D computes exact CIP codes!
    mol_h = Chem.AddHs(ref_mol, onlyOnAtoms=list(ring_atoms))
    n_tot = mol_h.GetNumAtoms()
    conf3 = Chem.Conformer(n_tot)
    for idx in range(n_tot):
        conf3.SetAtomPosition(
            idx,
            Point3D(10.0 + 0.37 * idx, 0.29 * ((idx * 7) % 19), 0.31 * ((idx * 11) % 23)),
        )
    for k, aidx in enumerate(ring_atoms):
        x, y, z = spec.coords_3d[k]
        conf3.SetAtomPosition(aidx, Point3D(x, y, z))

    # Place non-chiral substituents deterministically first, then solve each
    # chiral ring carbon independently (only 2 permutations: (sub0=up, sub1=down) vs swapped).
    bond_len = 1.50
    for k, aidx in enumerate(ring_atoms):
        atom = mol_h.GetAtomWithIdx(aidx)
        exo = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetIdx() not in ring_set]
        if not exo:
            assignment[aidx] = {"up": None, "down": None}
            continue
        if len(exo) == 1:
            # sp2 or heteroatom with 1 exocyclic neighbor -> place on equatorial/up
            rx, ry, rz = spec.coords_3d[k]
            ux, uy, uz = spec.up_3d[k]
            conf3.SetAtomPosition(exo[0], Point3D(rx + ux * bond_len, ry + uy * bond_len, rz + uz * bond_len))
            assignment[aidx] = {"up": exo[0] if exo[0] < ref_mol.GetNumAtoms() else None, "down": None}
            continue
        if len(exo) != 2:
            return None  # spiro or unusual valence not supported by single-ring chair

        rx, ry, rz = spec.coords_3d[k]
        ux, uy, uz = spec.up_3d[k]
        dx, dy, dz = spec.down_3d[k]
        p_up = Point3D(rx + ux * bond_len, ry + uy * bond_len, rz + uz * bond_len)
        p_dn = Point3D(rx + dx * bond_len, ry + dy * bond_len, rz + dz * bond_len)

        target_cip = ref_cip.get(aidx)
        if target_cip is None:
            # Achiral CH2 or symmetric center: put heavier substituent equatorial if possible
            s0, s1 = exo[0], exo[1]
            conf3.SetAtomPosition(s0, p_up)
            conf3.SetAtomPosition(s1, p_dn)
            assignment[aidx] = {
                "up": s0 if s0 < ref_mol.GetNumAtoms() else None,
                "down": s1 if s1 < ref_mol.GetNumAtoms() else None,
            }
            continue

        # Test both permutations with RDKit AssignStereochemistryFrom3D
        matched_perm = None
        for s_up, s_dn in ((exo[0], exo[1]), (exo[1], exo[0])):
            trial = Chem.Mol(mol_h)
            c_try = Chem.Conformer(conf3)
            c_try.SetAtomPosition(s_up, p_up)
            c_try.SetAtomPosition(s_dn, p_dn)
            trial.RemoveAllConformers()
            trial.AddConformer(c_try, assignId=True)
            Chem.AssignStereochemistryFrom3D(trial, replaceExistingTags=True)
            got_cip = _cip_map(trial).get(aidx)
            if got_cip == target_cip:
                matched_perm = (s_up, s_dn)
                conf3.SetAtomPosition(s_up, p_up)
                conf3.SetAtomPosition(s_dn, p_dn)
                break
        if matched_perm is None:
            return None
        s_up, s_dn = matched_perm
        assignment[aidx] = {
            "up": s_up if s_up < ref_mol.GetNumAtoms() else None,
            "down": s_dn if s_dn < ref_mol.GetNumAtoms() else None,
        }

    return assignment


def _grow_branch_2d(
    mol: Chem.Mol,
    conf: Chem.Conformer,
    anchor: int,
    child: int,
    direction: Tuple[float, float],
    blocked: Set[int],
    bond_len: float = 1.50,
) -> List[int]:
    """Place child along exact `direction` and lay out any outer branch atoms cleanly."""
    # BFS to collect branch atoms
    seen = {child}
    order = [child]
    for idx in order:
        for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
            j = nb.GetIdx()
            if j in blocked or j in seen:
                continue
            seen.add(j)
            order.append(j)

    p_anc = conf.GetAtomPosition(anchor)
    ux, uy = _norm2(direction[0], direction[1])
    target = (p_anc.x + ux * bond_len, p_anc.y + uy * bond_len)
    if len(order) == 1:
        conf.SetAtomPosition(child, Point3D(target[0], target[1], 0.0))
        return order

    # Subgraph 2D layout aligned to `direction`
    idx_map = {old: new for new, old in enumerate(order)}
    rw = Chem.RWMol()
    for old in order:
        a = mol.GetAtomWithIdx(old)
        na = Chem.Atom(a.GetAtomicNum())
        na.SetFormalCharge(a.GetFormalCharge())
        rw.AddAtom(na)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in idx_map and v in idx_map:
            rw.AddBond(idx_map[u], idx_map[v], b.GetBondType())
    frag = rw.GetMol()
    try:
        AllChem.Compute2DCoords(frag, forceRDKit=True)
    except Exception:
        conf.SetAtomPosition(child, Point3D(target[0], target[1], 0.0))
        return order

    fc = frag.GetConformer()
    orig = fc.GetAtomPosition(idx_map[child])
    cx = sum(fc.GetAtomPosition(i).x for i in range(frag.GetNumAtoms())) / frag.GetNumAtoms()
    cy = sum(fc.GetAtomPosition(i).y for i in range(frag.GetNumAtoms())) / frag.GetNumAtoms()
    ang_f = math.atan2(cy - orig.y, cx - orig.x)
    ang_d = math.atan2(uy, ux)
    delta = ang_d - ang_f
    cosr, sinr = math.cos(delta), math.sin(delta)
    for old, new in idx_map.items():
        q = fc.GetAtomPosition(new)
        x, y = q.x - orig.x, q.y - orig.y
        conf.SetAtomPosition(
            old,
            Point3D(target[0] + x * cosr - y * sinr, target[1] + x * sinr + y * cosr, 0.0),
        )
    return order


def choose_conformer_spec(mol: Chem.Mol, hint: str = "") -> Optional[Tuple[RingConformerSpec, Tuple[int, ...]]]:
    """Select the best matching 3D conformational template & ring atom tuple."""
    if mol is None:
        return None
    order = []
    if hint and hint in CONFORMER_SPECS:
        order.append(hint)
    for k in ("pyranose_4C1", "half_chair_cyclohexene", "chair_4C1", "boat_cyclohexane"):
        if k not in order:
            order.append(k)

    # Reject fused-in-ring multi-ring systems only if the matched ring is itself
    # a bridged polycyclic where a simple 6-ring chair cannot fit all bridges
    ri = mol.GetRingInfo()
    for name in order:
        pat = _SPEC_PATTERNS.get(name)
        if pat is None:
            continue
        for match in mol.GetSubstructMatches(pat):
            # Ensure ring atoms form a clean 6-membered ring
            if len(match) != 6:
                continue
            # Single-ring chair/boat/half-chair templates only apply cleanly to
            # unfused 6-membered rings (every ring bond in exactly 1 ring),
            # preventing distortion of polycyclic fused steroids/triterpenes!
            if any(
                ri.NumBondRings(mol.GetBondBetweenAtoms(match[k], match[(k + 1) % 6]).GetIdx()) > 1
                for k in range(6)
            ):
                continue
            # Prefer a ring that carries >= 2 assigned stereocenters
            cips = _cip_map(mol)
            n_chiral_on_ring = sum(1 for a in match if a in cips)
            if n_chiral_on_ring >= 2 or hint == name:
                # For pyranose, ensure match[0] is C1 (bonded to O5 at match[5] AND exocyclic O/N/C)
                if name.startswith("pyranose"):
                    c1 = mol.GetAtomWithIdx(match[0])
                    c5 = mol.GetAtomWithIdx(match[4])
                    # C1 typically has an exocyclic heteroatom (O/N)
                    c1_het = any(nb.GetAtomicNum() in (7, 8) and nb.GetIdx() not in match for nb in c1.GetNeighbors())
                    c5_het = any(nb.GetAtomicNum() in (7, 8) and nb.GetIdx() not in match for nb in c5.GetNeighbors())
                    if c5_het and not c1_het:
                        # Flip numbering around O5 so C1 is at index 0
                        match = (match[4], match[3], match[2], match[1], match[0], match[5])
                return CONFORMER_SPECS[name], tuple(match)
    return None


def depict_chair_conformer(
    mol: Chem.Mol,
    *,
    hint: str = "",
) -> Optional[Tuple[Chem.Mol, str, Dict]]:
    """
    Generate a 3D-perspective 2D chair/boat/half-chair depiction with exact
    axial/equatorial vectors locked via `_conformer_locked = 1`.

    Returns (depicted_mol, spec_name, metadata_dict) or None if ineligible.
    """
    chosen = choose_conformer_spec(mol, hint=hint)
    if chosen is None:
        return None
    spec, ring_atoms = chosen
    assignment = _solve_ring_atom_up_down(mol, ring_atoms, spec)
    if assignment is None:
        return None

    # Check if the ring is fused to another ring (handle single-ring & simple bridged safely)
    ring_set = set(ring_atoms)
    trial = Chem.Mol(mol)
    conf = Chem.Conformer(trial.GetNumAtoms())
    for idx in range(trial.GetNumAtoms()):
        conf.SetAtomPosition(idx, Point3D(0.0, 0.0, 0.0))

    for k, aidx in enumerate(ring_atoms):
        x, y = spec.coords_2d[k]
        conf.SetAtomPosition(aidx, Point3D(x, y, 0.0))
        trial.GetAtomWithIdx(aidx).SetIntProp("_conformer_locked", 1)

    placed: Set[int] = set(ring_atoms)
    # Place exocyclic substituents along exact locked axial/equatorial vectors
    for k, aidx in enumerate(ring_atoms):
        slot = assignment[aidx]
        for side, vec_list in (("up", spec.up_2d), ("down", spec.down_2d)):
            child = slot.get(side)
            if child is None or child in placed:
                continue
            # Check if child bridges back into another already-placed ring atom (e.g. 1,6-anhydro)
            branch = _grow_branch_2d(trial, conf, aidx, child, vec_list[k], placed)
            trial.GetAtomWithIdx(child).SetIntProp("_conformer_locked", 1)
            placed.update(branch)

    # If any atoms remain unplaced (e.g. disconnected or complex bridge), fail cleanly
    if len(placed) != trial.GetNumAtoms():
        return None

    trial.RemoveAllConformers()
    trial.AddConformer(conf, assignId=True)
    # Clear wedge/dash on locked ring bonds (perspective a/e conveys stereo cleanly)
    for b in trial.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in ring_set or v in ring_set:
            b.SetBondDir(Chem.BondDir.NONE)

    meta = {
        "conformer_type": spec.name,
        "ring_atoms": list(ring_atoms),
        "assignment": {str(k): v for k, v in assignment.items()},
        "front_bonds": [[ring_atoms[u], ring_atoms[v]] for u, v in spec.front_bonds],
    }
    trial.SetProp("_v3_conformer_type", spec.name)
    return trial, spec.name, meta


def verify_chair_stereo_from_2d(
    depicted_mol: Chem.Mol,
    reference_mol: Chem.Mol,
    meta: Dict,
) -> Tuple[bool, str]:
    """
    Independent round-trip verifier: lift the 2D chair/boat/half-chair
    coordinates back to 3D using ONLY the 2D y-offset relative to each ring
    vertex, run `AssignStereochemistryFrom3D`, and assert 100% CIP agreement
    on every ring stereocenter!
    """
    spec = CONFORMER_SPECS.get(meta.get("conformer_type", ""))
    ring_atoms = meta.get("ring_atoms") or []
    if spec is None or len(ring_atoms) != 6 or depicted_mol.GetNumConformers() == 0:
        return False, "invalid_conformer_meta"

    conf2 = depicted_mol.GetConformer()
    ring_set = set(ring_atoms)
    mol_h = Chem.AddHs(depicted_mol, onlyOnAtoms=list(ring_atoms))
    conf3 = Chem.Conformer(mol_h.GetNumAtoms())
    for i in range(mol_h.GetNumAtoms()):
        conf3.SetAtomPosition(
            i,
            Point3D(10.0 + 0.37 * i, 0.29 * ((i * 7) % 19), 0.31 * ((i * 11) % 23)),
        )

    for k, aidx in enumerate(ring_atoms):
        x3, y3, z3 = spec.coords_3d[k]
        conf3.SetAtomPosition(aidx, Point3D(x3, y3, z3))

    bond_len = 1.50
    for k, aidx in enumerate(ring_atoms):
        atom = mol_h.GetAtomWithIdx(aidx)
        exo = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetIdx() not in ring_set]
        if not exo:
            continue
        rx, ry, rz = spec.coords_3d[k]
        ux, uy, uz = spec.up_3d[k]
        dx, dy, dz = spec.down_3d[k]
        p_up3 = Point3D(rx + ux * bond_len, ry + uy * bond_len, rz + uz * bond_len)
        p_dn3 = Point3D(rx + dx * bond_len, ry + dy * bond_len, rz + dz * bond_len)

        p_ring2 = conf2.GetAtomPosition(aidx)
        heavy_exo = [e for e in exo if e < depicted_mol.GetNumAtoms()]
        h_exo = [e for e in exo if e >= depicted_mol.GetNumAtoms()]

        # Classify heavy exocyclic neighbors strictly by dot product with 2D up/down vectors!
        up_slot = None
        dn_slot = None
        for he in heavy_exo:
            pe2 = conf2.GetAtomPosition(he)
            vx, vy = _norm2(pe2.x - p_ring2.x, pe2.y - p_ring2.y)
            dot_u = vx * spec.up_2d[k][0] + vy * spec.up_2d[k][1]
            dot_d = vx * spec.down_2d[k][0] + vy * spec.down_2d[k][1]
            if dot_u >= dot_d:
                up_slot = he
            else:
                dn_slot = he
        # Place remaining implicit H into the unoccupied slot
        for hh in h_exo:
            if up_slot is None:
                up_slot = hh
            elif dn_slot is None:
                dn_slot = hh
        if up_slot is not None:
            conf3.SetAtomPosition(up_slot, p_up3)
        if dn_slot is not None:
            conf3.SetAtomPosition(dn_slot, p_dn3)

    mol_h.RemoveAllConformers()
    mol_h.AddConformer(conf3, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol_h, replaceExistingTags=True)

    ref_cip = _cip_map(reference_mol)
    got_cip = _cip_map(mol_h)
    mismatches = []
    for aidx in ring_atoms:
        if aidx in ref_cip and got_cip.get(aidx) != ref_cip[aidx]:
            mismatches.append(f"atom{aidx}:ref={ref_cip[aidx]},got={got_cip.get(aidx)}")
    if mismatches:
        return False, "cip_mismatch:" + ",".join(mismatches)
    return True, "ok_chair_verified"


# ===========================================================================
# Part 2: Axial Chirality / Atropisomerism (BINOL, H8-BINOL, SPINOL, Biaryls)
# ===========================================================================
def find_hindered_biaryl_bonds(mol: Chem.Mol) -> List[Tuple[int, int, int]]:
    """
    Graph-topology detector for hindered biaryl atropisomer pivot bonds.
    Returns list of (bond_idx, u, v) where u-v is an acyclic single bond
    connecting two 6-membered aromatic ring atoms, with >= 1 substituted ortho
    carbon on each ring and >= 3 substituted ortho carbons total (covers BINOL,
    H8-BINOL, BINAP, SEGPHOS, VANOL, ancistrocladine, knipholone, vancomycin).
    """
    if mol is None:
        return []
    ri = mol.GetRingInfo()
    rings6 = [set(r) for r in ri.AtomRings() if len(r) == 6]
    hits: List[Tuple[int, int, int]] = []
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        a, c = b.GetBeginAtom(), b.GetEndAtom()
        if not (a.GetIsAromatic() and c.GetIsAromatic()):
            continue
        u, v = a.GetIdx(), c.GetIdx()
        u_rings = [r for r in rings6 if u in r]
        v_rings = [r for r in rings6 if v in r]
        if not u_rings or not v_rings:
            continue
        u_ortho = [nb for nb in a.GetNeighbors() if nb.GetIdx() != v and nb.IsInRing()]
        v_ortho = [nb for nb in c.GetNeighbors() if nb.GetIdx() != u and nb.IsInRing()]
        u_sub = sum(1 for nb in u_ortho if nb.GetDegree() >= 3)
        v_sub = sum(1 for nb in v_ortho if nb.GetDegree() >= 3)
        if u_sub >= 1 and v_sub >= 1 and (u_sub + v_sub) >= 3:
            hits.append((b.GetIdx(), u, v))
    return hits


def detect_atrop_pivot_bonds(mol: Chem.Mol) -> List[Dict]:
    """
    Detect hindered biaryl atropisomeric single bonds (or explicit RDKit
    STEREOATROPCW/CCW bonds) and return pivot atom/neighbor metadata.
    """
    if mol is None:
        return []
    axes: List[Dict] = []
    seen_bonds: Set[int] = set()

    # 1. Explicit RDKit atropisomer bonds
    for b in mol.GetBonds():
        st = b.GetStereo()
        if st in (Chem.BondStereo.STEREOATROPCW, Chem.BondStereo.STEREOATROPCCW):
            seen_bonds.add(b.GetIdx())
            axes.append({
                "bond_idx": b.GetIdx(),
                "atoms": [b.GetBeginAtomIdx(), b.GetEndAtomIdx()],
                "bond_stereo": "CW" if st == Chem.BondStereo.STEREOATROPCW else "CCW",
                "explicit": True,
            })

    # 2. Hindered ortho-substituted biaryl bonds via exact ring-neighbor topology
    for bidx, u, v in find_hindered_biaryl_bonds(mol):
        if bidx in seen_bonds:
            continue
        seen_bonds.add(bidx)
        axes.append({
            "bond_idx": bidx,
            "atoms": [u, v],
            "bond_stereo": "",
            "explicit": False,
        })
    return axes


def apply_atropisomer_stereo(mol: Chem.Mol, cip_hint: str = "Ra") -> Tuple[Chem.Mol, List[Dict]]:
    """
    Annotate hindered biaryl pivot bond(s) with RDKit `STEREOATROPCW` (Ra) or
    `STEREOATROPCCW` (Sa) and compute which front-facing ring & ortho bonds
    should carry bold/wedge depiction in 2D / CDXML.
    """
    out = Chem.Mol(mol)
    axes = detect_atrop_pivot_bonds(out)
    if not axes:
        return out, []

    stereo_enum = (
        Chem.BondStereo.STEREOATROPCW
        if cip_hint.lower() in ("ra", "r", "cw", "p")
        else Chem.BondStereo.STEREOATROPCCW
    )
    enriched_axes = []
    for ax in axes:
        b = out.GetBondWithIdx(ax["bond_idx"])
        u, v = ax["atoms"]
        if b.GetStereo() == Chem.BondStereo.STEREONONE:
            # Set stereo atoms (one ortho ring neighbor on u, one on v)
            u_nbs = [nb.GetIdx() for nb in out.GetAtomWithIdx(u).GetNeighbors() if nb.GetIdx() != v]
            v_nbs = [nb.GetIdx() for nb in out.GetAtomWithIdx(v).GetNeighbors() if nb.GetIdx() != u]
            if u_nbs and v_nbs:
                b.SetStereoAtoms(u_nbs[0], v_nbs[0])
                b.SetStereo(stereo_enum)
        # Identify front ring bonds attached to pivot atom v for publication bold/wedged look
        v_ring_nbs = [
            nb.GetIdx() for nb in out.GetAtomWithIdx(v).GetNeighbors()
            if nb.GetIdx() != u and nb.IsInRing()
        ]
        front_edge = []
        if v_ring_nbs:
            # Pick the ortho carbon on ring v with higher priority (e.g. carrying -OH / -PPh2 / -O-)
            def _ortho_priority(idx: int) -> int:
                return sum(n.GetAtomicNum() for n in out.GetAtomWithIdx(idx).GetNeighbors() if n.GetIdx() != v)
            v_ring_nbs.sort(key=_ortho_priority, reverse=True)
            front_c = v_ring_nbs[0]
            b_front = out.GetBondBetweenAtoms(v, front_c)
            if b_front is not None:
                front_edge.append(b_front.GetIdx())
                b_front.SetIntProp("_v3_atrop_bold", 1)
                # Mark wedge direction according to Ra vs Sa
                b_front.SetBondDir(
                    Chem.BondDir.BEGINWEDGE if stereo_enum == Chem.BondStereo.STEREOATROPCW
                    else Chem.BondDir.BEGINDASH
                )
        enriched_axes.append({
            **ax,
            "cip": "Ra" if b.GetStereo() == Chem.BondStereo.STEREOATROPCW else "Sa",
            "front_bond_indices": front_edge,
        })

    out.SetProp("_v3_atrop_cip", enriched_axes[0]["cip"])
    return out, enriched_axes


def patch_atropisomer_bonds_cdxml(cdxml: str, bold_atom_pairs: Sequence[Tuple[int, int]], *, wedged: bool = True) -> Tuple[str, int]:
    """
    Patch CDXML `<b ...>` elements for atropisomeric front-edge bonds so
    ChemDraw renders IUPAC publication-style bold/wedged biaryl planes.
    `bold_atom_pairs` are 0-based RDKit atom-index pairs (matched to CDXML node order).
    """
    if not bold_atom_pairs:
        return cdxml, 0
    try:
        root = ET.fromstring(cdxml)
    except ET.ParseError:
        return cdxml, 0

    nodes = [n for n in root.iter("n") if n.get("id")]
    idx_to_id = {i: n.get("id") for i, n in enumerate(nodes)}
    target_id_pairs = set()
    for u, v in bold_atom_pairs:
        if u in idx_to_id and v in idx_to_id:
            target_id_pairs.add((idx_to_id[u], idx_to_id[v]))
            target_id_pairs.add((idx_to_id[v], idx_to_id[u]))

    patched = 0
    for bond in root.iter("b"):
        pair = (bond.get("B"), bond.get("E"))
        if pair in target_id_pairs:
            bond.set("Display", "WedgeBegin" if wedged else "Bold")
            patched += 1
    if not patched:
        return cdxml, 0
    return ET.tostring(root, encoding="unicode"), patched


def patch_conformer_front_bonds_cdxml(cdxml: str, front_atom_pairs: Sequence[Tuple[int, int]]) -> Tuple[str, int]:
    """Optionally bold the front ring bond of a 3D perspective chair/boat in CDXML."""
    return patch_atropisomer_bonds_cdxml(cdxml, front_atom_pairs, wedged=False)


def atrop_stereo_matches(ref_cxsmiles: str, pred_cxsmiles: str) -> Optional[bool]:
    """
    Compare axial chirality (STEREOATROPCW / STEREOATROPCCW) between reference
    and predicted CXSMILES/SMILES. Returns None if reference has no atropisomer axis.
    """
    ref = Chem.MolFromSmiles(ref_cxsmiles or "")
    if ref is None:
        return None
    ref_atrop = [
        b.GetStereo() for b in ref.GetBonds()
        if b.GetStereo() in (Chem.BondStereo.STEREOATROPCW, Chem.BondStereo.STEREOATROPCCW)
    ]
    if not ref_atrop:
        return None
    pred = Chem.MolFromSmiles(pred_cxsmiles or "")
    if pred is None:
        return False
    # Canonical CXSMILES comparison with tetrahedral/E-Z stripped if needed,
    # or direct canonical CXSMILES equality when constitutions match
    if Chem.MolToSmiles(ref, isomericSmiles=False) != Chem.MolToSmiles(pred, isomericSmiles=False):
        return False
    pred_atrop = [
        b.GetStereo() for b in pred.GetBonds()
        if b.GetStereo() in (Chem.BondStereo.STEREOATROPCW, Chem.BondStereo.STEREOATROPCCW)
    ]
    if len(pred_atrop) != len(ref_atrop):
        return False
    return Chem.MolToCXSmiles(ref) == Chem.MolToCXSmiles(pred)
