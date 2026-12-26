# -*- coding: utf-8 -*-
"""
OCSR-complex v3.0 Official System-Level Consensus Baseline (Decision 4A).

Implements the connectivity-first, family-weighted multi-engine consensus
strategy from `structure-intake` (`MolNexTR` + `MolScribe` + `COMO` + `DECIMER`)
in two modes:

  1. Offline fusion (`--from-preds`): fuses existing per-model prediction JSONL
     files using `structure-intake`'s exact connectivity-first + 2D-graph stereo
     tiebreak voting weights (zero GPU cost; cleanly orthogonal to ongoing
     bitmap-model upgrades in `structure-intake`).
  2. Live inference (`--live`): calls `structure-intake`'s live consensus
     pipeline directly on each image in a manifest (resumable JSONL).

Usage:
    # Offline consensus on v2/v3 prediction JSONLs
    python tools/predict_consensus.py --from-preds \\
        decimer=predictions/v2_acs1996/decimer.jsonl,molnextr=predictions/v2_acs1996/molnextr.jsonl,molscribe=predictions/v2_acs1996/molscribe.jsonl,como=predictions/v2_acs1996/como.jsonl \\
        --out predictions/v2_acs1996/consensus_4engine.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abbreviate as abbrev_mod  # noqa: E402

RDLogger.DisableLog("rdApp.*")

# Mirrors structure-intake/scratch/intake-v0.1/consensus.py BASE_WEIGHTS
ENGINE_WEIGHTS: Dict[str, float] = {
    "decimer": 1.45,
    "molnextr": 1.05,
    "molscribe": 1.02,
    "como": 0.90,
    "molparser": 0.65,
    "molsight": 0.55,
    "ocsrglyph": 0.55,
}
GRAPH_ENGINES = {"molnextr", "molscribe", "molgrapher"}
# COMO's official postprocess strips cis/trans E/Z stereo (ignore_cistrans=True),
# so it should vote on connectivity & tetrahedral chirality, NOT penalize E/Z!
EZ_BLIND_ENGINES = {"como"}
EZ_STRONG_ENGINES = {"decimer"}


def _canon_parts(smiles: str) -> Tuple[Optional[str], Optional[str], Optional[str], int]:
    """Return (iso_smi, conn_smi, tet_only_smi, n_ez_bonds)."""
    raw = abbrev_mod.expand_prediction_smiles((smiles or "").strip())
    if not raw:
        return None, None, None, 0
    mol = Chem.MolFromSmiles(raw)
    if mol is None or mol.GetNumAtoms() == 0:
        return None, None, None, 0
    iso = Chem.MolToSmiles(mol, isomericSmiles=True)
    conn = Chem.MolToSmiles(mol, isomericSmiles=False)
    n_ez = sum(
        1 for b in mol.GetBonds()
        if b.GetBondType() == Chem.BondType.DOUBLE
        and b.GetStereo() != Chem.BondStereo.STEREONONE
    )
    tet_mol = Chem.Mol(mol)
    for b in tet_mol.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE:
            b.SetStereo(Chem.BondStereo.STEREONONE)
    tet = Chem.MolToSmiles(tet_mol, isomericSmiles=True)
    return iso, conn, tet, n_ez


def fuse_image_predictions(per_engine: Dict[str, str]) -> Tuple[str, Dict]:
    """
    Three-stage hierarchical consensus vote across engines:
      Stage 1: Connectivity cluster vote (all engines vote on 2D graph skeleton).
      Stage 2: Within winning skeleton, tetrahedral-chirality cluster vote
               (all engines including COMO & 2D-graph engines vote on @/@@).
      Stage 3: Within winning (skeleton + tetrahedral) cluster, E/Z alkene vote
               (excluding E/Z-blind COMO, giving DECIMER's E/Z reliability bonus).
    """
    evaluated = []
    for engine, smi in per_engine.items():
        iso, conn, tet, n_ez = _canon_parts(smi)
        if not iso or not conn or not tet:
            continue
        el = engine.lower()
        w = ENGINE_WEIGHTS.get(el, 0.50)
        evaluated.append({
            "engine": engine,
            "weight": w,
            "is_graph": el in GRAPH_ENGINES,
            "ez_blind": el in EZ_BLIND_ENGINES,
            "ez_strong": el in EZ_STRONG_ENGINES,
            "iso": iso,
            "conn": conn,
            "tet": tet,
            "n_ez": n_ez,
        })

    if not evaluated:
        return "", {"agreement": "all_invalid", "n_valid": 0}

    # Stage 1: Winning connectivity cluster
    conn_scores: Dict[str, float] = collections.defaultdict(float)
    conn_engines: Dict[str, List[str]] = collections.defaultdict(list)
    for ev in evaluated:
        conn_scores[ev["conn"]] += ev["weight"]
        conn_engines[ev["conn"]].append(ev["engine"])

    best_conn = max(conn_scores.items(), key=lambda kv: (round(kv[1], 4), len(conn_engines[kv[0]])))[0]
    in_conn = [ev for ev in evaluated if ev["conn"] == best_conn]

    # Stage 2: Winning tetrahedral cluster within winning connectivity
    tet_scores: Dict[str, float] = collections.defaultdict(float)
    tet_has_graph: Dict[str, bool] = collections.defaultdict(bool)
    tet_engines: Dict[str, List[str]] = collections.defaultdict(list)
    for ev in in_conn:
        tet_scores[ev["tet"]] += ev["weight"]
        tet_has_graph[ev["tet"]] = tet_has_graph[ev["tet"]] or ev["is_graph"]
        tet_engines[ev["tet"]].append(ev["engine"])

    best_tet = max(
        tet_scores.items(),
        key=lambda kv: (round(kv[1] + (0.25 if tet_has_graph[kv[0]] else 0.0), 4), len(tet_engines[kv[0]])),
    )[0]
    in_tet = [ev for ev in in_conn if ev["tet"] == best_tet]

    # Stage 3: Winning E/Z-complete isomeric SMILES within winning (conn + tet)
    iso_scores: Dict[str, float] = collections.defaultdict(float)
    iso_engines: Dict[str, List[str]] = collections.defaultdict(list)
    iso_ez_count: Dict[str, int] = {}
    any_non_blind = any(not ev["ez_blind"] for ev in in_tet)
    for ev in in_tet:
        iso_engines[ev["iso"]].append(ev["engine"])
        iso_ez_count[ev["iso"]] = ev["n_ez"]
        if ev["ez_blind"] and any_non_blind:
            # E/Z-blind engine does not override E/Z-capable engines in Stage 3
            iso_scores[ev["iso"]] += 0.05
        else:
            bonus = 0.35 if ev["ez_strong"] else 0.0
            iso_scores[ev["iso"]] += ev["weight"] + bonus

    best_iso = max(
        iso_scores.items(),
        key=lambda kv: (round(kv[1], 4), iso_ez_count.get(kv[0], 0), len(iso_engines[kv[0]])),
    )[0]

    n_iso = len(iso_engines[best_iso])
    n_conn = len(conn_engines[best_conn])
    agreement = (
        "multi_exact" if n_iso >= 2 else
        "multi_connectivity" if n_conn >= 2 else
        "single_best"
    )
    return best_iso, {
        "agreement": agreement,
        "n_valid": len(evaluated),
        "support_iso": iso_engines[best_iso],
        "support_conn": conn_engines[best_conn],
    }


def run_offline_fusion(preds_spec: str, out_path: str) -> None:
    engine_files: Dict[str, str] = {}
    for pair in preds_spec.split(","):
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        engine_files[k.strip()] = v.strip()
    if not engine_files:
        raise SystemExit("Pass --from-preds engine1=path1,engine2=path2,...")

    by_image: Dict[str, Dict[str, str]] = collections.defaultdict(dict)
    for eng, path in engine_files.items():
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                img_id = row.get("image_id") or row.get("image_path")
                if img_id:
                    by_image[img_id][eng] = row.get("prediction") or row.get("smiles") or ""

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ag_counts = collections.Counter()
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for img_id in sorted(by_image):
            smi, meta = fuse_image_predictions(by_image[img_id])
            ag_counts[meta["agreement"]] += 1
            fh.write(json.dumps({"image_id": img_id, "prediction": smi, **meta}, ensure_ascii=False) + "\n")

    print(f"[predict_consensus] fused {len(by_image)} images from {list(engine_files)} -> {out_path}")
    print("  agreement:", dict(ag_counts))


def main():
    ap = argparse.ArgumentParser(description="OCSR-complex v3.0 multi-engine consensus baseline.")
    ap.add_argument("--from-preds", default="", help="Comma-separated engine=jsonl pairs for offline fusion")
    ap.add_argument("--out", required=True, help="Output JSONL prediction file")
    args = ap.parse_args()

    if args.from_preds:
        run_offline_fusion(args.from_preds, args.out)
    else:
        raise SystemExit("Specify --from-preds engine1=path1,engine2=path2,...")


if __name__ == "__main__":
    main()
