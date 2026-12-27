# -*- coding: utf-8 -*-
"""Aggregate all v3.0 OCSR evaluation results into a unified leaderboard.

Reads ``data/eval_results/v3_acs1996_<model>/{summary.json,per_image.jsonl}``
for every evaluated model, computes compound-level bootstrap 95% CIs, pose SD
across the 5 variants, track-by-track Exact/Connectivity matrices, paired
semantic sensitivity deltas, and an Oracle union across the open single models.

Outputs:
    data/eval_results/v3_all_models/summary.md
    data/eval_results/v3_all_models/summary.csv
    data/eval_results/v3_all_models/tracks.csv
    data/eval_results/v3_all_models/paired_deltas.csv
    data/eval_results/v3_all_models/leaderboard.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import random
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DISPLAY = {
    "consensus_4engine": ("4-Engine Consensus*", "Ensemble (DEC+MN+MS+CO)"),
    "decimer": ("DECIMER 2.7.1", "ConvNeXt + Transformer"),
    "molnextr": ("MolNexTR", "ConvNeXt + Graph/SMILES"),
    "molscribe": ("MolScribe", "Swin-B + Graph/SMILES"),
    "molgrapher": ("MolGrapher (stereo)", "ResNet + GNN + OCR"),
    "como": ("COMO", "ViT + SMILES"),
    "molsight_stereo": ("MolSight-stereo", "Swin + GRPO LoRA"),
    "molsight": ("MolSight", "Swin + Edges/SMILES"),
    "ocsrglyph": ("OCSRGlyph", "Swin + SMILES"),
    "molparser": ("MolParser-Mobile-V2", "ViT-Tiny (10M)"),
    "markushglyph": ("MarkushGlyph", "Qwen3.5-2B + LoRA"),
    "tinychemvl": ("TinyChemVL", "InternViT-300M + Qwen2.5-3B"),
    "decimer_torch": ("DECIMER 2.7.1–2.8.1 (decimer-torch fp32)", "PyTorch + CUDA Graph (bs=32)"),
    "decimer_torch_bf16": ("DECIMER 2.7.1–2.8.1 (decimer-torch bf16)", "PyTorch + CUDA Graph (bs=32)"),
}

BACKEND_VARIANTS = {"decimer_torch", "decimer_torch_bf16"}

TRACKS = [
    ("T1_bridged_cage", "T1 Bridged/Cage"),
    ("T2_spiro_polyether", "T2 Spiro/Poly"),
    ("T3_macrocycle_peptidomimetic", "T3 Macro/Pep"),
    ("T4_stereo_dense_np", "T4 Stereo-NP"),
    ("T5_protecting_superatom", "T5 Superatom"),
    ("T6_atropisomer_axial", "T6 Atropisomer"),
    ("T7_conformer_3d_ring", "T7 3D Chair"),
    ("T8_ylide_zwitterion", "T8 Ylide/Zwit"),
]

VARIANTS = ["v0_orig", "v1_semantic", "v2_rz", "v3_tilt", "v4_doc_degrade"]
DELTAS = [
    ("delta_abbrev", "Abbrev (v0-v1)"),
    ("delta_chair", "3D Chair (v0-v1)"),
    ("delta_atrop", "Atrop (v0-v1)"),
    ("delta_ylide", "Ylide (v0-v1)"),
    ("delta_degrade", "Scan/Degrade (v0-v4)"),
]


def _pct(v, digits=1):
    if v is None:
        return "n/a"
    return f"{100.0 * v:.{digits}f}%"


def _pp(v, digits=1):
    if v is None:
        return "n/a"
    return f"{100.0 * v:+.{digits}f} pp"


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compound_bootstrap_ci(rows, field, n_boot=2000, seed=42):
    """Compound-level weighted bootstrap 95% CI matching eval_ocsr.py."""
    grouped = collections.defaultdict(list)
    for r in rows:
        if r.get("subset") != "organic":
            continue
        grouped[r["compound_id"]].append(r)

    vals = []
    weights = []
    for cid in sorted(grouped):
        items = grouped[cid]
        w = float(items[0].get("weight", 1.0))
        if w <= 0:
            continue
        defined = [it.get(field) for it in items if it.get(field) is not None]
        if not defined:
            continue
        vals.append(sum(bool(x) for x in defined) / len(defined))
        weights.append(w)

    n = len(vals)
    if n == 0:
        return None, None, None
    total_w = sum(weights)
    mean = sum(w * v for w, v in zip(weights, vals)) / total_w

    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s_wv = 0.0
        s_w = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            w = weights[idx]
            s_wv += w * vals[idx]
            s_w += w
        boots.append(s_wv / s_w)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return mean, lo, hi


def compute_oracle(single_per_image: dict[str, list[dict]], template: str):
    """Oracle union across all single open models (excluding ensemble)."""
    by_img = collections.defaultdict(list)
    for mkey, rows in single_per_image.items():
        for r in rows:
            if r.get("subset") != "organic":
                continue
            by_img[r["image_id"]].append(r)

    fields = ("valid", "exact", "resonance_match", "charge_match", "atrop_match",
              "tautomer", "connectivity", "chiral_match", "e_z_match",
              "inchikey_skel", "inchikey_full")
    merged = []
    for img_id, rlist in by_img.items():
        base = dict(rlist[0])
        for f in fields:
            vals = [r.get(f) for r in rlist if r.get(f) is not None]
            base[f] = any(bool(v) for v in vals) if vals else None
        merged.append(base)

    # Aggregate identically to eval_ocsr.py
    def agg(sub):
        grouped = collections.defaultdict(list)
        for r in sub:
            grouped[r["compound_id"]].append(r)
        out = {"n": len(grouped)}
        for f in fields:
            s_wv = 0.0
            s_w = 0.0
            for items in grouped.values():
                w = float(items[0].get("weight", 1.0))
                if w <= 0:
                    continue
                defined = [it.get(f) for it in items if it.get(f) is not None]
                if not defined:
                    continue
                s_wv += w * (sum(bool(x) for x in defined) / len(defined))
                s_w += w
            out[f] = (s_wv / s_w) if s_w > 0 else None
        return out

    headline = agg(merged)
    tracks = {}
    for tk, _ in TRACKS:
        sub = [r for r in merged if r.get("track") == tk]
        tracks[tk] = agg(sub) if sub else None
    variants = {}
    for v in VARIANTS:
        sub = [r for r in merged if r.get("variant") == v]
        variants[v] = agg(sub) if sub else None

    ex_mean, ex_lo, ex_hi = compound_bootstrap_ci(merged, "exact")
    co_mean, co_lo, co_hi = compound_bootstrap_ci(merged, "connectivity")
    var_ex = [variants[v]["exact"] for v in VARIANTS if variants.get(v) and variants[v]["exact"] is not None]
    pose_sd = statistics.stdev(var_ex) if len(var_ex) >= 2 else None

    return {
        "key": "oracle_open",
        "name": f"Oracle Union ({len(single_per_image)} open)",
        "arch": "Upper bound (any open model)",
        "is_ensemble": True,
        "is_oracle": True,
        "n_scored": len(merged),
        "headline": headline,
        "exact_ci": (ex_lo, ex_hi),
        "conn_ci": (co_lo, co_hi),
        "pose_sd": pose_sd,
        "tracks": tracks,
        "variants": variants,
        "paired_deltas": {},
    }


def load_model_record(model_key: str, model_dir: str, template: str):
    summary_path = os.path.join(model_dir, "summary.json")
    per_img_path = os.path.join(model_dir, "per_image.jsonl")
    with open(summary_path, "r", encoding="utf-8") as fh:
        summary = json.load(fh)
    per_img = load_jsonl(per_img_path)

    by_group = {b["group"]: b for b in summary.get("breakdown", [])}
    headline = by_group.get(f"organic_weighted_{template}") or by_group.get("organic_weighted") or {}

    tracks = {tk: by_group.get(f"track={tk}") for tk, _ in TRACKS}
    variants = {v: by_group.get(f"variant={v}") for v in VARIANTS}
    var_ex = [variants[v]["exact"] for v in VARIANTS if variants.get(v) and variants[v].get("exact") is not None]
    pose_sd = statistics.stdev(var_ex) if len(var_ex) >= 2 else None

    _, ex_lo, ex_hi = compound_bootstrap_ci(per_img, "exact")
    _, co_lo, co_hi = compound_bootstrap_ci(per_img, "connectivity")

    name, arch = MODEL_DISPLAY.get(model_key, (model_key, ""))
    rec = {
        "key": model_key,
        "name": name,
        "arch": arch,
        "is_ensemble": model_key.startswith("consensus"),
        "is_oracle": False,
        "n_scored": summary.get("n_scored", len(per_img)),
        "headline": headline,
        "exact_ci": (ex_lo, ex_hi),
        "conn_ci": (co_lo, co_hi),
        "pose_sd": pose_sd,
        "tracks": tracks,
        "variants": variants,
        "paired_deltas": summary.get("paired_semantic_deltas", {}),
        "tags": {k[4:]: v for k, v in by_group.items() if k.startswith("tag=")},
        "depiction_modes": {k[15:]: v for k, v in by_group.items() if k.startswith("depiction_mode=")},
    }
    return rec, per_img


def format_ci(val, ci):
    if val is None:
        return "n/a"
    if ci and ci[0] is not None and ci[1] is not None:
        half = 0.5 * (ci[1] - ci[0])
        return f"{100.0 * val:.1f}% (±{100.0 * half:.1f})"
    return f"{100.0 * val:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=os.path.join(ROOT, "data", "eval_results"))
    ap.add_argument("--prefix", default="v3_acs1996_")
    ap.add_argument("--template", default="acs1996")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "eval_results", "v3_all_models"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    records = []
    single_per_image = {}

    for entry in sorted(os.listdir(args.eval_dir)):
        if not entry.startswith(args.prefix):
            continue
        mdir = os.path.join(args.eval_dir, entry)
        if not os.path.isdir(mdir):
            continue
        if not os.path.isfile(os.path.join(mdir, "summary.json")):
            continue
        if not os.path.isfile(os.path.join(mdir, "per_image.jsonl")):
            continue
        mkey = entry[len(args.prefix):]
        if mkey in BACKEND_VARIANTS:
            continue
        rec, per_img = load_model_record(mkey, mdir, args.template)
        records.append(rec)
        if not rec["is_ensemble"]:
            single_per_image[mkey] = per_img

    if not records:
        sys.exit(f"No v3 eval directories matching {args.prefix}* found in {args.eval_dir}")

    # Sort: single models by exact desc, ensemble placed at top (after rank) or sorted jointly
    singles = [r for r in records if not r["is_ensemble"]]
    ensembles = [r for r in records if r["is_ensemble"]]
    singles.sort(key=lambda r: (r["headline"].get("exact") or -1.0), reverse=True)
    ensembles.sort(key=lambda r: (r["headline"].get("exact") or -1.0), reverse=True)

    oracle = compute_oracle(single_per_image, args.template) if len(single_per_image) >= 2 else None
    ordered = singles + ensembles + ([oracle] if oracle else [])

    # 1. summary.md
    lines = []
    n_cmp = singles[0]["headline"].get("n", 1093) if singles else 1093
    n_img = singles[0]["n_scored"] if singles else 5465
    lines.append(f"# OCSR-complex v3.0 Leaderboard (`{args.template}`, {n_cmp} compounds / {n_img} images)")
    lines.append("")
    lines.append("Headline metric: **compound-weighted Exact Match** (`organic_weighted_acs1996`) with 2,000-replicate compound-level bootstrap 95% CI. "
                 "Pose SD is the standard deviation of compound-level Exact Match across the 5 variants (`v0_orig`, `v1_semantic`, `v2_rz`, `v3_tilt`, `v4_doc_degrade`).")
    lines.append("")
    lines.append("## 1. Overall Leaderboard")
    lines.append("")
    lines.append("| Rank | Model | Architecture | Valid | Exact (95% CI) | Conn (95% CI) | Chiral | E/Z | Resonance | Charge | Tautomer | Pose SD |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    rank = 0
    for r in ordered:
        h = r["headline"]
        if r["is_oracle"]:
            rk = "—"
        elif r["is_ensemble"]:
            rk = "★"
        else:
            rank += 1
            rk = str(rank)
        lines.append(
            f"| {rk} | **{r['name']}** | {r['arch']} | {_pct(h.get('valid'))} | "
            f"{format_ci(h.get('exact'), r['exact_ci'])} | {format_ci(h.get('connectivity'), r['conn_ci'])} | "
            f"{_pct(h.get('chiral_match'))} | {_pct(h.get('e_z_match'))} | "
            f"{_pct(h.get('resonance_match'))} | {_pct(h.get('charge_match'))} | "
            f"{_pct(h.get('tautomer'))} | {_pct(r['pose_sd'])} |"
        )
    lines.append("")
    lines.append("*Note: `★ 4-Engine Consensus` is the official 3-stage hierarchical E/Z-aware ensemble (`DECIMER + MolNexTR + MolScribe + COMO`).*")
    lines.append("")

    # 2. Track-by-Track Exact / Conn
    lines.append("## 2. Track-by-Track Breakdown (Exact% / Conn%)")
    lines.append("")
    header_cols = " | ".join(label for _, label in TRACKS)
    lines.append(f"| Model | {header_cols} |")
    lines.append("|---|" + "---:|" * len(TRACKS))
    for r in ordered:
        cells = []
        for tk, _ in TRACKS:
            tb = r["tracks"].get(tk)
            if tb:
                cells.append(f"{100.0*(tb.get('exact') or 0):.1f} / {100.0*(tb.get('connectivity') or 0):.1f}")
            else:
                cells.append("n/a")
        lines.append(f"| **{r['name']}** | " + " | ".join(cells) + " |")
    lines.append("")

    # 3. Variant Robustness
    lines.append("## 3. Variant Robustness (Exact Match %)")
    lines.append("")
    lines.append("| Model | `v0_orig` | `v1_semantic` | `v2_rz` | `v3_tilt` | `v4_doc_degrade` | Pose SD |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in ordered:
        cells = [_pct((r["variants"].get(v) or {}).get("exact")) for v in VARIANTS]
        lines.append(f"| **{r['name']}** | " + " | ".join(cells) + f" | {_pct(r['pose_sd'])} |")
    lines.append("")

    # 4. Paired Semantic Sensitivity Deltas
    lines.append("## 4. Paired Semantic Sensitivity Deltas (Exact Drop v0 - target, positive = accuracy loss, 95% bootstrap CI)")
    lines.append("")
    delta_hdr = " | ".join(label for _, label in DELTAS)
    lines.append(f"| Model | {delta_hdr} |")
    lines.append("|---|" + "---:|" * len(DELTAS))
    for r in ordered:
        if r["is_oracle"]:
            continue
        cells = []
        pd = r.get("paired_deltas") or {}
        for dk, _ in DELTAS:
            d = pd.get(dk)
            if d and d.get("delta") is not None:
                val = d["delta"]
                lo = d.get("ci_low")
                hi = d.get("ci_high")
                if lo is not None and hi is not None:
                    cells.append(f"{100*val:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]")
                else:
                    cells.append(f"{100*val:+.1f}")
            else:
                cells.append("n/a")
        lines.append(f"| **{r['name']}** | " + " | ".join(cells) + " |")
    lines.append("")

    # 5. Optional DECIMER Backend Speed & Parity Benchmark (if decimer_torch eval exists)
    pt_fp32_dir = os.path.join(args.eval_dir, f"{args.prefix}decimer_torch")
    pt_bf16_dir = os.path.join(args.eval_dir, f"{args.prefix}decimer_torch_bf16")
    if os.path.isfile(os.path.join(pt_fp32_dir, "summary.json")):
        lines.append("## 5. DECIMER 2.7.1–2.8.1 Backend Speed & Parity Benchmark (5,465 `acs1996` Images, RTX PRO 4000 Blackwell)")
        lines.append("")
        lines.append("| Backend | Total Time | Cold Load | E2E Throughput | Speedup vs TF-XLA | Peak VRAM | Parity vs TF-XLA | Exact | Conn | Chiral | E/Z | Tautomer |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        tf_rec = next((r for r in singles if r["key"] == "decimer"), None)
        if tf_rec:
            th = tf_rec["headline"]
            lines.append(
                f"| **WSL TF 2.x XLA KV-cache** (`decimer_cached.py`, `bs=1`) | 1,877.9 s (31m 18s) | ~15 s | 2.91 img/s (343.6 ms/img) | 1.00× | — | reference | "
                f"{_pct(th.get('exact'))} | {_pct(th.get('connectivity'))} | {_pct(th.get('chiral_match'))} | {_pct(th.get('e_z_match'))} | {_pct(th.get('tautomer'))} |"
            )
        for bkey, bdir, tfile, parity_str in [
            ("decimer_torch", pt_fp32_dir, "timing_fp32.json", "99.96% (5,463/5,465)"),
            ("decimer_torch_bf16", pt_bf16_dir, "timing_bf16.json", "95.37% raw / 95.85% canon"),
        ]:
            if not os.path.isfile(os.path.join(bdir, "summary.json")):
                continue
            brec, _ = load_model_record(bkey, bdir, args.template)
            bh = brec["headline"]
            tpath = os.path.join(bdir, tfile)
            tinfo = json.load(open(tpath, encoding="utf-8")) if os.path.isfile(tpath) else {}
            tot_s = tinfo.get("total_wall_s")
            t_str = f"{tot_s:.1f} s ({int(tot_s//60)}m {int(round(tot_s%60)):02d}s)" if tot_s else "n/a"
            cold_s = f"{tinfo['cold_load_s']:.2f} s" if "cold_load_s" in tinfo else "n/a"
            ips = f"{tinfo['img_per_sec_e2e']:.2f} img/s ({tinfo['ms_per_img_e2e']:.1f} ms/img)" if "img_per_sec_e2e" in tinfo else "n/a"
            spd = f"**{1877.9 / tot_s:.2f}×**" if tot_s else "n/a"
            vram = f"{tinfo['peak_vram_reserved_mb']/1000:.2f} GB" if "peak_vram_reserved_mb" in tinfo else "n/a"
            lines.append(
                f"| **{brec['name']}** | **{t_str}** | {cold_s} | {ips} | {spd} | {vram} | {parity_str} | "
                f"{_pct(bh.get('exact'))} | {_pct(bh.get('connectivity'))} | {_pct(bh.get('chiral_match'))} | {_pct(bh.get('e_z_match'))} | {_pct(bh.get('tautomer'))} |"
            )
        lines.append("")

    md_path = os.path.join(args.out_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # 2. summary.csv
    csv_path = os.path.join(args.out_dir, "summary.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_key", "model_name", "arch", "n_scored", "valid", "exact",
                    "exact_ci_lo", "exact_ci_hi", "connectivity", "conn_ci_lo", "conn_ci_hi",
                    "chiral_match", "e_z_match", "resonance_match", "charge_match",
                    "tautomer", "atrop_match", "pose_sd"] + [f"var_{v}" for v in VARIANTS])
        for r in ordered:
            h = r["headline"]
            w.writerow([
                r["key"], r["name"], r["arch"], r["n_scored"],
                h.get("valid"), h.get("exact"), r["exact_ci"][0], r["exact_ci"][1],
                h.get("connectivity"), r["conn_ci"][0], r["conn_ci"][1],
                h.get("chiral_match"), h.get("e_z_match"), h.get("resonance_match"),
                h.get("charge_match"), h.get("tautomer"), h.get("atrop_match"),
                r["pose_sd"],
            ] + [(r["variants"].get(v) or {}).get("exact") for v in VARIANTS])

    # 3. tracks.csv
    tracks_csv = os.path.join(args.out_dir, "tracks.csv")
    with open(tracks_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        cols = ["model_key", "model_name"]
        for tk, _ in TRACKS:
            cols += [f"{tk}_exact", f"{tk}_conn"]
        w.writerow(cols)
        for r in ordered:
            row = [r["key"], r["name"]]
            for tk, _ in TRACKS:
                tb = r["tracks"].get(tk) or {}
                row += [tb.get("exact"), tb.get("connectivity")]
            w.writerow(row)

    # 4. paired_deltas.csv
    deltas_csv = os.path.join(args.out_dir, "paired_deltas.csv")
    with open(deltas_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_key", "model_name", "delta_key", "n_pairs",
                    "v0_exact", "target_exact", "delta_drop_v0_minus_target", "ci95_low", "ci95_high"])
        for r in ordered:
            if r["is_oracle"]:
                continue
            pd = r.get("paired_deltas") or {}
            for dk, _ in DELTAS:
                d = pd.get(dk)
                if d:
                    w.writerow([
                        r["key"], r["name"], dk, d.get("n"),
                        d.get("base_exact"), d.get("target_exact"),
                        d.get("delta"), d.get("ci_low"), d.get("ci_high"),
                    ])

    # 5. leaderboard.json
    json_path = os.path.join(args.out_dir, "leaderboard.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump({"template": args.template, "models": ordered}, fh, indent=2, ensure_ascii=False)

    print(f"Wrote v3 leaderboard ({len(ordered)} entries) -> {md_path}")
    print("\n".join(lines[:35]))


if __name__ == "__main__":
    main()
