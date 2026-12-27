# -*- coding: utf-8 -*-
"""
Run decimer-torch (pure PyTorch + CUDA Graph DECIMER 2.7.1–2.8.1, zero TF)
over an OCSR-complex benchmark manifest.

    python tools/predict_decimer_torch.py \
        --manifest benchmark_v3/manifest_all.jsonl \
        --images-root benchmark_v3 \
        --template acs1996 \
        --batch-size 32 \
        --dtype fp32 \
        --out predictions/v3_acs1996/decimer_torch.jsonl

Features:
- Uses CUDA Graph KV-cache decoding (`use_cuda_graph=True`) with exact TF
  parity in `fp32` (`allow_tf32=False` set inside `decimer_torch`).
- Overlaps CPU image preprocessing of the next batch via a thread pool while
  the GPU decodes the current batch.
- Resumable: image IDs already in `--out` are skipped.
- Records cold-load, inference, total wall-clock runtime, throughput, and peak
  VRAM into `--stats-out` (optional JSON) for reproducible timing comparisons.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECIMER_TORCH_SRC = os.environ.get("DECIMER_TORCH_SRC", r"D:\AI_Tools\decimer-torch\src")
if DECIMER_TORCH_SRC and os.path.isdir(DECIMER_TORCH_SRC) and DECIMER_TORCH_SRC not in sys.path:
    sys.path.insert(0, DECIMER_TORCH_SRC)

DEFAULT_MANIFEST = os.path.join(ROOT, "benchmark_v3", "manifest_all.jsonl")


def load_manifest(path, args):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if args.template and row["template"] not in args.template.split(","):
                continue
            if args.variant and row["variant"] not in args.variant.split(","):
                continue
            if args.subset != "all" and row["subset"] != args.subset:
                continue
            if args.ids and row["compound_id"] not in args.ids.split(","):
                continue
            rows.append(row)
    return rows


def image_path(images_root, rel):
    return os.path.join(images_root, *rel.split("/"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--images-root", default=os.path.join(ROOT, "benchmark_v3"))
    ap.add_argument("--out", default=os.path.join(ROOT, "predictions", "v3_acs1996", "decimer_torch.jsonl"))
    ap.add_argument("--stats-out", default="")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--beam-size", type=int, default=1)
    ap.add_argument("--hand-drawn", action="store_true")
    ap.add_argument("--no-cuda-graph", action="store_true")
    ap.add_argument("--workers", type=int, default=8,
                    help="CPU threads for prefetching & preprocessing the next batch")
    ap.add_argument("--weights", default="", help="Optional explicit .safetensors weights path")
    ap.add_argument("--template", default="")
    ap.add_argument("--variant", default="")
    ap.add_argument("--subset", default="all", choices=["all", "organic", "coordination"])
    ap.add_argument("--ids", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = load_manifest(args.manifest, args)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["image_id"])
                except Exception:
                    pass
    todo = [r for r in rows if r["image_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"manifest rows {len(rows)}, already done {len(done)}, to run {len(todo)}", flush=True)
    if not todo:
        print("nothing to do")
        return

    import torch
    import decimer_torch
    from decimer_torch.preprocess import preprocess_image

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    print(f"decimer_torch {decimer_torch.__version__} | torch {torch.__version__} | "
          f"device={device} ({gpu_name}) | dtype={args.dtype} | bs={args.batch_size} | "
          f"cuda_graph={not args.no_cuda_graph} | beam={args.beam_size}", flush=True)

    t_wall0 = time.perf_counter()
    t_load0 = time.perf_counter()
    model = decimer_torch.load_model(
        hand_drawn=args.hand_drawn,
        device=device,
        dtype=args.dtype,
        weights_path=(args.weights or None),
        auto_download=False,
    )
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    cold_load_s = time.perf_counter() - t_load0
    print(f"cold load: {cold_load_s:.2f}s", flush=True)

    chunks = [todo[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]

    def prep_chunk(chunk, img_pool):
        paths = [image_path(args.images_root, r["image_path"]) for r in chunk]
        return torch.stack(list(img_pool.map(preprocess_image, paths)), dim=0)

    use_cg = not args.no_cuda_graph
    n_done = 0
    infer_s = 0.0
    t_loop0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=1) as prefetch_pool, \
            ThreadPoolExecutor(max_workers=max(1, args.workers)) as img_pool, \
            open(args.out, "a", encoding="utf-8") as out:
        # Submit first batch, then prefetch one batch ahead while GPU runs
        pending = prefetch_pool.submit(prep_chunk, chunks[0], img_pool)
        for idx, chunk in enumerate(chunks):
            batch_tensor = pending.result()
            if idx + 1 < len(chunks):
                pending = prefetch_pool.submit(prep_chunk, chunks[idx + 1], img_pool)

            t_inf0 = time.perf_counter()
            if args.beam_size > 1:
                beams_batch = model.generate_beam(batch_tensor, beam_size=args.beam_size)
                toks_batch = [b[0][0] for b in beams_batch]
            else:
                toks_batch, _ = model.generate(
                    batch_tensor, use_cache=True, use_cuda_graph=use_cg
                )
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            infer_s += time.perf_counter() - t_inf0

            for row, toks in zip(chunk, toks_batch):
                smi = model.tokenizer.detokenize(toks)
                out.write(json.dumps({
                    "image_id": row["image_id"],
                    "image_path": row["image_path"],
                    "prediction": smi,
                }, ensure_ascii=False) + "\n")
            out.flush()

            n_done += len(chunk)
            if (idx + 1) % 10 == 0 or n_done == len(todo):
                el = time.perf_counter() - t_loop0
                print(f"[{n_done}/{len(todo)}] {el:.1f}s  {el / n_done:.3f}s/img  "
                      f"({n_done / max(el, 1e-6):.2f} img/s)", flush=True)

    loop_s = time.perf_counter() - t_loop0
    total_wall_s = time.perf_counter() - t_wall0
    peak_alloc_mb = (torch.cuda.max_memory_allocated() / 1e6) if device.startswith("cuda") else 0.0
    peak_res_mb = (torch.cuda.max_memory_reserved() / 1e6) if device.startswith("cuda") else 0.0

    stats = {
        "backend": "decimer-torch",
        "version": decimer_torch.__version__,
        "torch": torch.__version__,
        "device": gpu_name,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "use_cuda_graph": use_cg,
        "beam_size": args.beam_size,
        "n_images": n_done,
        "cold_load_s": round(cold_load_s, 3),
        "gpu_infer_s": round(infer_s, 3),
        "loop_wall_s": round(loop_s, 3),
        "total_wall_s": round(total_wall_s, 3),
        "ms_per_img_e2e": round(1000.0 * total_wall_s / max(n_done, 1), 2),
        "img_per_sec_e2e": round(n_done / max(total_wall_s, 1e-6), 3),
        "peak_vram_alloc_mb": round(peak_alloc_mb, 1),
        "peak_vram_reserved_mb": round(peak_res_mb, 1),
    }
    print(f"done: {n_done} predictions in {total_wall_s:.2f}s "
          f"(cold_load={cold_load_s:.2f}s, gpu_infer={infer_s:.2f}s, "
          f"{stats['img_per_sec_e2e']:.2f} img/s, peak_vram={peak_res_mb:.0f}MB) -> {args.out}",
          flush=True)
    if args.stats_out:
        os.makedirs(os.path.dirname(args.stats_out) or ".", exist_ok=True)
        with open(args.stats_out, "w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=2)


if __name__ == "__main__":
    main()
