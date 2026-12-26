# -*- coding: utf-8 -*-
"""
Run TinyChemVL (InternViT + Qwen2.5-3B) over the OCSR-complex benchmark and
write one prediction per image.

Run with the interpreter that has torch + transformers:

    python tools/predict_tinychemvl.py --batch-size 16

Two quirks of this checkpoint are handled explicitly:

1. The prompt MUST contain the ``<image>`` placeholder.  The published example
   prompts omit it, in which case no image tokens are spliced in and the model
   either errors out or answers from text alone.
2. ``modeling_internvl_chat.chat()`` divides ``num_image_token`` by 16 *in place*,
   so only the first call after loading works.  ``batch_chat`` does not do that
   division, so the token-per-tile value (config ``num_image_token`` // 16) is
   set explicitly before each batch.  The model is deterministic (greedy).

Output is JSONL; the raw text response is kept next to the extracted SMILES.
The run is resumable.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MANIFEST = os.path.join(ROOT, "benchmark", "manifest_all.jsonl")
SKILL_SCRIPTS = r"C:\Users\ycc\.agents\skills\tinychemvl\scripts"
DEFAULT_MODEL_DIR = os.environ.get("TINYCHEMVL_MODEL_DIR", r"D:\AI_Tools\models\TinyChemVL")

PROMPT = ("<image>\nIdentify the molecule in the image and output its SMILES "
          "representation. Answer with the SMILES string only, no explanation.")

# a SMILES candidate: run of SMILES-legal characters, must contain a bracket or
# ring-closure/atom to avoid swallowing ordinary English words
_SMILES_RUN = re.compile(r"[A-Za-z0-9@+\-\[\]\(\)=#$%\\/\.\*:]{5,}")


def extract_smiles(text):
    """Pull a SMILES string out of a possibly chatty model response."""
    if not text:
        return ""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    cands = []
    fenced = re.findall(r"```(?:smiles)?\s*([^`]+)```", text, flags=re.I)
    cands += [f.strip() for f in fenced]
    for m in _SMILES_RUN.finditer(text):
        cands.append(m.group(0).strip())
    # also try the whole response
    cands.append(text.strip())

    for c in cands:
        c = c.strip().strip(".,;:").replace(" ", "")
        if not c:
            continue
        # drop a trailing prose fragment glued to the SMILES
        for cut in range(len(c), 4, -1):
            head = c[:cut]
            if head.count("(") != head.count(")"):
                continue
            if head.count("[") != head.count("]"):
                continue
            if Chem.MolFromSmiles(head) is not None:
                return head
    return ""


def load_manifest(path, args):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if args.template and r["template"] not in args.template.split(","):
                continue
            if args.variant and r["variant"] not in args.variant.split(","):
                continue
            if args.subset != "all" and r["subset"] != args.subset:
                continue
            if args.ids and r["compound_id"] not in args.ids.split(","):
                continue
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--out", default=os.path.join(ROOT, "predictions", "tinychemvl.jsonl"))
    ap.add_argument("--images-root", default=os.path.join(ROOT, "benchmark"))
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--template", default="")
    ap.add_argument("--variant", default="")
    ap.add_argument("--subset", default="all", choices=["all", "organic", "coordination"])
    ap.add_argument("--ids", default="")
    args = ap.parse_args()

    sys.path.insert(0, SKILL_SCRIPTS)
    import torch
    from transformers import AutoModel, AutoTokenizer, PreTrainedModel
    from internvl_utils import load_image_and_preprocess

    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        PreTrainedModel.all_tied_weights_keys = {}

    rows = load_manifest(args.manifest, args)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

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
    print(f"manifest rows {len(rows)}, already done {len(done)}, to run {len(todo)}",
          flush=True)
    if not todo:
        print("nothing to do")
        return

    print(f"[tinychemvl] Loading model from: {args.model_dir} (bfloat16 -> cuda)", flush=True)
    model = AutoModel.from_pretrained(
        args.model_dir, trust_remote_code=True, dtype=torch.bfloat16
    ).to("cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    tokens_per_tile = model.num_image_token // 16   # see module docstring
    print(f"tokens per tile: {tokens_per_tile}", flush=True)

    t0 = time.time()
    n = 0
    with open(args.out, "a", encoding="utf-8") as out:
        for i in range(0, len(todo), args.batch_size):
            chunk = todo[i:i + args.batch_size]
            paths = [os.path.join(args.images_root, *r["image_path"].split("/"))
                     for r in chunk]
            raw = [""] * len(chunk)
            try:
                pvs, npl = [], []
                for p in paths:
                    px, npt = load_image_and_preprocess(p)
                    pvs.append(px)
                    npl.append(npt)
                pv = torch.cat(pvs, 0).to(device=model.device, dtype=model.dtype)
                model.num_image_token = tokens_per_tile     # undo in-place mutation
                with torch.inference_mode():
                    raw = model.batch_chat(
                        tokenizer=tokenizer, pixel_values=pv,
                        questions=[PROMPT] * len(chunk),
                        generation_config={"max_new_tokens": args.max_new_tokens,
                                           "do_sample": False},
                        num_patches_list=npl)
                del pv, pvs
                if (i // args.batch_size) % 4 == 0:
                    torch.cuda.empty_cache()
            except Exception as exc:
                print(f"  batch {i//args.batch_size} ERROR {exc!r}"[:200], flush=True)
            for r, txt in zip(chunk, raw):
                txt = (txt or "").strip()
                out.write(json.dumps({"image_id": r["image_id"],
                                      "image_path": r["image_path"],
                                      "prediction": extract_smiles(txt),
                                      "raw": txt},
                                     ensure_ascii=False) + "\n")
            out.flush()
            n += len(chunk)
            el = time.time() - t0
            print(f"[{n}/{len(todo)}] {el:.0f}s  {el/max(n,1):.2f}s/img", flush=True)

    print(f"done: {n} predictions in {time.time()-t0:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
