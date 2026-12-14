#!/usr/bin/env python3
"""
One-time exporter & PyTorch reference oracle for locateanything-cuda.
1. Packs HuggingFace Qwen2/LocateAnything tokenizer -> weights/tokenizer.labin
2. Packs MoonViT FP16 + mlp1 FP16 + Qwen2-3B W4A16 (INT4 grp-128) + Q8_0 tied embed/lm_head
   -> weights/locateanything_w4a16.labin
3. Runs official PyTorch MoonViT+mlp1 oracle on pointing.png -> data/ref_moonvit.bin
   and exports tokenizer verification test vectors -> data/ref_tokenizer.json
"""

import json
import os
import struct
import sys
import time
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

HF_DIR = "/home/suzunik/reposhit/la-upstream-prs/repos/hf-LocateAnything-3B"
WEIGHTS_DIR = "/home/suzunik/locateanything-cuda/weights"
DATA_DIR = "/home/suzunik/locateanything-cuda/data"
os.makedirs(DATA_DIR, exist_ok=True)


def export_tokenizer():
    out_path = os.path.join(WEIGHTS_DIR, "tokenizer.labin")
    print("[1/3] Exporting tokenizer ->", out_path, flush=True)
    vocab = json.load(open(os.path.join(HF_DIR, "vocab.json"), "r", encoding="utf-8"))
    tok_cfg = json.load(open(os.path.join(HF_DIR, "tokenizer_config.json"), "r", encoding="utf-8"))
    added = tok_cfg.get("added_tokens_decoder", {})

    max_id = max(max(vocab.values()), max(int(k) for k in added.keys()))
    n_vocab = max_id + 1
    id_to_tok = [""] * n_vocab
    is_special = [0] * n_vocab

    for tok, idx in vocab.items():
        id_to_tok[idx] = tok
    for k, info in added.items():
        idx = int(k)
        id_to_tok[idx] = info["content"]
        is_special[idx] = 1

    merges = []
    with open(os.path.join(HF_DIR, "merges.txt"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split(" ")
            if len(parts) == 2:
                merges.append((parts[0], parts[1]))

    with open(out_path, "wb") as f:
        f.write(b"LATOK001")
        f.write(struct.pack("<III", n_vocab, len(merges), len(added)))
        for i in range(n_vocab):
            b = id_to_tok[i].encode("utf-8")
            f.write(struct.pack("<HB", len(b), is_special[i]))
            f.write(b)
        for a, b in merges:
            ba, bb = a.encode("utf-8"), b.encode("utf-8")
            f.write(struct.pack("<HH", len(ba), len(bb)))
            f.write(ba)
            f.write(bb)

    print(f"  Tokenizer exported: vocab={n_vocab}, merges={len(merges)}, added={len(added)}, "
          f"size={os.path.getsize(out_path)/1e6:.2f} MB", flush=True)

    # Also save reference tokenizer test cases from HF AutoTokenizer
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_DIR, trust_remote_code=True)
    tests = [
        "Detect all the text in box format.",
        "Locate all the instances that matches the following description: person</c>car</c>bicycle.",
        "Locate a single instance that matches the following description: the red car on the left.",
        "Point to: the object being pointed at.",
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<image 1><img><IMG_CONTEXT><IMG_CONTEXT></img>Detect all the text in box format.<|im_end|>\n<|im_start|>assistant\n",
        "<ref>Hello, world! 2026's test.</ref><box><123><456><789><999></box><|im_end|>",
    ]
    ref_toks = []
    for s in tests:
        ids = tok.encode(s, add_special_tokens=False)
        ref_toks.append({"text": s, "ids": ids, "decoded": tok.decode(ids, skip_special_tokens=False)})
    with open(os.path.join(DATA_DIR, "ref_tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(ref_toks, f, indent=2)
    print(f"  Saved {len(tests)} tokenizer verification vectors -> data/ref_tokenizer.json", flush=True)


def quantize_w4a16_asym(w: torch.Tensor, group_size: int = 128):
    """Asymmetric INT4 group-128 quantization: w ~= q * scale + zero_min, q in [0..15].
    Returns (qweight uint32 [N, K//8], scales fp16 [N, K//128, 2])."""
    w = w.float().cuda()
    N, K = w.shape
    assert K % group_size == 0
    wg = w.view(N, K // group_size, group_size)
    w_min = wg.amin(dim=-1, keepdim=True)
    w_max = wg.amax(dim=-1, keepdim=True)
    scale = (w_max - w_min) / 15.0
    scale = torch.where(scale < 1e-8, torch.ones_like(scale), scale)
    q = torch.round((wg - w_min) / scale).clamp(0, 15).to(torch.int32)
    q = q.view(N, K // 8, 8)
    packed = torch.zeros((N, K // 8), dtype=torch.int32, device=w.device)
    for j in range(8):
        packed |= (q[:, :, j] << (4 * j))
    scales = torch.stack([scale.squeeze(-1), w_min.squeeze(-1)], dim=-1).to(torch.float16)
    return packed.cpu().numpy().view(np.uint32), scales.cpu().numpy().view(np.uint16)


def quantize_q8_0(w: torch.Tensor, group_size: int = 128):
    """Symmetric INT8 group-128 quantization: w ~= q * scale, q in [-127..127]."""
    w = w.float().cuda()
    N, K = w.shape
    assert K % group_size == 0
    wg = w.view(N, K // group_size, group_size)
    amax = wg.abs().amax(dim=-1, keepdim=True)
    scale = amax / 127.0
    scale_safe = torch.where(scale < 1e-8, torch.ones_like(scale), scale)
    q = torch.round(wg / scale_safe).clamp(-127, 127).to(torch.int8).view(N, K)
    return q.cpu().numpy(), scale.squeeze(-1).to(torch.float16).cpu().numpy().view(np.uint16)


def export_weights():
    out_path = os.path.join(WEIGHTS_DIR, "locateanything_w4a16.labin")
    print("[2/3] Exporting weights ->", out_path, flush=True)
    t0 = time.time()

    idx = json.load(open(os.path.join(HF_DIR, "model.safetensors.index.json")))["weight_map"]
    handles = {}
    for fname in set(idx.values()):
        handles[fname] = safe_open(os.path.join(WEIGHTS_DIR, fname), framework="pt", device="cpu")

    def get_t(name: str) -> torch.Tensor:
        return handles[idx[name]].get_tensor(name)

    def write_fp16(f, t: torch.Tensor):
        f.write(t.float().to(torch.float16).contiguous().numpy().tobytes())

    def write_fp32(f, t: torch.Tensor):
        f.write(t.float().contiguous().numpy().tobytes())

    def write_w4(f, name: str):
        qw, sc = quantize_w4a16_asym(get_t(name))
        f.write(qw.tobytes())
        f.write(sc.tobytes())

    with open(out_path, "wb") as f:
        f.write(b"LA3BW4A1")
        f.write(struct.pack("<II", 1, 1))  # version=1, tied=1

        # --- Section 1: MoonViT FP16 ---
        pw = get_t("vision_model.patch_embed.proj.weight").float().reshape(1152, 588)
        pw_pad = torch.zeros((1152, 592), dtype=torch.float16)
        pw_pad[:, :588] = pw.to(torch.float16)
        f.write(pw_pad.contiguous().numpy().tobytes())
        write_fp16(f, get_t("vision_model.patch_embed.proj.bias"))
        write_fp16(f, get_t("vision_model.patch_embed.pos_emb.weight"))  # [64, 64, 1152]

        for l in range(27):
            p = f"vision_model.encoder.blocks.{l}"
            write_fp32(f, get_t(f"{p}.norm0.weight"))
            write_fp32(f, get_t(f"{p}.norm0.bias"))
            write_fp16(f, get_t(f"{p}.wqkv.weight"))
            write_fp16(f, get_t(f"{p}.wqkv.bias"))
            write_fp16(f, get_t(f"{p}.wo.weight"))
            write_fp16(f, get_t(f"{p}.wo.bias"))
            write_fp32(f, get_t(f"{p}.norm1.weight"))
            write_fp32(f, get_t(f"{p}.norm1.bias"))
            write_fp16(f, get_t(f"{p}.mlp.fc0.weight"))
            write_fp16(f, get_t(f"{p}.mlp.fc0.bias"))
            write_fp16(f, get_t(f"{p}.mlp.fc1.weight"))
            write_fp16(f, get_t(f"{p}.mlp.fc1.bias"))

        write_fp32(f, get_t("vision_model.encoder.final_layernorm.weight"))
        write_fp32(f, get_t("vision_model.encoder.final_layernorm.bias"))

        # --- Section 2: mlp1 FP16 ---
        write_fp32(f, get_t("mlp1.0.weight"))
        write_fp32(f, get_t("mlp1.0.bias"))
        write_fp16(f, get_t("mlp1.1.weight"))
        write_fp16(f, get_t("mlp1.1.bias"))
        write_fp16(f, get_t("mlp1.3.weight"))
        write_fp16(f, get_t("mlp1.3.bias"))

        # --- Section 3: Qwen2 tied embed_tokens / lm_head (Q8_0) ---
        print("  Quantizing tied embed_tokens/lm_head (152681 x 2048) to Q8_0...", flush=True)
        emb = get_t("language_model.model.embed_tokens.weight")
        # Process in chunks to keep GPU VRAM < 2 GB
        eq_list, es_list = [], []
        chunk = 16384
        for s in range(0, emb.shape[0], chunk):
            q, sc = quantize_q8_0(emb[s:s + chunk])
            eq_list.append(q)
            es_list.append(sc)
        f.write(np.concatenate(eq_list, axis=0).tobytes())
        f.write(np.concatenate(es_list, axis=0).tobytes())

        # --- Section 4: Qwen2 36 Layers (W4A16 grp-128) ---
        print("  Quantizing 36 Qwen2 layers to W4A16 group-128...", flush=True)
        for l in range(36):
            p = f"language_model.model.layers.{l}"
            write_fp32(f, get_t(f"{p}.input_layernorm.weight"))
            write_w4(f, f"{p}.self_attn.q_proj.weight")
            write_fp16(f, get_t(f"{p}.self_attn.q_proj.bias"))
            write_w4(f, f"{p}.self_attn.k_proj.weight")
            write_fp16(f, get_t(f"{p}.self_attn.k_proj.bias"))
            write_w4(f, f"{p}.self_attn.v_proj.weight")
            write_fp16(f, get_t(f"{p}.self_attn.v_proj.bias"))
            write_w4(f, f"{p}.self_attn.o_proj.weight")
            write_fp32(f, get_t(f"{p}.post_attention_layernorm.weight"))
            write_w4(f, f"{p}.mlp.gate_proj.weight")
            write_w4(f, f"{p}.mlp.up_proj.weight")
            write_w4(f, f"{p}.mlp.down_proj.weight")
            if (l + 1) % 9 == 0:
                print(f"    Layer {l+1}/36 done ({time.time()-t0:.1f}s)", flush=True)

        write_fp32(f, get_t("language_model.model.norm.weight"))

    size_gb = os.path.getsize(out_path) / (1024 ** 3)
    print(f"  Exported {out_path}: {size_gb:.3f} GB in {time.time()-t0:.1f}s", flush=True)


@torch.no_grad()
def run_oracle():
    """Run exact PyTorch MoonViT + mlp1 oracle on pointing.png (FP32 & FP16 on RTX 2070!)
    AND measure PyTorch MoonViT timing + stock BF16 OOM behavior on 8 GB RTX 2070."""
    print("[3/3] Running PyTorch MoonViT + mlp1 oracle on pointing.png...", flush=True)
    sys.path.insert(0, HF_DIR)
    import importlib.util

    def load_mod(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    cfg_json = json.load(open(os.path.join(HF_DIR, "config.json")))
    ip_mod = load_mod("image_processing_locateanything", os.path.join(HF_DIR, "image_processing_locateanything.py"))
    vit_mod = load_mod("modeling_vit", os.path.join(HF_DIR, "modeling_vit.py"))
    vcfg_cls = getattr(vit_mod, "MoonViTConfig", None)
    if vcfg_cls is None:
        cfg_mod = load_mod("configuration_locateanything", os.path.join(HF_DIR, "configuration_locateanything.py"))
        vcfg_cls = getattr(cfg_mod, "MoonViTConfig")

    img_path = os.path.join(HF_DIR, "assets/pointing.png")
    img = Image.open(img_path).convert("RGB")
    proc = ip_mod.LocateAnythingImageProcessor(in_token_limit=4096)
    feats = proc(images=[img], return_tensors="pt")
    pv = feats["pixel_values"]        # [N, 3, 14, 14]
    ghw = feats["image_grid_hws"]     # [[gh, gw]]
    gh, gw = int(ghw[0][0]), int(ghw[0][1])
    print(f"  pointing.png -> grid={gh}x{gw} ({gh*gw} patches, {(gh//2)*(gw//2)} img tokens)", flush=True)

    # Build MoonViT + mlp1 and load real weights
    vcfg = vcfg_cls(**cfg_json["vision_config"])
    vcfg._attn_implementation = "sdpa"
    vit = vit_mod.MoonVitPretrainedModel(vcfg)
    mlp1 = torch.nn.Sequential(
        torch.nn.LayerNorm(1152 * 4),
        torch.nn.Linear(1152 * 4, 2048),
        torch.nn.GELU(),
        torch.nn.Linear(2048, 2048),
    )

    idx = json.load(open(os.path.join(HF_DIR, "model.safetensors.index.json")))["weight_map"]
    handles = {fn: safe_open(os.path.join(WEIGHTS_DIR, fn), framework="pt", device="cpu") for fn in set(idx.values())}
    vit_sd, mlp_sd = {}, {}
    for k, fn in idx.items():
        if k.startswith("vision_model."):
            vit_sd[k[len("vision_model."):]] = handles[fn].get_tensor(k)
        elif k.startswith("mlp1."):
            mlp_sd[k[len("mlp1."):]] = handles[fn].get_tensor(k)
    vit.load_state_dict(vit_sd, strict=True)
    mlp1.load_state_dict(mlp_sd, strict=True)

    # Run PyTorch FP16 on CUDA (and measure PyTorch SDPA speed!)
    vit = vit.cuda().half().eval()
    mlp1 = mlp1.cuda().half().eval()
    pv_cuda = pv.cuda().half()
    ghw_cuda = torch.tensor(ghw, dtype=torch.int32, device="cuda")

    # Warmup + time PyTorch MoonViT FP16 SDPA
    for _ in range(2):
        out_list = vit(pixel_values=pv_cuda, grid_hws=ghw_cuda)
        vis_emb = mlp1(torch.cat(out_list, dim=0))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        out_list = vit(pixel_values=pv_cuda, grid_hws=ghw_cuda)
        vis_emb = mlp1(torch.cat(out_list, dim=0))
    torch.cuda.synchronize()
    pt_vit_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    print(f"  PyTorch MoonViT+mlp1 FP16 SDPA ({gh*gw} patches): {pt_vit_ms:.2f} ms, "
          f"output shape={tuple(vis_emb.shape)}, norm={vis_emb.float().norm().item():.3f}", flush=True)

    # Save exact patches + PyTorch mlp1 reference output -> data/ref_moonvit.bin
    ref_path = os.path.join(DATA_DIR, "ref_moonvit.bin")
    with open(ref_path, "wb") as f:
        f.write(struct.pack("<iii", gh, gw, vis_emb.shape[0]))
        f.write(pv.float().contiguous().numpy().tobytes())
        f.write(vis_emb.float().cpu().contiguous().numpy().tobytes())
    print(f"  Saved MoonViT oracle -> {ref_path}", flush=True)

    # Also test PyTorch SDPA MoonViT OOM at high resolution (10000 & 16384 patches) on 8 GB RTX 2070!
    for np_test, g_test in [(4096, (64, 64)), (10000, (100, 100)), (16384, (128, 128))]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            dummy = torch.randn(np_test, 3, 14, 14, device="cuda", dtype=torch.float16)
            ghw_t = torch.tensor([g_test], dtype=torch.int32, device="cuda")
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            o = vit(pixel_values=dummy, grid_hws=ghw_t)
            _ = mlp1(torch.cat(o, dim=0))
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t1) * 1000.0
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"  PyTorch MoonViT SDPA {g_test[0]}x{g_test[1]} ({np_test} patches): {ms:.1f} ms, peak={peak_gb:.2f} GB", flush=True)
            del dummy, o
        except torch.cuda.OutOfMemoryError:
            print(f"  PyTorch MoonViT SDPA {g_test[0]}x{g_test[1]} ({np_test} patches): OOM on 8 GB RTX 2070!", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    if "--oracle-only" not in sys.argv:
        export_tokenizer()
        export_weights()
    run_oracle()
