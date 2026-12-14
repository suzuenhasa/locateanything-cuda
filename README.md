> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is an exploratory GPU optimization demo, not a validated replacement for upstream reference implementations. All results should be cross-checked against upstream CPU/GPU baselines before being relied upon for any research, production, or decision-making use. I'm actively interested in validating numerical equivalence and welcome issues, benchmarks, and verification feedback!

# locateanything-cuda

A standalone, **zero-Python-at-runtime CUDA C++17** reimplementation of **[nvidia/LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B)** built from the ground up for consumer 8 GB Turing GPUs (benchmarked solo on an **NVIDIA RTX 2070 `sm_75`, 8 GB VRAM, 448 GB/s**) — achieving full feature parity with and beyond [locateanything-perf](https://github.com/suzuenhasa/locateanything-perf) without PyTorch, Transformers, `torch.compile`, or SGLang.

![locateanything-cuda RTX 2070 Benchmarks](locateanything_cuda_rtx2070.png)

## Why Rebuild from Scratch in CUDA C++17?

Stock `nvidia/LocateAnything-3B` ships as a `7.66 GB` BF16 checkpoint that **immediately OOMs on an 8 GB RTX 2070**, materializes dense $O(N^2)$ FP32 vision attention matrices in PyTorch SDPA, projects all prompt tokens through a `152,681`-wide LM head, and garbles OCR prose in stock `hybrid`/`fast` modes because 6-token Parallel Box Decoding (MTP) is never verified on text.

`locateanything-cuda` eliminates Python entirely at runtime and solves every one of those bottlenecks natively:

| Component | Stock PyTorch BF16 | `locateanything-cuda` (RTX 2070 8 GB) |
|---|---|---|
| **Runtime stack** | Python + PyTorch + Transformers + SGLang | **Single native C++17/CUDA binary** (`libjpeg`, `libpng`, `cuBLAS`) |
| **Model weight footprint** | `7.66 GB` BF16 (**OOM on 8 GB**) | **`2.47 GB`** (MoonViT FP16 + Qwen2-3B W4A16 + tied Q8_0 embed/LM-head) |
| **Cold startup / warmup** | `4.0 s` load + `178 s` `torch.compile` warmup | **`1.00 s` `mmap` load, `0.0 s` warmup** |
| **MoonViT attention** | Dense $O(N^2)$ FP32 (OOM at 10K–14K patches) | **Zero-$O(N^2)$ Q/K-Tiled Tensor Core FlashAttention** (`5.13 / 8.00 GB` at **25,600 patches**) |
| **MoonViT+`mlp1` speed & parity** | `864.7 ms` (3,060 p) / `1,507.8 ms` (4,096 p) | **`347.0 ms` (`2.49×`) / `573.5 ms` (`2.63×`)**, **`45.93 dB SNR`**, `0 NaN` |
| **Decode kernels** | `~21%` roofline in PyTorch eager | **Hybrid W4A8-`dp4a` (`377.7 GB/s`) + Marlin-style W4A16-`wmma` FP16 TC (`71.7 dB` SNR) + GQA-8:1 Shared-KV + CUDA Graphs** |
| **Whole-page clean OCR** | OOM (2070) / `19.4 s` patched (3090) / `6.1 s` SGLang (3090) | **`7.4 s` single page (`115.1 tok/s`)** · **`4.57–5.54 s` `1×4` bands** · **`3.49 s/page` (`290.1 tok/s`) at `B=8` continuous batching!** |
| **Exact speculative OCR** | Stock `hybrid`/`fast` garbles prose | **`verified-ocr`** (MTP self-draft + exact causal verify: **`4.81–4.88 / 5` = 97% acceptance**, **`2.75×` fewer forwards**, **`115.1 tok/s`**) |

## Verified RTX 2070 Benchmarks (Solo GPU)

### 1. Whole-Page Clean OCR (`page1_test.jpg` & `page2_test.png`, `max_patches=4096`)

| Mode / Configuration | GPU | Clean Text? | Regions | Decode Speed | Total Time / Page |
|---|---|---:|---:|---:|---:|
| Stock PyTorch BF16 | RTX 2070 (8 GB) | — | — | — | **OOM** |
| Patched PyTorch (`hybrid` + patch 04) | RTX 3090 (24 GB) | Yes | 28 | `31.7 tok/s` | `19.36 s` |
| PyTorch Tiled 3×3 Batched (`tile_ocr.py`) | RTX 3090 (24 GB) | Yes | — | — | `10.10 s` |
| SGLang Single-Page | RTX 3090 (24 GB) | Yes | 28 | `111 tok/s` | `6.10 s` |
| **`locateanything-cuda` Whole-Page `slow` AR** | **RTX 2070 (8 GB)** | **Yes** | **45** | **`103.4 tok/s`** (`9.69 ms/tok`) | **`7.38 s`** |
| **`locateanything-cuda` Whole-Page `verified-ocr`** | **RTX 2070 (8 GB)** | **Yes** | **32 / 45** | **`115.1 tok/s`** (`258` fwds, `4.81/5` acc) | **`7.11–7.46 s`** |
| **`locateanything-cuda` Batched `1×4` Bands (warm)** | **RTX 2070 (8 GB)** | **Yes (unbroken lines!)** | **37 / 46** | **`221.0 agg tok/s`** | **`4.57–5.54 s`** |
| **`locateanything-cuda` Batched `2×2` Tiles (warm)** | **RTX 2070 (8 GB)** | **Yes** | **57 / 85** | **`249.8 agg tok/s`** | **`5.52–5.96 s`** |
| **`locateanything-cuda` Continuous Batch (`B=8` whole pages)** | **RTX 2070 (8 GB)** | **Yes (zero tiling!)** | **32 / 46** | **`290.1 agg tok/s`** | **`3.49 s/page`** |

> **Why `--tile 1x4` horizontal bands win for single-column documents:** Splitting vertically (`2×2`) cuts every line of prose in half down the middle, inflating token count (`1,208` vs `978`) and splitting sentences. `--tile 1x4` slices a page into 4 full-width horizontal strips, decodes all 4 concurrently in one shared-weight batched CUDA Graph pass with dynamic retirement, remaps coordinates to `[0, 1000]`, and runs greedy IoU deduplication (`--iou 0.55`) — keeping every line of text 100% intact.

### 2. High-Resolution MoonViT Scaling (Zero-$O(N^2)$ FlashAttention on 8 GB RTX 2070)

All measurements include the **entire 3B LLM (`2.47 GB`) + 8K/12K KV cache already resident in VRAM**:

| Grid | Patches | Image Tokens | PyTorch FP16 SDPA | `locateanything-cuda` FP16-TC | Total Process VRAM |
|---|---:|---:|---:|---:|---:|
| `30×102` (`pointing.png`) | `3,060` | `765` | `864.7 ms` | **`347.0 ms` (`2.49×`)** | `4.25 / 8.00 GB` |
| `64×64` | `4,096` | `1,024` | `1,507.8 ms` | **`573.5 ms` (`2.63×`)** | `4.38 / 8.00 GB` |
| `100×100` | `10,000` | `2,500` | OOM / Swap | **`2,928.4 ms`** | `4.58 / 8.00 GB` |
| `128×128` | `16,384` | `4,096` | OOM | **`7,619.4 ms`** | `4.79 / 8.00 GB` |
| `160×160` (`2240×2240`) | `25,600` | `6,400` | OOM (even on 24 GB 3090!) | **`18,718.3 ms`** | **`5.13 / 8.00 GB`** |

## Architecture & Optimizations

- **`src/image_io.h`**: Native `libjpeg` + `libpng` decoding, Pillow-compatible antialiased Keys bicubic (`a = -0.5`) resizer, exact `LocateAnythingImageProcessor` `14×14` / `28`-aligned patchifier, tile cropper, and annotated PNG box/point drawer.
- **`src/bpe_tokenizer.h`**: Standalone Qwen2 byte-level BPE tokenizer (`weights/tokenizer.labin`, `3.81 MB`) verified 100% token-for-token identical against HuggingFace `AutoTokenizer`.
- **`src/moonvit_gpu.cuh`**: 27-layer `MoonViT-SO-400M` + `mlp1` projector in FP16 Turing Tensor Cores (`CUBLAS_COMPUTE_32F`), PyTorch-exact bicubic (`a = -0.75`) `64×64` positional embedding interpolation, exact 2D RoPE (`x_cis` even, `y_cis` odd), and **Q/K-tiled (`BQ=256, BK=1024`) cuBLAS Tensor Core online-softmax FlashAttention** with constant `~16 MB` attention workspace.
- **`src/qwen2_w4a16_gpu.cuh`**: 36-layer `Qwen2.5-3B-Instruct` in asymmetric group-128 INT4 (`W4A8-dp4a` L1-cached zero-smem kernels for `M = 1..12` hitting `378 GB/s`, dequant + cuBLAS FP16 Tensor Cores for causal prefill), `Q8_0` `dp4a` tied embed/LM-head (`384 GB/s`), GPU-side Top-5/softmax/argmax analyzer, Split-K FlashDecoding GQA (`16:2`) supporting single-sequence AR, exact LocateAnything 6-token MTP mask, speculative verification, and concurrent multi-tile KV slicing (`12,288`-token shared KV pool) with **CUDA Graph capture** for `M = 1..12`.
- **`src/locateanything_gpu.cu`**: Fast `mmap` weight loader, all 4 decode modes (`verified-ocr`, `hybrid`, `slow`, `fast`), vision query caching (`--queries "a|b|c"`), concurrent batched tiling (`--tile CxR` / `--tiles N`, `--overlap`, `--iou`), resident directory benchmark (`--bench <dir> --rounds N`), and resident JSONL streaming server (`--serve`).

## Quickstart

### 1. Build (`sm_75` default; override `ARCH=-arch=sm_86` for Ampere, `sm_89` for Ada, etc.)

```bash
# Requires CUDA toolkit, libjpeg-dev, libpng-dev
make
```

### 2. One-Time Weight Export (requires downloading `nvidia/LocateAnything-3B` safetensors)

```bash
python3 export_and_oracle.py
# Produces:
#   weights/tokenizer.labin              (3.81 MB)
#   weights/locateanything_w4a16.labin   (2.47 GB)
#   data/ref_moonvit.bin                 (PyTorch oracle for --verify)
```

### 3. Run Standalone (Zero Python!)

```bash
# Verify MoonViT+mlp1 SNR vs PyTorch oracle
./locateanything_gpu --verify

# Fast clean whole-page OCR using 1x4 concurrent horizontal bands + annotated PNG
./locateanything_gpu --image page.jpg --task ocr --tile 1x4 --draw-out out_ocr.png

# Whole-page OCR with exact verified speculative decoding (MTP boxes + verified-exact AR prose)
./locateanything_gpu --image page.jpg --task ocr --mode verified-ocr --json

# Object detection with multi-query vision feature caching (encodes image ONCE)
./locateanything_gpu --image photo.jpg --task detect --queries "cat|person" --mode hybrid --rep-penalty 1.05 --draw-out out.png

# Warm resident directory benchmark (0 reload, 0 warmup, 5.05 s/page with 1x4 bands!)
./locateanything_gpu --bench ./pages --rounds 2 --task ocr --tile 1x4

# Continuous multi-page batching (up to 8 concurrent whole pages, 3.49 s/page, 290 tok/s!)
./locateanything_gpu --bench ./pages --rounds 4 --batch-pages 8 --task ocr

# Resident JSONL streaming server (stdin: "<image_path>\t<task>\t<query>")
printf "page1.jpg\tocr\t\nphoto.jpg\tdetect\tcat\n" | ./locateanything_gpu --serve --tile 1x4
```

## License & Attribution

- **Engine code (`src/`, `Makefile`, scripts):** MIT License (see [LICENSE](LICENSE)).
- **Model weights (`nvidia/LocateAnything-3B`, not included):** Governed by the [NVIDIA License](https://huggingface.co/nvidia/LocateAnything-3B/blob/main/LICENSE) for **non-commercial academic and non-profit research purposes only**.
- **Upstream components:** Built for `MoonViT-SO-400M` (MIT) and `Qwen2.5-3B-Instruct` (Qwen Research License). *Models are improved using Qwen.*
