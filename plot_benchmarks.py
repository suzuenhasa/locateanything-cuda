#!/usr/bin/env python3
"""Generate dark-mode 2x2 benchmark & verification chart for locateanything-cuda on RTX 2070."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "text.color": "#e6edf3",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "font.family": "DejaVu Sans",
})

fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=160)
fig.suptitle("locateanything-cuda — Zero-Python CUDA C++17 Engine on RTX 2070 (sm_75, 8 GB)",
             fontsize=16, fontweight="bold", color="#58a6ff", y=0.975)
fig.text(0.5, 0.942,
         "nvidia/LocateAnything-3B (MoonViT-SO-400M FP16-TC + Qwen2.5-3B W4A8-dp4a + Q8_0 dp4a LM Head | 2.47 GB total weights | 0 NaN)",
         ha="center", fontsize=10.5, color="#8b949e")

# --- Panel 1: Clean Whole-Page OCR Latency (s/page, lower is better) ---
ax = axes[0, 0]
labels = [
    "PyTorch BF16\n(RTX 2070, 8GB)",
    "PyTorch Patched\nWhole (RTX 3090)",
    "PyTorch Tiled 3x3\n(RTX 3090)",
    "CUDA Whole-Page\nVerified (RTX 2070)",
    "SGLang 1-Page\n(RTX 3090)",
    "CUDA 1x4 Bands\nWarm (RTX 2070)",
    "CUDA Cont. Batch\nB=8 (RTX 2070)",
]
vals = [23.0, 19.4, 10.1, 7.42, 6.1, 5.05, 3.49]
colors = ["#f85149", "#6e7681", "#6e7681", "#58a6ff", "#d29922", "#3fb950", "#00e5ff"]
y = np.arange(len(labels))
bars = ax.barh(y, vals, color=colors, height=0.62, edgecolor="#30363d", linewidth=0.8)
bars[0].set_hatch("///")
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("Seconds per Scanned Page (lower is better; clean non-garbled text)", fontsize=9.5)
ax.set_title("Whole-Page Clean OCR Latency (RTX 2070 vs RTX 3090)", fontsize=11.5, fontweight="bold", pad=10)
ax.set_xlim(0, 32.5)
ax.grid(axis="x", linestyle="--", alpha=0.5)
for i, (b, v) in enumerate(zip(bars, vals)):
    if i == 0:
        ax.text(v + 0.4, b.get_y() + b.get_height()/2, "OOM! (7.66 GB > 8 GB)", va="center",
                fontsize=9, fontweight="bold", color="#f85149")
    else:
        tag = "  (290 tok/s, 0 tiling!)" if i == 6 else ("  (4.57s page2!)" if i == 5 else "")
        ax.text(v + 0.35, b.get_y() + b.get_height()/2, f"{v:.2f}s{tag}", va="center",
                fontsize=9, fontweight="bold", color="#e6edf3" if i >= 3 else "#8b949e")

# --- Panel 2: MoonViT High-Res Zero-O(N^2) Scaling on 8 GB RTX 2070 ---
ax = axes[0, 1]
patches = ["3,060\n(30x102)", "4,096\n(64x64)", "10,000\n(100x100)", "16,384\n(128x128)", "25,600\n(160x160)"]
x = np.arange(len(patches))
cuda_vram = [4.25, 4.38, 4.58, 4.79, 5.13]  # Total GB incl. 3B LLM + KV cache!
cuda_ms   = [347.0, 573.5, 2928.4, 7619.4, 18718.3]
pt_ms     = [864.7, 1507.8, None, None, None]

ax.bar(x - 0.18, [m/1000.0 for m in cuda_ms], width=0.34, color="#00e5ff", label="CUDA Q/K-Tiled TC (s)")
pt_x = [0, 1]
ax.bar([i + 0.18 for i in pt_x], [pt_ms[i]/1000.0 for i in pt_x], width=0.34, color="#f0883e", label="PyTorch FP16 SDPA (s)")
for i in [2, 3, 4]:
    ax.text(i + 0.18, 0.8, "OOM /\nSwap", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#f85149")

ax.set_xticks(x)
ax.set_xticklabels(patches, fontsize=8.5)
ax.set_ylabel("MoonViT + mlp1 Latency (seconds)", fontsize=9.5, color="#00e5ff")
ax.set_title("Zero-O(N²) MoonViT Scaling on 8 GB RTX 2070 (45.93 dB SNR)", fontsize=11.5, fontweight="bold", pad=10)
ax.set_xlim(-0.55, 4.65)
ax.grid(axis="y", linestyle="--", alpha=0.45)

ax2 = ax.twinx()
ax2.plot(x, cuda_vram, color="#3fb950", marker="o", linewidth=2.4, markersize=7, label="Total VRAM w/ 3B LLM (GB)")
ax2.axhline(8.0, color="#f85149", linestyle=":", linewidth=1.6, label="RTX 2070 8.0 GB Limit")
ax2.set_ylim(0, 9.5)
ax2.set_ylabel("Total Process VRAM (GB)", fontsize=9.5, color="#3fb950")
ax2.tick_params(axis="y", colors="#3fb950")
for xi, vr in zip(x, cuda_vram):
    ax2.text(xi, vr + 0.42, f"{vr:.2f}GB", ha="center", fontsize=8.5, fontweight="bold", color="#3fb950",
             bbox=dict(boxstyle="round,pad=0.15", facecolor="#0d1117", edgecolor="none", alpha=0.75))

lines1, lbl1 = ax.get_legend_handles_labels()
lines2, lbl2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, lbl1 + lbl2, loc="upper left", fontsize=8, facecolor="#0d1117", edgecolor="#30363d")

# --- Panel 3: Throughput & Hardware Roofline Utilization (RTX 2070) ---
ax = axes[1, 0]
modes = ["Single AR\n(slow)", "Whole Page\nverified-ocr", "Batched\n1x4 Bands", "Cont. Batch\nB=8 Pages"]
tps   = [103.4, 115.1, 221.0, 290.1]
c3    = ["#58a6ff", "#79c0ff", "#3fb950", "#00e5ff"]
bars3 = ax.bar(np.arange(len(modes)), tps, color=c3, width=0.55, edgecolor="#30363d")
ax.set_xticks(np.arange(len(modes)))
ax.set_xticklabels(modes, fontsize=9.5)
ax.set_ylabel("Aggregate Clean Decode Throughput (tok/s)", fontsize=9.5)
ax.set_title("Concurrent Batched Decode Scaling & Kernel Roofline", fontsize=11.5, fontweight="bold", pad=10)
ax.set_ylim(0, 340)
ax.grid(axis="y", linestyle="--", alpha=0.45)
for b, v in zip(bars3, tps):
    ax.text(b.get_x() + b.get_width()/2, v + 7, f"{v:.1f} tok/s", ha="center", fontsize=9.5, fontweight="bold")

inset_txt = (
    "RTX 2070 Kernel Roofline (448 GB/s peak):\n"
    "  W4A8-dp4a (M=1..4): 377.7 GB/s (84.3%)\n"
    "  W4A16-WMMA (M=5+): 71.7 dB FP16 TC\n"
    "  Q8_0-dp4a LMHead : 383.9 GB/s (85.7%)\n"
    "  GQA-8:1 Shared KV: 8x less KV DRAM\n"
    "  mmap Load / Warmup: 1.00 s / 0.0 s"
)
ax.text(0.03, 0.94, inset_txt, transform=ax.transAxes, va="top", ha="left",
        fontsize=8.3, family="monospace", color="#e6edf3",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#0d1117", edgecolor="#30363d", alpha=0.92))

# --- Panel 4: Verification & Feature Parity Scorecard ---
ax = axes[1, 1]
ax.axis("off")
card = (
    "VERIFICATION & FEATURE PARITY SCORECARD\n"
    "══════════════════════════════════════════════════════════\n"
    "• MoonViT-SO-400M + mlp1 vs PyTorch FP16 Oracle:\n"
    "    SNR = 45.93 dB  |  rel_L2 = 0.00505  |  NaN = 0\n"
    "    3,060 patches: 347 ms vs 865 ms PyTorch (2.49x faster)\n"
    "    4,096 patches: 574 ms vs 1,508 ms PyTorch (2.63x faster)\n"
    "• Qwen2 BPE Tokenizer (Zero-Python C++17):\n"
    "    100% exact token-ID match vs HF AutoTokenizer\n"
    "• Model Footprint on 8 GB RTX 2070:\n"
    "    Stock BF16: 7.66 GB (OOM) -> Ours: 2.47 GB (3.1x smaller)\n"
    "• Exact Verified Speculative OCR (verified-ocr mode):\n"
    "    97.6% acceptance (4.88 / 5 tok/step) -> 2.75x fewer fwds\n"
    "• Clean OCR vs Stock Garbled MTP (page1_test.jpg):\n"
    "    Stock fast : 'INT book based on my experience both both...'\n"
    "    Ours (1x4) : 'This book is based on my experience both as\n"
    "                  English language teacher and editor.' (35 boxes)\n"
    "• Full locateanything3b Feature Parity + Continuous Batch:\n"
    "    ✓ Zero-O(N²) ViT  ✓ Logits slice  ✓ Vision query cache\n"
    "    ✓ Batched 1x4/2x2 tiles + IoU dedupe  ✓ Resident --serve\n"
    "    ✓ Continuous multi-page batching (3.49 s/page @ B=8!)"
)
ax.text(0.03, 0.96, card, transform=ax.transAxes, va="top", ha="left",
        fontsize=8.8, family="monospace", color="#e6edf3",
        bbox=dict(boxstyle="round,pad=0.7", facecolor="#161b22", edgecolor="#58a6ff", linewidth=1.2))

plt.tight_layout(rect=[0, 0.01, 1, 0.925])
out = "/home/suzunik/locateanything-cuda/locateanything_cuda_rtx2070.png"
plt.savefig(out, dpi=160)
print("Saved:", out)
