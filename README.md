# ComfyUI-ROCm-sh

Native AMD ROCm / HIP runtime optimizer for ComfyUI, tuned for **AMD Strix Halo (`gfx1151` / Radeon 8060S)** and RDNA3 / RDNA3.5 / RDNA4 (wave32) GPUs.

Compiles 20 vectorized FP16 & BF16 wave32 HIP kernels at startup via bundled `hiprtc` (from `rocm-sdk-core` — **no external `hipcc` or Triton required**), making it work out-of-the-box on **Windows ROCm** as well as Linux ROCm.

---

## Architecture

### Layer 1 — Universal Model-Agnostic Optimizations (All ComfyUI Models Automatically)
Applies automatically to **SDXL/ILXL, Anima, Qwen-Image, Flux/Flux2, Wan, SD3, LTX, Hunyuan**, and future ComfyUI models without per-model code:

1. **Universal Comfy Kitchen INT8 Attention Accelerator** (`--use-ck-attention`)
   - Input-coalesced `u16x8` HIP `BLHD → BHLD` transpose eliminates 4096-byte power-of-2 L2/DRAM set conflicts on gfx1151 (**7.91x** faster than PyTorch `.transpose(1,2).contiguous()` on `H=16, D=128`; **4.57x** on `H=24, D=128`).
   - Direct single-call `sage_int8_sdpa` fast path for `AttentionTensorContainer` inputs (avoids 2-step `prequantize + attend` overhead).
2. **Universal `comfy.ops` HIP Kernels (FP16 & BF16)**
   - Vectorized wave32 HIP implementations of `LayerNorm`, `RMSNorm`, `GroupNorm`, and exact-`erff` `GEGLU` (**2–3x** faster than PyTorch ROCm defaults on gfx1151).
3. **Universal 2D & 3D VAE Accelerator + Smart Per-Op MIOpen Safety Guard**
   - **`CausalConv3d(T=1)` → 2D `F.conv2d` fast path**: automatically accelerates image decoding on 3D VAEs (Anima, Qwen-Image, Wan, Hunyuan, LTX) by **1.4–1.58x** with MIOpen enabled.
   - **Smart per-op MIOpen workspace guard**: keeps MIOpen fast on safe 2D convolutions (`im2col < 3.2 GB`) while automatically disabling MIOpen only for oversized BF16 2D layers (preventing >4 GB `GemmFwdRest` GPU hangs on `1024×1536` BF16 SDXL VAE) and `T > 1` BF16 3D convolutions.
   - **Fused VAE Norm + SiLU**: fused `GroupNorm + SiLU` for 2D `ResnetBlock` VAEs (SDXL/SD3/Flux) and fused channel-first `RMS_norm + SiLU` for Wan / Anima / Qwen-Image 3D VAEs (**2.8–2.9x** faster).

### Layer 2 — Architecture Boosters (Cross-Op Fusions)
Optional model-family boosters layered on top of Layer 1 for cross-op fusions that require block-level knowledge without Triton/Inductor:

- **Anima / Cosmos (`MiniTrainDIT`)**:
  - Inter-block single-pass **Fused Gated-Residual + AdaLN** (SA→CA, CA→MLP, MLP→next SA, and final block MLP→`FinalLayer` AdaLN).
  - **Fused Self-Attention QKV GEMM** (auto-invalidates on LoRA, weight patches, hooks, or model offload).
  - **Fused QKV Split + Q/K RMSNorm + 3D Split-Half RoPE + Contiguous `[B, H, L, 128]` Transpose** (includes separate Q/K/V fallback so LoRA & LLLite still keep full attention speedup).
  - **Static Cross-Attention K/V Cache** across denoising steps + **Fused QNorm + Transpose**.
  - Shared `SiLU(t_emb)` across all 85 AdaLN-LoRA modulations.
  - Full compatibility guards for LoRA, `ComfyUI-Anima-Ref-Adapter`, `ComfyUI-Anima-LLLite`, and `transformer_options` patches.
- **SDXL / ILXL (`UNetModel`)**:
  - Inter-block **Fused Residual Add + LayerNorm** (FP16).
  - **Fused `(+timemb)` + GroupNorm + SiLU** for UNet ResBlocks (FP16).
  - **Static Cross-Attention K/V Cache** across denoising steps.
- **Optional HIP Graph Capture/Replay** (opt-in via env var or node toggle).

---

## Benchmarks (AMD Radeon 8060S / Strix Halo `gfx1151`, Windows ROCm)

Measured against stock ComfyUI (`v0.46.4`, PyTorch `2.13.0+rocm10.1.0`, `--use-ck-attention`, `COMFYUI_ENABLE_MIOPEN=1`):

| Model / Workload | Baseline | Universal Layer Only | Full Optimized (Eager) | + HIP Graph | PSNR vs Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Anima DiT** `1024×1024` B=1 (Turbo) | 767.92 ms | 738.71 ms *(1.04x)* | **692.25 ms** *(1.11x, -75.7 ms)* | **683.19 ms** *(1.12x, -84.7 ms)* | 57.06 dB |
| **Anima DiT** `1024×1024` B=2 (CFG) | 1541.24 ms | 1448.07 ms *(1.06x)* | **1335.27 ms** *(1.15x, -206.0 ms)* | 1334.94 ms *(1.15x)* | 57.22 dB |
| **Anima DiT** `1024×1536` B=2 (CFG) | 2519.31 ms | 2349.78 ms *(1.07x)* | **2162.91 ms** *(1.16x, -356.4 ms)* | 2172.28 ms *(1.16x)* | 57.70 dB |
| **Wan 2.1 VAE** `1024×1024` (Anima/Qwen) | 587.71 ms | **399.59 ms** *(1.47x, -188.1 ms)* | **399.59 ms** *(1.47x)* | — | 60.33 dB |
| **Wan 2.1 VAE** `1024×1536` (Anima/Qwen) | 888.69 ms | **606.07 ms** *(1.47x, -282.6 ms)* | **606.07 ms** *(1.47x)* | — | 60.30 dB |
| **ILXL / SDXL UNet** `1024×1024` B=2 | 493.51 ms | — | **466.58 ms** *(1.06x)* | **462.10 ms** *(1.07x)* | 74.40 dB |
| **SDXL BF16 VAE** `1024×1024` | 786.18 ms | — | **682.88 ms** *(1.15x)* | — | 60.93 dB |
| **SDXL BF16 VAE** `1024×1536` (`MIOPEN=1`) | *(hangs without guard)* | — | **1113.41 ms** *(safe)* | — | — |

---

## Installation

Clone into your ComfyUI `custom_nodes` directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/akamotaco/ComfyUI-ROCm-sh.git
```

Recommended ComfyUI launch flags on Strix Halo (`gfx1151`):

```bat
set COMFYUI_ENABLE_MIOPEN=1
python main.py --use-ck-attention
```

All optimizations activate automatically on ROCm RDNA3/3.5/4 GPUs — **no workflow changes required**.

---

## Configuration

### Environment Variables

| Variable | Default | Description |
| :--- | :---: | :--- |
| `COMFYUI_ROCM_OPT` | `1` | Master switch (`0` disables all hooks) |
| `COMFYUI_ROCM_UNIVERSAL_ATTN` | `1` | Universal Comfy Kitchen INT8 attention accelerator |
| `COMFYUI_ROCM_UNIVERSAL_OPS` | `1` | Universal `comfy.ops` HIP kernels (`LayerNorm`/`RMSNorm`/`GroupNorm`/`GEGLU`) |
| `COMFYUI_ROCM_UNIVERSAL_VAE` | `1` | Universal VAE accelerator + `CausalConv3d(T=1)→Conv2d` + smart MIOpen guard |
| `COMFYUI_ROCM_ARCH_SDXL` | `1` | SDXL / ILXL cross-op fusion booster |
| `COMFYUI_ROCM_ARCH_ANIMA` | `1` | Anima / Cosmos cross-op fusion booster |
| `COMFYUI_ROCM_HIP_GRAPH` | `0` | Opt-in automatic HIP Graph capture/replay (`1` to enable) |

### Optional Nodes (`ROCm/Optimization`)
- **`ROCm/HIP Universal Optimizer`** (`ROCmOptimizer`): Auto-detects SDXL/Anima and lets you toggle `fuse_norms`, `fuse_qkv`, `cache_cross_kv`, `fast_ck_attn`, and `hip_graph` per workflow.
- **`ROCm/HIP ILXL Optimizer`** (`ROCmILXLOptimizer`): Backward-compatible node for SDXL/ILXL workflows.

---

## Requirements
- AMD RDNA3 / RDNA3.5 (`gfx1151` Strix Halo) / RDNA4 GPU (wave32)
- PyTorch with ROCm (`torch.version.hip`) and `rocm_sdk` (`hiprtc` runtime DLL)
- ComfyUI with `comfy-kitchen` HIP backend (`--use-ck-attention` recommended)

## License
MIT
