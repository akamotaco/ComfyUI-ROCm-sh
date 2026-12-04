# ComfyUI-ROCm-sh

Native AMD ROCm / HIP runtime optimizer for ComfyUI, tuned for **AMD Strix Halo (`gfx1151` / Radeon 8060S)** and RDNA3 / RDNA3.5 / RDNA4 (wave32) GPUs.

Compiles 18 vectorized FP16 & BF16 wave32 HIP kernels at startup via bundled `hiprtc` (from `rocm-sdk-core` — **no external `hipcc` or Triton required**), making it work out-of-the-box on **Windows ROCm** as well as Linux ROCm — including full compatibility with ComfyUI's **`comfy-aimdo` / DynamicVRAM (`ModelPatcherDynamic`)**.

---

## Architecture

### Layer 1 — Universal Model-Agnostic Optimizations (All ComfyUI Models Automatically)
Applies automatically to **SDXL/ILXL, Anima, Qwen-Image / Qwen-Image 2.1, Moss-Image, Flux/Flux2, Wan 2.1/2.2, SD3, LTX, Hunyuan**, and future ComfyUI models without per-model code:

1. **Universal Comfy Kitchen INT8 Attention Accelerator** (`--use-ck-attention`)
   - Input-coalesced `u16x8` HIP `BLHD → BHLD` transpose eliminates 4096-byte power-of-2 L2/DRAM set conflicts on gfx1151 (**7.91x** faster than PyTorch `.transpose(1,2).contiguous()` on `H=16, D=128`; **4.57x** on `H=24, D=128`).
   - Direct single-call `sage_int8_sdpa` fast path for `AttentionTensorContainer` inputs (avoids 2-step `prequantize + attend` overhead), plus fast `sage_int8_quantize` wrapping for masked attention.
2. **Universal `comfy.ops` HIP Kernels (FP16 & BF16, `aimdo`-aware)**
   - Vectorized wave32 HIP implementations of `LayerNorm` (`D ≤ 2048, M ≥ 1024`), head-dim `RMSNorm` (`D ∈ {64, 128}`, **3.0–6.5x** faster), `GroupNorm`, and exact-`erff` `GEGLU`, supporting both standard CUDA tensors and `comfy-aimdo` DynamicVRAM (`forward_comfy_cast_weights` / `CastBiasWeightContext`).
3. **Universal 2D & 3D VAE Accelerator + Smart Per-Op MIOpen Safety Guard**
   - **`CausalConv3d(T=1)` → 2D `F.conv2d` fast path**: automatically accelerates image decoding on 3D VAEs (Anima, Qwen-Image / 2.1, Wan 2.1/2.2, Hunyuan, LTX) by **1.27–1.58x**.
   - **Smart per-op MIOpen guard**: keeps MIOpen fast on safe 2D convolutions (`im2col < 3.2 GB`), automatically disables MIOpen only for oversized BF16 2D layers (preventing >4 GB `GemmFwdRest` GPU hangs on `1024×1536` BF16 SDXL VAE), `T > 1` BF16 3D convolutions, and `vae2_2.WanVAE` (`strip_apply` in Qwen-Image 2.1 / Wan 2.2 VAE, preventing >90s cold strip-compile stalls on `gfx1151`).
   - **Fused VAE Norm + SiLU**: fused `GroupNorm + SiLU` for 2D `ResnetBlock` VAEs (SDXL/SD3/Flux) and fused channel-first `RMS_norm + SiLU` for Wan 2.1 (`vae.ResidualBlock`) & Wan 2.2 / Qwen-Image 2.1 (`vae2_2.ResidualBlock`) VAEs (**2.8–2.9x** faster norm+act).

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

## Benchmarks (1024×1024, AMD Radeon 8060S / Strix Halo `gfx1151`, Windows ROCm)

End-to-end generation time (**Sampling + VAE Decode**, warm GPU, Euler sampler) vs stock ComfyUI (`v0.46.4`, PyTorch `2.13.0+rocm10.1.0`, `--use-ck-attention`, `COMFYUI_ENABLE_MIOPEN=1`):

| Workload (`1024×1024`) | Steps | Baseline Total (`it/s`) | Universal Only (`it/s`) | Full Optimized (`it/s`) | Speedup | PSNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Anima Base** (CFG, + Wan 2.1 VAE) | 20 | 31.43 s *(0.65 it/s)* | 29.42 s *(0.69 it/s)* | **27.34 s** *(0.74 it/s)* | **1.15x** *(-4.09 s)* | 57.2 dB |
| **Anima Turbo** (no-CFG, + Wan 2.1 VAE) | 8 | 6.77 s *(1.29 it/s)* | 6.34 s *(1.34 it/s)* | **5.97 s** *(1.43 it/s)* | **1.13x** *(-0.80 s)* | 57.1 dB |
| **ILXL / SDXL** (CFG, + SDXL BF16 VAE) | 20 | 10.73 s *(2.01 it/s)* | 10.21 s *(2.10 it/s)* | **10.18 s** *(2.11 it/s)* | **1.05x** *(-0.55 s)* | 74.4 dB |

Standalone `1024×1024` BF16 VAE decode & `ModelPatcherDynamic` (`comfy-aimdo` DynamicVRAM ON) per-step verification:

| Workload (`aimdo=True`, `1024×1024` unless noted) | Baseline | Optimized | Speedup | PSNR |
| :--- | :---: | :---: | :---: | :---: |
| **Anima Base** (`1024×1024`, CFG B=2) | `1550.4 ms/step` | **`1357.3 ms/step`** | **1.14x** *(-193 ms)* | `57.2 dB` |
| **Anima Base** (`1024×1536`, CFG B=2) | `2486.7 ms/step` | **`2164.6 ms/step`** | **1.15x** *(-322 ms)* | `57.7 dB` |
| **ILXL / SDXL** (`1024×1024`, CFG B=2) | `505.3 ms/step` | **`472.7 ms/step`** | **1.07x** *(-33 ms)* | `81.5 dB` |
| **Qwen-Image 2.1 Turbo** (`int8_convrot`, B=1) | `2244.5 ms/step` | **`2169.1 ms/step`** | **1.03x** *(**1.45x** at `2048²`)* | **`inf dB`** |
| **Qwen-Image 2.1 VAE** (`vae2_2.WanVAE`, `1024×1024`) | `1471.6 ms` | **`1155.9 ms`** | **1.27x** *(+ avoids >90s MIOpen stall)* | `57.2 dB` |
| **Wan 2.1 VAE** (Anima / Qwen-Image, `1024×1024`) | `590 ms` | **`380 ms`** | **1.55x** | `60.3 dB` |
| **SDXL BF16 VAE** (`1024×1024`) | `770 ms` | **`680 ms`** | **1.13x** | `60.9 dB` |
| **Moss-Image Turbo** (`int8_convrot`, B=1) | `1647.1 ms/step` | **`1642.1 ms/step`** | **1.00x** *(already `comfy_kitchen`-fused)* | **`inf dB`** |

> **Note on Qwen-Image 2.1 & Moss-Image (`int8_convrot`)**: Both models natively call `comfy_kitchen` fused HIP kernels (`rms_rope`, `adaln`, `linear_input_act`), so at `1024×1024` (`ds=16`, 4096 tokens) their DiTs stay bit-exact (`PSNR = inf dB`), while Qwen-Image 2.1 still benefits substantially from the **1.27x** `vae2_2.WanVAE` accelerator (+ MIOpen strip-compile stall guard) and **1.45x** high-resolution attention transpose acceleration.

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
