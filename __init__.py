"""
ComfyUI-ROCm-Opt: Unified Universal & Architecture-Aware ROCm/HIP Optimizer for AMD RDNA3/3.5/4.

Layer 1 — 100% Model-Agnostic Universal Optimizations (ALL ComfyUI models automatically):
  - Universal Comfy Kitchen INT8 Attention accelerator (7.9x faster BLHD->BHLD HIP transpose
    eliminating power-of-2 L2/DRAM thrashing + single-call sage_int8_sdpa)
  - Universal comfy.ops HIP kernels (FP16 & BF16 LayerNorm, RMSNorm, GroupNorm, exact GEGLU)
  - Universal 2D & 3D VAE accelerator:
      * CausalConv3d(T=1) -> 2D F.conv2d fast path with MIOpen (1.4-1.58x faster for Anima,
        Qwen-Image, Wan, Hunyuan, LTX image decoding)
      * Smart per-op MIOpen workspace guard (<3.2GB stays on MIOpen; prevents >4GB BF16 hangs
        and 3D BF16 MIOpen errors)
      * Fused GroupNorm+SiLU (2D VAEs) & Fused channel-first RMS_norm+SiLU (Wan/Anima/Qwen VAEs)

Layer 2 — Optional Architecture Boosters (cross-op fusions):
  - SDXL / ILXL (UNetModel): Inter-block Add+LayerNorm, ResBlock +emb+GN+SiLU, Cross-Attn KV cache
  - Anima / Cosmos (MiniTrainDIT): Inter-block Gated-Res+AdaLN, Fused QKV GEMM + RMS+RoPE+Transpose,
    Cross-Attn static KV cache + QNorm+Transpose

Environment variables (all default 1 except HIP_GRAPH=0):
  COMFYUI_ROCM_OPT=0              Master kill switch
  COMFYUI_ROCM_UNIVERSAL_ATTN=0   Disable universal CK INT8 attention optimization
  COMFYUI_ROCM_UNIVERSAL_OPS=0    Disable universal comfy.ops HIP norm/GEGLU kernels
  COMFYUI_ROCM_UNIVERSAL_VAE=0    Disable universal VAE + Conv3d(T=1)->Conv2d + MIOpen guard
  COMFYUI_ROCM_ARCH_SDXL=0        Disable SDXL/ILXL architecture booster
  COMFYUI_ROCM_ARCH_ANIMA=0       Disable Anima/Cosmos architecture booster
  COMFYUI_ROCM_SNAPREF_INT8=1     Opt-in CK INT8 SDPA for SnapRef Moss reference attention (default 0)
  COMFYUI_ROCM_HIP_GRAPH=1        Enable automatic HIP Graph capture (opt-in; default 0)
  COMFYUI_WIN_VRAM_FIX=0          Disable Windows ROCm true dedicated VRAM reporting (default 1 on win32)
  COMFYUI_WIN_VRAM_MARGIN_GIB=2.0 Dedicated VRAM safety margin in GiB (default 2.0)
  COMFYUI_AUTO_UNLOAD_ON_SWITCH=1 Opt-in auto unload + cache reset on base model switch (default 0)
"""
from __future__ import annotations

import os
import logging
import torch

from .universal import (
    install_universal_ck_attention,
    install_universal_ops,
    install_universal_vae_and_conv,
)
from .arch_sdxl import apply_sdxl_optimizations
from .arch_anima import apply_anima_optimizations
from .win_vram_fix import install_win_vram_fix, install_auto_unload_on_switch

_HOOKS_INSTALLED = False


def _env_enabled(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default) != "0"


def _install_rocm_hooks():
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    if not (torch.version.hip and torch.cuda.is_available()):
        return
    if not _env_enabled("COMFYUI_ROCM_OPT", "1"):
        logging.info("[ROCm-Opt] Disabled via COMFYUI_ROCM_OPT=0")
        return
    _HOOKS_INSTALLED = True

    enable_hip_graph = os.environ.get("COMFYUI_ROCM_HIP_GRAPH", "0") == "1"

    # ---- Layer 1: Universal Model-Agnostic Hooks ----
    try:
        install_win_vram_fix()
    except Exception as e:
        logging.warning("[ROCm-Opt][VRAM] Windows VRAM fix failed: %s", e)

    try:
        install_auto_unload_on_switch()
    except Exception as e:
        logging.warning("[ROCm-Opt][VRAM] Auto-unload hook failed: %s", e)

    if _env_enabled("COMFYUI_ROCM_UNIVERSAL_ATTN", "1"):
        install_universal_ck_attention()

    if _env_enabled("COMFYUI_ROCM_UNIVERSAL_OPS", "1"):
        install_universal_ops()

    if _env_enabled("COMFYUI_ROCM_UNIVERSAL_VAE", "1"):
        install_universal_vae_and_conv()

    # ---- Layer 2: Optional Architecture Boosters ----
    if _env_enabled("COMFYUI_ROCM_ARCH_SDXL", "1"):
        try:
            import comfy.ldm.modules.diffusionmodules.openaimodel as oai_mod
            if not getattr(oai_mod.UNetModel.__init__, "_rocm_opt_wrapped", False):
                orig_unet_init = oai_mod.UNetModel.__init__
                def _patched_unet_init(self, *args, **kwargs):
                    orig_unet_init(self, *args, **kwargs)
                    try:
                        if kwargs.get("dims", 2) == 2 and kwargs.get("adm_in_channels") == 2816:
                            apply_sdxl_optimizations(
                                self,
                                fuse_ln=True,
                                fuse_gn_silu=True,
                                cache_cross_kv=True,
                                fast_ck_attn=True,
                                hip_graph=enable_hip_graph,
                            )
                    except Exception as e:
                        logging.warning("[ROCm-Opt][SDXL] Auto UNet patch failed: %s", e)
                _patched_unet_init._rocm_opt_wrapped = True
                oai_mod.UNetModel.__init__ = _patched_unet_init
                logging.info("[ROCm-Opt] Installed SDXL/ILXL architecture booster hook (hip_graph=%s)", enable_hip_graph)
        except Exception as e:
            logging.warning("[ROCm-Opt] Could not hook UNetModel: %s", e)

    if _env_enabled("COMFYUI_ROCM_ARCH_ANIMA", "1"):
        try:
            import comfy.ldm.cosmos.predict2 as cosmos_mod
            if not getattr(cosmos_mod.MiniTrainDIT.__init__, "_rocm_opt_wrapped", False):
                orig_dit_init = cosmos_mod.MiniTrainDIT.__init__
                def _patched_dit_init(self, *args, **kwargs):
                    orig_dit_init(self, *args, **kwargs)
                    try:
                        apply_anima_optimizations(
                            self,
                            fuse_adaln=True,
                            fuse_qkv=True,
                            fuse_rope_qnorm=True,
                            cache_cross_kv=True,
                            fast_ck_attn=True,
                            hip_graph=enable_hip_graph,
                        )
                    except Exception as e:
                        logging.warning("[ROCm-Opt][Anima] Auto MiniTrainDIT patch failed: %s", e)
                _patched_dit_init._rocm_opt_wrapped = True
                cosmos_mod.MiniTrainDIT.__init__ = _patched_dit_init
                logging.info("[ROCm-Opt] Installed Anima/Cosmos architecture booster hook (hip_graph=%s)", enable_hip_graph)
        except Exception as e:
            logging.warning("[ROCm-Opt] Could not hook MiniTrainDIT: %s", e)


class ROCmOptimizer:
    """Universal node to tune architecture-specific ROCm/HIP optimizations (auto-detects SDXL/Anima)."""
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "fuse_norms": ("BOOLEAN", {"default": True}),
                "fuse_qkv": ("BOOLEAN", {"default": True}),
                "cache_cross_kv": ("BOOLEAN", {"default": True}),
                "fast_ck_attn": ("BOOLEAN", {"default": True}),
                "hip_graph": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "optimize"
    CATEGORY = "ROCm/Optimization"

    def optimize(self, model, fuse_norms, fuse_qkv, cache_cross_kv, fast_ck_attn, hip_graph):
        m = model.clone()
        dm = getattr(m.model, "diffusion_model", None)
        if dm is not None and torch.version.hip and torch.cuda.is_available():
            import comfy.ldm.modules.diffusionmodules.openaimodel as oai_mod
            import comfy.ldm.cosmos.predict2 as cosmos_mod
            if isinstance(dm, oai_mod.UNetModel):
                apply_sdxl_optimizations(
                    dm,
                    fuse_ln=fuse_norms,
                    fuse_gn_silu=fuse_norms,
                    cache_cross_kv=cache_cross_kv,
                    fast_ck_attn=fast_ck_attn,
                    hip_graph=hip_graph,
                )
            elif isinstance(dm, cosmos_mod.MiniTrainDIT):
                apply_anima_optimizations(
                    dm,
                    fuse_adaln=fuse_norms,
                    fuse_qkv=fuse_qkv,
                    fuse_rope_qnorm=fuse_norms,
                    cache_cross_kv=cache_cross_kv,
                    fast_ck_attn=fast_ck_attn,
                    hip_graph=hip_graph,
                )
        return (m,)


class ROCmILXLOptimizer:
    """Backward-compatible alias node for SDXL/ILXL workflows."""
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "fuse_geglu": ("BOOLEAN", {"default": True}),
                "fuse_layernorm": ("BOOLEAN", {"default": True}),
                "fuse_groupnorm_silu": ("BOOLEAN", {"default": True}),
                "cache_cross_kv": ("BOOLEAN", {"default": True}),
                "fast_ck_attn": ("BOOLEAN", {"default": True}),
                "hip_graph": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "optimize"
    CATEGORY = "ROCm/Optimization"

    def optimize(self, model, fuse_geglu, fuse_layernorm, fuse_groupnorm_silu, cache_cross_kv, fast_ck_attn, hip_graph):
        m = model.clone()
        dm = getattr(m.model, "diffusion_model", None)
        if dm is not None and torch.version.hip and torch.cuda.is_available():
            apply_sdxl_optimizations(
                dm,
                fuse_ln=fuse_layernorm,
                fuse_gn_silu=fuse_groupnorm_silu,
                cache_cross_kv=cache_cross_kv,
                fast_ck_attn=fast_ck_attn,
                hip_graph=hip_graph,
            )
        return (m,)


_install_rocm_hooks()

NODE_CLASS_MAPPINGS = {
    "ROCmOptimizer": ROCmOptimizer,
    "ROCmILXLOptimizer": ROCmILXLOptimizer,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ROCmOptimizer": "ROCm/HIP Universal Optimizer",
    "ROCmILXLOptimizer": "ROCm/HIP ILXL Optimizer",
}
