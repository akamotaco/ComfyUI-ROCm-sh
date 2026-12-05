"""
Anima / Cosmos MiniTrainDIT Architecture Booster for ComfyUI-ROCm-Opt.

Adds cross-op fusions on top of the universal ROCm layer (BF16 on AMD RDNA3/3.5/4):
  1. Single-pass inter-block Fused Gated-Residual + AdaLN (SA->CA, CA->MLP, MLP->next SA,
     and final block MLP -> FinalLayer AdaLN!) (~2.25-3.1x faster than PyTorch).
  2. Fused Self-Attention QKV GEMM (auto-invalidates on LoRA/weight patches/hooks/unload).
  3. Fused QKV split + Q/K RMSNorm + 3D Split-Half RoPE + direct contiguous [B, H, L, 128]
     output (both packed-QKV and separate-Q/K/V LoRA-compatible variants).
  4. Cross-Attention static K/V cache across denoising steps + Fused QNorm+Transpose.
  5. Direct single-call Comfy Kitchen INT8 attention on contiguous [B, H, L, 128] tensors.
  6. Shared SiLU(t_emb) across all 84 AdaLN-LoRA modulations + zero rearrange overhead.
  7. Optional HIP Graph capture/replay for static-shape sampling steps.

Full compatibility: automatically falls back to original MiniTrainDIT._forward when
transformer_options patches/overrides, non-BF16 dtypes, extra_pos_emb, or training mode
are active, and per-layer checks preserve LoRA / Anima-LLLite / Anima-Ref-Adapter hooks.
"""
from __future__ import annotations

import inspect
import logging
import torch
import torch.nn.functional as F

from .hip_runtime import (
    init_hip_kernels,
    weight_bias_ctx,
    register_unload_cleanup,
    hip_adaln_bf16,
    hip_gated_res_adaln_bf16,
    hip_qkv_rms_rope_transpose_bf16,
    hip_qkv_sep_rms_rope_transpose_bf16,
    hip_qnorm_transpose_bf16,
    hip_ensure_bhld_contiguous,
)


def _is_fusable_linear(mod) -> bool:
    return (
        not getattr(mod, "weight_function", [])
        and not getattr(mod, "bias_function", [])
        and getattr(mod, "weight_lowvram_function", None) is None
        and not getattr(mod, "_forward_hooks", {})
        and not getattr(mod, "_forward_pre_hooks", {})
        and "forward" not in mod.__dict__
        and getattr(mod, "weight", None) is not None
        and getattr(mod, "bias", None) is None
    )


def _can_fast_rmsnorm(mod) -> bool:
    return (
        not getattr(mod, "_forward_hooks", {})
        and not getattr(mod, "_forward_pre_hooks", {})
        and "forward" not in mod.__dict__
        and getattr(mod, "weight", None) is not None
    )


def _can_cache_proj(mod) -> bool:
    return (
        not getattr(mod, "weight_function", [])
        and not getattr(mod, "_forward_hooks", {})
        and not getattr(mod, "_forward_pre_hooks", {})
        and "forward" not in mod.__dict__
    )


def _eval_adaln_mod(mod_seq, silu_t, adaln_lora, use_adaln_lora: bool):
    # mod_seq is nn.Sequential(SiLU, Linear1, Linear2) or nn.Sequential(SiLU, Linear1)
    if len(mod_seq) == 3 and isinstance(mod_seq[0], torch.nn.SiLU):
        out = mod_seq[2](mod_seq[1](silu_t))
    elif len(mod_seq) == 2 and isinstance(mod_seq[0], torch.nn.SiLU):
        out = mod_seq[1](silu_t)
    else:
        out = mod_seq(silu_t)
    if use_adaln_lora:
        out = out + adaln_lora
    return out


def apply_anima_optimizations(
    dm,
    *,
    fuse_adaln: bool = True,
    fuse_qkv: bool = True,
    fuse_rope_qnorm: bool = True,
    cache_cross_kv: bool = True,
    fast_ck_attn: bool = True,
    hip_graph: bool = False,
):
    if getattr(dm, "_rocm_anima_opt_applied", False):
        if hasattr(dm, "_rocm_anima_cfg"):
            dm._rocm_anima_cfg.update({
                "fuse_adaln": fuse_adaln,
                "fuse_qkv": fuse_qkv,
                "fuse_rope_qnorm": fuse_rope_qnorm,
                "cache_cross_kv": cache_cross_kv,
                "fast_ck_attn": fast_ck_attn and dm._rocm_anima_cfg.get("_ck_hip_ok", False),
                "hip_graph": hip_graph,
            })
        return None
    if not init_hip_kernels():
        return None

    import comfy.ldm.common_dit
    import comfy.ldm.modules.attention as attn_mod
    import comfy.model_management as mm
    import comfy.memory_management as mem_mgmt

    try:
        import comfy_kitchen.backends.hip as ck_hip
        raw_sdpa = getattr(ck_hip.sage_int8_sdpa, "_rocm_opt_orig", ck_hip.sage_int8_sdpa)
        _sig = inspect.signature(raw_sdpa).parameters
        ck_hip_ok = (
            ck_hip.int8_attention_is_available()
            and mm.comfy_kitchen_attention_enabled()
            and "attention_scale" in _sig
            and "attn_mask" in _sig
        )
    except Exception:
        raw_sdpa = None
        ck_hip_ok = False

    head_dim = dm.model_channels // dm.num_heads
    if head_dim != 128 or (dm.model_channels & 7) != 0 or dm.model_channels > 4096:
        logging.info("[ROCm-Opt][Anima] Skipping Anima booster for unsupported shape C=%d H=%d", dm.model_channels, dm.num_heads)
        return None

    cfg = {
        "fuse_adaln": fuse_adaln,
        "fuse_qkv": fuse_qkv,
        "fuse_rope_qnorm": fuse_rope_qnorm,
        "cache_cross_kv": cache_cross_kv,
        "fast_ck_attn": fast_ck_attn and ck_hip_ok,
        "hip_graph": hip_graph,
        "_ck_hip_ok": ck_hip_ok,
    }
    dm._rocm_anima_cfg = cfg

    # Fused QKV weight cache: block_idx -> (sig_tuple, w_qkv_tensor)
    qkv_cache: dict[int, tuple] = {}
    dm._rocm_anima_qkv_cache = qkv_cache

    # Cross-Attention static K/V cache across denoising steps (aimdo / DynamicVRAM compatible)
    kv_state = {"valid": False, "ref_ctx": None, "ref_wsig": None, "cache": {}, "alloc_gen": 0}
    dm._rocm_anima_kv_state = kv_state

    qkv_alloc_gen = [0]

    def _get_fused_qkv_weight(blk_idx: int, sa, ref_x: torch.Tensor) -> torch.Tensor | None:
        if not cfg["fuse_qkv"]:
            return None
        qp, kp, vp = sa.q_proj, sa.k_proj, sa.v_proj
        if not (_is_fusable_linear(qp) and _is_fusable_linear(kp) and _is_fusable_linear(vp)):
            if blk_idx in qkv_cache:
                qkv_cache.pop(blk_idx, None)
                qkv_alloc_gen[0] += 1
            return None
        qw0, kw0, vw0 = qp.weight, kp.weight, vp.weight
        sig = (
            id(qw0), qw0.data_ptr(), 0 if qw0.is_inference() else qw0._version,
            id(kw0), kw0.data_ptr(), 0 if kw0.is_inference() else kw0._version,
            id(vw0), vw0.data_ptr(), 0 if vw0.is_inference() else vw0._version,
            ref_x.device, ref_x.dtype,
        )
        entry = qkv_cache.get(blk_idx)
        if entry is not None and entry[0] == sig:
            return entry[1]
        with weight_bias_ctx(qp, ref_x) as (qw, _), weight_bias_ctx(kp, ref_x) as (kw, _), weight_bias_ctx(vp, ref_x) as (vw, _):
            if (qw is None or kw is None or vw is None
                    or type(qw) is not torch.Tensor or type(kw) is not torch.Tensor or type(vw) is not torch.Tensor
                    or not qw.is_cuda or not kw.is_cuda or not vw.is_cuda
                    or qw.dtype != torch.bfloat16 or kw.dtype != torch.bfloat16 or vw.dtype != torch.bfloat16):
                return None
            w_qkv = torch.cat([qw, kw, vw], dim=0).contiguous()
        qkv_cache[blk_idx] = (sig, w_qkv)
        qkv_alloc_gen[0] += 1
        return w_qkv

    def _can_cache_cross_kv() -> bool:
        for blk in dm.blocks:
            ca = blk.cross_attn
            if not (_can_cache_proj(ca.k_proj) and _can_cache_proj(ca.v_proj) and _can_fast_rmsnorm(ca.k_norm)):
                return False
        return True

    def _kv_wsig():
        return tuple(
            (id(getattr(blk.cross_attn.k_proj, "weight_lowvram_function", None)),
             id(getattr(blk.cross_attn.v_proj, "weight_lowvram_function", None)),
             id(getattr(blk.cross_attn.k_norm, "weight_lowvram_function", None)))
            for blk in dm.blocks
        )

    def _compute_cross_kv(ca, context: torch.Tensor, dst_k=None, dst_v=None):
        b, s_ctx, _ = context.shape
        h = ca.n_heads
        k_proj = ca.k_proj(context).contiguous()
        with weight_bias_ctx(ca.k_norm, k_proj) as (kw, _):
            if kw is not None and kw.is_cuda and kw.dtype == torch.bfloat16 and kw.is_contiguous():
                k = hip_qnorm_transpose_bf16(k_proj, kw, b, s_ctx, h, ca.k_norm.eps)
            else:
                k = hip_ensure_bhld_contiguous(ca.k_norm(k_proj.view(b, s_ctx, h, 128)).transpose(1, 2))
        v = hip_ensure_bhld_contiguous(ca.v_proj(context).view(b, s_ctx, h, 128).transpose(1, 2))
        if dst_k is not None:
            dst_k.copy_(k)
            dst_v.copy_(v)
            return dst_k, dst_v
        return k, v

    def _refresh_cross_kv(context: torch.Tensor):
        if not cfg["cache_cross_kv"] or not _can_cache_cross_kv():
            kv_state["valid"] = False
            kv_state["cache"].clear()
            kv_state["ref_ctx"] = None
            kv_state["ref_wsig"] = None
            return
        wsig = _kv_wsig()
        ref = kv_state["ref_ctx"]
        if (ref is not None and kv_state["ref_wsig"] == wsig
                and ref.shape == context.shape and ref.dtype == context.dtype
                and (context is ref or torch.equal(ref, context))):
            kv_state["valid"] = True
            return
        same_shape = (ref is not None and ref.shape == context.shape and ref.dtype == context.dtype)
        kv_state["ref_wsig"] = wsig
        if same_shape and kv_state["cache"]:
            ref.copy_(context)
            for idx, blk in enumerate(dm.blocks):
                dk, dv = kv_state["cache"][idx]
                _compute_cross_kv(blk.cross_attn, context, dk, dv)
            kv_state["valid"] = True
        else:
            kv_state["cache"].clear()
            kv_state["ref_ctx"] = context.clone()
            for idx, blk in enumerate(dm.blocks):
                kv_state["cache"][idx] = _compute_cross_kv(blk.cross_attn, context)
            kv_state["valid"] = True
            kv_state["alloc_gen"] += 1

    def _run_sdpa(q_bhld, k_bhld, v_bhld, attn_mod_obj):
        comfy_attn = getattr(attn_mod_obj, "comfy_attention", None)
        comfy_attn_fn = getattr(comfy_attn, "function", None) if comfy_attn is not None else None
        if cfg["fast_ck_attn"] and raw_sdpa is not None and comfy_attn_fn is None:
            out = raw_sdpa(q_bhld, k_bhld, v_bhld, attention_scale=128.0**-0.5, attn_mask=None)
            B_, H_, L_, D_ = out.shape
            return out.transpose(1, 2).reshape(B_, L_, H_ * D_).contiguous()
        extra = {"preferred_attention": comfy_attn} if comfy_attn is not None else {}
        return attn_mod.optimized_attention(q_bhld, k_bhld, v_bhld, attn_mod_obj.n_heads, skip_reshape=True, **extra)

    def _fast_anima_core(x, timesteps, context, fps=None, padding_mask=None, transformer_options={}):
        orig_shape = list(x.shape)
        x = comfy.ldm.common_dit.pad_to_patch_size(x, (dm.patch_temporal, dm.patch_spatial, dm.patch_spatial))
        x_B_T_H_W_D, rope_emb, extra_pos_emb = dm.prepare_embedded_sequence(x, fps=fps, padding_mask=padding_mask)

        # Fallback if unexpected dtype / extra_pos_emb / non-RoPE
        if (x_B_T_H_W_D.dtype != torch.bfloat16 or not x_B_T_H_W_D.is_cuda
                or extra_pos_emb is not None or rope_emb is None or rope_emb.ndim != 4):
            return None

        B, T, H, W, D = x_B_T_H_W_D.shape
        BT = B * T
        HW = H * W
        L = T * HW
        n_heads = dm.num_heads

        timesteps_B_T = timesteps.unsqueeze(1) if timesteps.ndim == 1 else timesteps
        t_emb, adaln_lora = dm.t_embedder[1](dm.t_embedder[0](timesteps_B_T).to(torch.bfloat16))
        t_emb = dm.t_embedding_norm(t_emb)  # [B, T, D]
        silu_t = F.silu(t_emb)              # Computed ONCE instead of 85x per step!

        # Extract cos/sin tables from rope_emb [L, 64, 2, 2]
        cos_tab = rope_emb[:, :, 0, 0].float().contiguous()
        sin_tab = rope_emb[:, :, 1, 0].float().contiguous()

        use_adaln_lora = dm.use_adaln_lora
        use_hip_adaln = cfg["fuse_adaln"] and (x_B_T_H_W_D.data_ptr() & 15) == 0
        use_hip_rope = cfg["fuse_rope_qnorm"]

        # Flatten residual stream to contiguous [B, L, D] (BT*HW == B*L)
        x_flat = x_B_T_H_W_D.reshape(B, L, D).contiguous()
        blocks = dm.blocks
        n_blocks = len(blocks)

        def _get_mod3(mod_seq):
            m = _eval_adaln_mod(mod_seq, silu_t, adaln_lora, use_adaln_lora).reshape(BT, 3, D)
            return m if m.is_contiguous() else m.contiguous()

        # Pre-compute Block 0 SA modulation and first AdaLN (packed [BT, 3, D], zero .contiguous() copies!)
        m_sa = _get_mod3(blocks[0].adaln_modulation_self_attn)
        if use_hip_adaln:
            n_in = hip_adaln_bf16(x_flat, m_sa, BT, HW, mod_stride=3, eps=1e-6)
        else:
            s_sa, sc_sa = m_sa[:, 0, :], m_sa[:, 1, :]
            n_in = F.layer_norm(x_flat, (D,), eps=1e-6) * (1.0 + sc_sa.view(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)) + s_sa.view(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)

        for i in range(n_blocks):
            blk = blocks[i]
            sa = blk.self_attn
            ca = blk.cross_attn

            # ---- 1. Self-Attention ----
            if use_hip_rope and _can_fast_rmsnorm(sa.q_norm) and _can_fast_rmsnorm(sa.k_norm):
                w_qkv = _get_fused_qkv_weight(i, sa, n_in)
                if w_qkv is not None:
                    qkv = F.linear(n_in, w_qkv)
                    with weight_bias_ctx(sa.q_norm, qkv) as (qw, _), weight_bias_ctx(sa.k_norm, qkv) as (kw, _):
                        q_bhld, k_bhld, v_bhld = hip_qkv_rms_rope_transpose_bf16(
                            qkv, cos_tab, sin_tab, qw.contiguous(), kw.contiguous(), B, L, n_heads, sa.q_norm.eps
                        )
                    del qkv
                else:
                    q_p = sa.q_proj(n_in).contiguous()
                    k_p = sa.k_proj(n_in).contiguous()
                    v_p = sa.v_proj(n_in).contiguous()
                    with weight_bias_ctx(sa.q_norm, q_p) as (qw, _), weight_bias_ctx(sa.k_norm, k_p) as (kw, _):
                        q_bhld, k_bhld, v_bhld = hip_qkv_sep_rms_rope_transpose_bf16(
                            q_p, k_p, v_p, cos_tab, sin_tab, qw.contiguous(), kw.contiguous(), B, L, n_heads, sa.q_norm.eps
                        )
                    del q_p, k_p, v_p
                sa_attn_out = _run_sdpa(q_bhld, k_bhld, v_bhld, sa)
                del q_bhld, k_bhld, v_bhld
                sa_out = sa.output_dropout(sa.output_proj(sa_attn_out))
                del sa_attn_out
            else:
                sa_out = sa(n_in, None, rope_emb=rope_emb.unsqueeze(1).unsqueeze(0), transformer_options=transformer_options)

            # ---- Fused SA Gated Residual + CA AdaLN ----
            m_ca = _get_mod3(blk.adaln_modulation_cross_attn)
            if use_hip_adaln:
                x_flat, n_ca = hip_gated_res_adaln_bf16(x_flat, sa_out, m_sa, m_ca, BT, HW, next_stride=3, eps=1e-6, inplace_x=True)
            else:
                g_sa_b = m_sa[:, 2, :].reshape(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)
                x_flat = torch.addcmul(x_flat, g_sa_b, sa_out)
                n_ca = F.layer_norm(x_flat, (D,), eps=1e-6) * (1.0 + m_ca[:, 1, :].reshape(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)) + m_ca[:, 0, :].reshape(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)
            del sa_out

            # ---- 2. Cross-Attention ----
            if use_hip_rope and _can_fast_rmsnorm(ca.q_norm):
                cq_proj = ca.q_proj(n_ca).contiguous()
                with weight_bias_ctx(ca.q_norm, cq_proj) as (cqw, _):
                    cq_bhld = hip_qnorm_transpose_bf16(cq_proj, cqw.contiguous(), B, L, n_heads, ca.q_norm.eps)
                del cq_proj
                if kv_state["valid"] and i in kv_state["cache"]:
                    ck_bhld, cv_bhld = kv_state["cache"][i]
                else:
                    s_ctx = context.shape[1]
                    ck_proj = ca.k_proj(context).contiguous()
                    if _can_fast_rmsnorm(ca.k_norm):
                        with weight_bias_ctx(ca.k_norm, ck_proj) as (ckw, _):
                            ck_bhld = hip_qnorm_transpose_bf16(ck_proj, ckw.contiguous(), B, s_ctx, n_heads, ca.k_norm.eps)
                    else:
                        ck_bhld = hip_ensure_bhld_contiguous(ca.k_norm(ck_proj.view(B, s_ctx, n_heads, 128)).transpose(1, 2))
                    cv_bhld = hip_ensure_bhld_contiguous(ca.v_proj(context).view(B, s_ctx, n_heads, 128).transpose(1, 2))
                ca_attn_out = _run_sdpa(cq_bhld, ck_bhld, cv_bhld, ca)
                del cq_bhld
                ca_out = ca.output_dropout(ca.output_proj(ca_attn_out))
                del ca_attn_out
            else:
                ca_out = ca(n_ca, context, rope_emb=None, transformer_options=transformer_options)
            del n_ca

            # ---- Fused CA Gated Residual + MLP AdaLN ----
            m_m = _get_mod3(blk.adaln_modulation_mlp)
            if use_hip_adaln:
                x_flat, n_mlp = hip_gated_res_adaln_bf16(x_flat, ca_out, m_ca, m_m, BT, HW, next_stride=3, eps=1e-6, inplace_x=True)
            else:
                g_ca_b = m_ca[:, 2, :].reshape(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)
                x_flat = torch.addcmul(x_flat, g_ca_b, ca_out)
                n_mlp = F.layer_norm(x_flat, (D,), eps=1e-6) * (1.0 + m_m[:, 1, :].reshape(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)) + m_m[:, 0, :].reshape(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)
            del ca_out

            # ---- 3. MLP (calls blk.mlp directly so LLLite / forward hooks work transparently!) ----
            mlp_out = blk.mlp(n_mlp)
            del n_mlp

            # ---- Inter-Block Fused MLP Gated Residual + Next Block SA AdaLN (or FinalLayer AdaLN!) ----
            if i + 1 < n_blocks:
                m_sa = _get_mod3(blocks[i + 1].adaln_modulation_self_attn)
                if use_hip_adaln:
                    x_flat, n_in = hip_gated_res_adaln_bf16(x_flat, mlp_out, m_m, m_sa, BT, HW, next_stride=3, eps=1e-6, inplace_x=True)
                else:
                    g_m_b = m_m[:, 2, :].reshape(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)
                    x_flat = torch.addcmul(x_flat, g_m_b, mlp_out)
                    n_in = F.layer_norm(x_flat, (D,), eps=1e-6) * (1.0 + m_sa[:, 1, :].reshape(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)) + m_sa[:, 0, :].reshape(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)
                del mlp_out
            else:
                # Fuse last block's MLP residual directly into FinalLayer's AdaLN!
                fl = dm.final_layer
                fl_lora = adaln_lora[:, :, :2 * D] if use_adaln_lora else None
                m_fl = _eval_adaln_mod(fl.adaln_modulation, silu_t, fl_lora, use_adaln_lora).reshape(BT, 2, D)
                if not m_fl.is_contiguous():
                    m_fl = m_fl.contiguous()
                if use_hip_adaln:
                    x_flat, n_fl = hip_gated_res_adaln_bf16(x_flat, mlp_out, m_m, m_fl, BT, HW, next_stride=2, eps=1e-6, inplace_x=True)
                else:
                    g_m_b = m_m[:, 2, :].reshape(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)
                    x_flat = torch.addcmul(x_flat, g_m_b, mlp_out)
                    n_fl = F.layer_norm(x_flat, (D,), eps=1e-6) * (1.0 + m_fl[:, 1, :].reshape(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)) + m_fl[:, 0, :].reshape(B, T, 1, D).expand(B, T, HW, D).reshape(B, L, D)
                del mlp_out
                x_out_flat = fl.linear(n_fl)
                del n_fl

        x_B_T_H_W_O = x_out_flat.reshape(B, T, H, W, -1)
        return dm.unpatchify(x_B_T_H_W_O)[:, :, :orig_shape[-3], :orig_shape[-2], :orig_shape[-1]]

    orig_dm_fwd = dm._forward
    graph_state: dict = {}
    dm._rocm_anima_graph_state = graph_state

    def _optimized_dm_fwd(x, timesteps, context, fps=None, padding_mask=None, **kwargs):
        transformer_options = kwargs.get("transformer_options", {})
        can_fast = (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and context is not None
            and context.is_cuda
            and context.dtype == torch.bfloat16
            and not dm.extra_per_block_abs_pos_emb
            and not transformer_options.get("patches")
            and not transformer_options.get("patches_replace")
            and "optimized_attention_override" not in transformer_options
            and not mm.in_training
        )
        if not can_fast:
            kv_state["valid"] = False
            return orig_dm_fwd(x, timesteps, context, fps=fps, padding_mask=padding_mask, **kwargs)

        _refresh_cross_kv(context)

        if not cfg["hip_graph"] or mem_mgmt.aimdo_enabled:
            out = _fast_anima_core(x, timesteps, context, fps=fps, padding_mask=padding_mask, transformer_options=transformer_options)
            if out is None:
                return orig_dm_fwd(x, timesteps, context, fps=fps, padding_mask=padding_mask, **kwargs)
            return out

        key = (
            tuple(x.shape), str(x.dtype),
            tuple(context.shape),
            fps is not None,
            padding_mask is not None,
            kv_state["valid"],
            kv_state["alloc_gen"],
            qkv_alloc_gen[0],
            cfg["fuse_qkv"],
            cfg["fuse_adaln"],
            cfg["fuse_rope_qnorm"],
        )
        entry = graph_state.get(key)
        if entry is None:
            try:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    static_x = x.clone()
                    static_t = timesteps.clone()
                    static_ctx = context.clone()
                    static_fps = fps.clone() if isinstance(fps, torch.Tensor) else fps
                    static_pm = padding_mask.clone() if isinstance(padding_mask, torch.Tensor) else padding_mask
                    for _ in range(2):
                        _ = _fast_anima_core(static_x, static_t, static_ctx, fps=static_fps, padding_mask=static_pm, transformer_options={})
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    static_out = _fast_anima_core(static_x, static_t, static_ctx, fps=static_fps, padding_mask=static_pm, transformer_options={})
                torch.cuda.synchronize()
                entry = (g, static_x, static_t, static_ctx, static_fps, static_pm, static_out)
                graph_state[key] = entry
                logging.info("[ROCm-Opt][Anima] Captured HIP Graph for key=%s", key)
            except Exception as e:
                logging.warning("[ROCm-Opt][Anima] HIP Graph capture failed, using eager: %s", e)
                graph_state[key] = False
                out = _fast_anima_core(x, timesteps, context, fps=fps, padding_mask=padding_mask, transformer_options=transformer_options)
                return out if out is not None else orig_dm_fwd(x, timesteps, context, fps=fps, padding_mask=padding_mask, **kwargs)

        if entry is False:
            out = _fast_anima_core(x, timesteps, context, fps=fps, padding_mask=padding_mask, transformer_options=transformer_options)
            return out if out is not None else orig_dm_fwd(x, timesteps, context, fps=fps, padding_mask=padding_mask, **kwargs)

        g, static_x, static_t, static_ctx, static_fps, static_pm, static_out = entry
        static_x.copy_(x)
        static_t.copy_(timesteps)
        static_ctx.copy_(context)
        if isinstance(static_fps, torch.Tensor) and isinstance(fps, torch.Tensor):
            static_fps.copy_(fps)
        if isinstance(static_pm, torch.Tensor) and isinstance(padding_mask, torch.Tensor):
            static_pm.copy_(padding_mask)
        g.replay()
        return static_out.clone()

    def _clear_all_caches():
        qkv_cache.clear()
        kv_state["cache"].clear()
        kv_state["ref_ctx"] = None
        kv_state["ref_wsig"] = None
        kv_state["valid"] = False
        kv_state["alloc_gen"] += 1
        graph_state.clear()

    register_unload_cleanup(dm, _clear_all_caches)

    orig_apply = dm._apply
    def _cleanup_apply(fn, recurse=True):
        res = orig_apply(fn, recurse=recurse)
        if dm.blocks and not dm.blocks[0].self_attn.q_proj.weight.is_cuda:
            _clear_all_caches()
        return res
    dm._apply = _cleanup_apply

    dm._forward = _optimized_dm_fwd
    dm._rocm_anima_opt_applied = True
    logging.info(
        "[ROCm-Opt][Anima] Patched %s (%d blocks, C=%d, H=%d, fast_ck_attn=%s, fuse_qkv=%s, hip_graph=%s)",
        type(dm).__name__, len(dm.blocks), dm.model_channels, dm.num_heads,
        cfg["fast_ck_attn"], cfg["fuse_qkv"], cfg["hip_graph"],
    )
    return {"blocks": len(dm.blocks)}
