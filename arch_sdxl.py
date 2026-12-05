"""
SDXL / ILXL Architecture Booster (UNetModel) for ComfyUI-ROCm-Opt.

Adds cross-op fusions on top of the universal ROCm layer:
  - Inter-block Fused Residual Add + LayerNorm (FP16)
  - Fused (+timemb) + GroupNorm + SiLU for UNet ResBlocks (FP16)
  - Static Cross-Attention K/V cache across denoising steps
  - Direct single-call Comfy Kitchen INT8 attention with FP16 D=64 output transpose
  - Optional HIP Graph capture/replay for static-shape UNet steps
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
    hip_geglu,
    hip_layernorm,
    hip_add_layernorm_fp16,
    hip_emb_groupnorm_silu_fp16,
    hip_ensure_bhld_contiguous,
    hip_transpose_bhld_to_blhd_sdxl,
    hip_transpose_qkv_bl3hd_to_3x_bhld,
)


def _is_fusable_sdxl_linear(mod) -> bool:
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


def apply_sdxl_optimizations(
    unet,
    *,
    fuse_ln: bool = True,
    fuse_gn_silu: bool = True,
    cache_cross_kv: bool = True,
    fast_ck_attn: bool = True,
    hip_graph: bool = False,
):
    if getattr(unet, "_rocm_sdxl_opt_applied", False):
        if hasattr(unet, "_rocm_sdxl_cfg"):
            unet._rocm_sdxl_cfg.update({
                "fuse_ln": fuse_ln,
                "fuse_gn_silu": fuse_gn_silu,
                "cache_cross_kv": cache_cross_kv,
                "fast_ck_attn": fast_ck_attn and unet._rocm_sdxl_cfg.get("_ck_hip_ok", False),
                "hip_graph": hip_graph,
            })
        return None
    if not init_hip_kernels():
        return None

    import comfy.ldm.modules.attention as attn_mod
    import comfy.ldm.modules.diffusionmodules.openaimodel as oai_mod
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

    cfg = {
        "fuse_ln": fuse_ln,
        "fuse_gn_silu": fuse_gn_silu,
        "cache_cross_kv": cache_cross_kv,
        "fast_ck_attn": fast_ck_attn and ck_hip_ok,
        "hip_graph": hip_graph,
        "_ck_hip_ok": ck_hip_ok,
    }
    unet._rocm_sdxl_cfg = cfg
    stats = {"st": 0, "block": 0, "resblock": 0}

    # 1. Cross-Attention K/V static cache + Self-Attention Fused QKV cache (aimdo / DynamicVRAM compatible)
    kv_state = {"valid": False, "ref_ctx": None, "ref_wsig": None, "cache": {}, "cross_modules": []}
    unet._rocm_sdxl_kv_state = kv_state
    qkv_cache: dict = {}
    unet._rocm_sdxl_qkv_cache = qkv_cache

    def _get_fused_qkv_weight(ca, ref_x: torch.Tensor) -> torch.Tensor | None:
        qp, kp, vp = ca.to_q, ca.to_k, ca.to_v
        if not (_is_fusable_sdxl_linear(qp) and _is_fusable_sdxl_linear(kp) and _is_fusable_sdxl_linear(vp)):
            qkv_cache.pop(ca, None)
            return None
        qw0, kw0, vw0 = qp.weight, kp.weight, vp.weight
        sig = (
            id(qw0), qw0.data_ptr(), 0 if qw0.is_inference() else qw0._version,
            id(kw0), kw0.data_ptr(), 0 if kw0.is_inference() else kw0._version,
            id(vw0), vw0.data_ptr(), 0 if vw0.is_inference() else vw0._version,
            ref_x.device, ref_x.dtype,
        )
        entry = qkv_cache.get(ca)
        if entry is not None and entry[0] == sig:
            return entry[1]
        with weight_bias_ctx(qp, ref_x) as (qw, _), weight_bias_ctx(kp, ref_x) as (kw, _), weight_bias_ctx(vp, ref_x) as (vw, _):
            if (qw is None or kw is None or vw is None
                    or type(qw) is not torch.Tensor or type(kw) is not torch.Tensor or type(vw) is not torch.Tensor
                    or not qw.is_cuda or not kw.is_cuda or not vw.is_cuda
                    or qw.dtype != ref_x.dtype or kw.dtype != ref_x.dtype or vw.dtype != ref_x.dtype):
                return None
            w_qkv = torch.cat([qw, kw, vw], dim=0).contiguous()
        qkv_cache[ca] = (sig, w_qkv)
        return w_qkv

    def _can_cache_ca(ca) -> bool:
        return (
            not getattr(ca.to_k, "weight_function", [])
            and not getattr(ca.to_v, "weight_function", [])
            and not getattr(ca.to_k, "_forward_hooks", {})
            and not getattr(ca.to_v, "_forward_hooks", {})
            and "forward" not in ca.to_k.__dict__
            and "forward" not in ca.to_v.__dict__
        )

    def _kv_wsig():
        return tuple(
            (id(getattr(ca.to_k, "weight_lowvram_function", None)),
             id(getattr(ca.to_v, "weight_lowvram_function", None)))
            for ca in kv_state["cross_modules"]
        )

    def _compute_kv_into(ca, context, dst_k=None, dst_v=None):
        b = context.shape[0]
        h, d = ca.heads, ca.dim_head
        k = hip_ensure_bhld_contiguous(ca.to_k(context).view(b, -1, h, d).transpose(1, 2))
        v = hip_ensure_bhld_contiguous(ca.to_v(context).view(b, -1, h, d).transpose(1, 2))
        if dst_k is not None:
            dst_k.copy_(k)
            dst_v.copy_(v)
            return dst_k, dst_v
        return k, v

    def _refresh_kv_cache(context):
        if not kv_state["cross_modules"] or not all(_can_cache_ca(ca) for ca in kv_state["cross_modules"]):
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
            for ca in kv_state["cross_modules"]:
                dk, dv = kv_state["cache"][ca]
                _compute_kv_into(ca, context, dk, dv)
            kv_state["valid"] = True
        else:
            kv_state["cache"].clear()
            kv_state["ref_ctx"] = context.clone()
            for ca in kv_state["cross_modules"]:
                kv_state["cache"][ca] = _compute_kv_into(ca, context)
            kv_state["valid"] = True

    def _fast_cross_attn(ca, x, context, is_cross):
        b, l = x.shape[0], x.shape[1]
        heads = ca.heads
        dim_head = ca.dim_head
        comfy_attn = getattr(ca, "comfy_attention", None)
        comfy_attn_fn = getattr(comfy_attn, "function", None) if comfy_attn is not None else None
        use_ck = cfg["fast_ck_attn"] and raw_sdpa is not None and comfy_attn_fn is None and x.dtype == torch.float16 and dim_head == 64

        if not is_cross and context is None:
            w_qkv = _get_fused_qkv_weight(ca, x)
            if w_qkv is not None:
                qkv = F.linear(x, w_qkv)
                q_c, k_c, v_c = hip_transpose_qkv_bl3hd_to_3x_bhld(qkv, b, l, heads, dim_head)
                del qkv
                if use_ck:
                    try:
                        out = raw_sdpa(q_c, k_c, v_c, attention_scale=dim_head**-0.5, attn_mask=None)
                        out = hip_transpose_bhld_to_blhd_sdxl(out)
                        return ca.to_out(out)
                    except Exception as e:
                        logging.warning("[ROCm-Opt][SDXL] fast_ck_attn fallback: %s", e)
                        cfg["fast_ck_attn"] = False
                extra = {"preferred_attention": comfy_attn} if comfy_attn is not None else {}
                out = attn_mod.optimized_attention(q_c, k_c, v_c, heads, skip_reshape=True, attn_precision=getattr(ca, "attn_precision", None), **extra)
                return ca.to_out(out)

        q = ca.to_q(x)
        if is_cross and cfg["cache_cross_kv"] and kv_state["valid"] and ca in kv_state["cache"]:
            k, v = kv_state["cache"][ca]
        else:
            ctx = x if context is None else context
            k = ca.to_k(ctx).view(b, -1, heads, dim_head).transpose(1, 2)
            v = ca.to_v(ctx).view(b, -1, heads, dim_head).transpose(1, 2)

        q = q.view(b, -1, heads, dim_head).transpose(1, 2)
        if use_ck:
            try:
                q_c = hip_ensure_bhld_contiguous(q)
                k_c = hip_ensure_bhld_contiguous(k)
                v_c = hip_ensure_bhld_contiguous(v)
                out = raw_sdpa(q_c, k_c, v_c, attention_scale=dim_head**-0.5, attn_mask=None)
                out = hip_transpose_bhld_to_blhd_sdxl(out)
                return ca.to_out(out)
            except Exception as e:
                logging.warning("[ROCm-Opt][SDXL] fast_ck_attn fallback: %s", e)
                cfg["fast_ck_attn"] = False
        extra = {"preferred_attention": comfy_attn} if comfy_attn is not None else {}
        out = attn_mod.optimized_attention(q, k, v, heads, skip_reshape=True, attn_precision=getattr(ca, "attn_precision", None), **extra)
        return ca.to_out(out)

    # 2. Patch SpatialTransformer (inter-block fused Add+LayerNorm + KV cache)
    for m in unet.modules():
        if isinstance(m, attn_mod.SpatialTransformer):
            for blk in m.transformer_blocks:
                if getattr(blk, "attn2", None) is not None:
                    kv_state["cross_modules"].append(blk.attn2)
                    stats["block"] += 1

            orig_st_fwd = m.forward
            def _make_st_fwd(st, orig):
                def _st_fwd(x, context=None, transformer_options={}):
                    if (not getattr(st, "use_linear", False) or isinstance(context, list)
                            or x.dtype != torch.float16 or not x.is_cuda
                            or transformer_options.get("patches")
                            or transformer_options.get("patches_replace")
                            or "optimized_attention_override" in transformer_options
                            or any(
                                getattr(blk, "ff_in", False)
                                or getattr(blk, "disable_self_attn", False)
                                or getattr(blk, "switch_temporal_ca_to_sa", False)
                                or getattr(blk, "attn2", None) is None
                                or not getattr(blk, "is_res", True)
                                for blk in st.transformer_blocks
                            )):
                        return orig(x, context=context, transformer_options=transformer_options)

                    b, c, h, w = x.shape
                    x_in = x
                    x = st.norm(x)
                    x = x.permute(0, 2, 3, 1).reshape(b, h * w, c).contiguous()
                    x = st.proj_in(x)

                    blocks = st.transformer_blocks
                    n_blocks = len(blocks)
                    use_ln = cfg["fuse_ln"]
                    n_in = hip_layernorm(x, blocks[0].norm1) if use_ln else blocks[0].norm1(x)
                    for i in range(n_blocks):
                        blk = blocks[i]
                        attn1_out = _fast_cross_attn(blk.attn1, n_in, None, False)
                        if use_ln:
                            x, n2 = hip_add_layernorm_fp16(x, attn1_out, blk.norm2)
                        else:
                            x = x + attn1_out
                            n2 = blk.norm2(x)
                        attn2_out = _fast_cross_attn(blk.attn2, n2, context, True)
                        if use_ln:
                            x, n3 = hip_add_layernorm_fp16(x, attn2_out, blk.norm3)
                        else:
                            x = x + attn2_out
                            n3 = blk.norm3(x)
                        ff_out = blk.ff(n3)
                        if i + 1 < n_blocks and use_ln:
                            x, n_in = hip_add_layernorm_fp16(x, ff_out, blocks[i + 1].norm1)
                        else:
                            x = x + ff_out
                            if i + 1 < n_blocks:
                                n_in = blocks[i + 1].norm1(x)

                    x = st.proj_out(x)
                    x = x.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
                    return x + x_in
                return _st_fwd
            m.forward = _make_st_fwd(m, orig_st_fwd)
            stats["st"] += 1

    # 3. Patch ResBlock._forward (fused +emb + GroupNorm + SiLU)
    for m in unet.modules():
        if (isinstance(m, oai_mod.ResBlock)
                and not getattr(m, "updown", False)
                and not getattr(m, "use_scale_shift_norm", False)
                and not getattr(m, "exchange_temb_dims", False)
                and len(m.in_layers) == 3
                and isinstance(m.in_layers[0], torch.nn.GroupNorm)
                and isinstance(m.in_layers[1], torch.nn.SiLU)
                and len(m.out_layers) == 4
                and isinstance(m.out_layers[0], torch.nn.GroupNorm)
                and isinstance(m.out_layers[1], torch.nn.SiLU)):
            orig_rfwd = m._forward
            def _make_res_fwd(rb, orig):
                def _rfwd(x, emb):
                    if not cfg["fuse_gn_silu"] or x.dtype != torch.float16 or not x.is_cuda or x.ndim != 4:
                        return orig(x, emb)
                    h = hip_emb_groupnorm_silu_fp16(x, None, rb.in_layers[0], do_silu=True)
                    h = rb.in_layers[2](h)
                    emb_out = None
                    if not rb.skip_t_emb:
                        emb_out = rb.emb_layers(emb).type(h.dtype)
                        while emb_out.ndim < h.ndim:
                            emb_out = emb_out[..., None]
                    h = hip_emb_groupnorm_silu_fp16(h, emb_out, rb.out_layers[0], do_silu=True)
                    h = rb.out_layers[3](h)
                    return rb.skip_connection(x) + h
                return _rfwd
            m._forward = _make_res_fwd(m, orig_rfwd)
            stats["resblock"] += 1

    # 4. Wrap UNet._forward for KV cache refresh + optional HIP Graph
    orig_unet_fwd = unet._forward
    graph_state: dict = {}
    unet._rocm_sdxl_graph_state = graph_state

    def _optimized_unet_fwd(x, timesteps=None, context=None, y=None, control=None, transformer_options={}, **kwargs):
        can_fast = (
            control is None
            and not transformer_options.get("patches")
            and not transformer_options.get("patches_replace")
            and "optimized_attention_override" not in transformer_options
            and kwargs.get("time_context") is None
            and not mm.in_training
        )
        if cfg["cache_cross_kv"] and can_fast and context is not None and not isinstance(context, list):
            _refresh_kv_cache(context)
        else:
            kv_state["valid"] = False

        if not cfg["hip_graph"] or not can_fast or mem_mgmt.aimdo_enabled:
            return orig_unet_fwd(x, timesteps, context, y, control, transformer_options, **kwargs)

        key = (
            tuple(x.shape), str(x.dtype),
            tuple(context.shape) if context is not None else None,
            tuple(y.shape) if y is not None else None,
            x.is_contiguous(memory_format=torch.channels_last),
            kv_state["valid"],
        )
        entry = graph_state.get(key)
        if entry is None:
            try:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    static_x = x.clone()
                    static_t = timesteps.clone()
                    static_ctx = context.clone() if context is not None else None
                    static_y = y.clone() if y is not None else None
                    for _ in range(2):
                        _ = orig_unet_fwd(static_x, static_t, static_ctx, static_y, None, dict(transformer_options), **kwargs)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    static_out = orig_unet_fwd(static_x, static_t, static_ctx, static_y, None, dict(transformer_options), **kwargs)
                torch.cuda.synchronize()
                entry = (g, static_x, static_t, static_ctx, static_y, static_out)
                graph_state[key] = entry
                logging.info("[ROCm-Opt][SDXL] Captured HIP Graph for key=%s", key)
            except Exception as e:
                logging.warning("[ROCm-Opt][SDXL] HIP Graph capture failed, using eager: %s", e)
                graph_state[key] = False
                return orig_unet_fwd(x, timesteps, context, y, control, transformer_options, **kwargs)

        if entry is False:
            return orig_unet_fwd(x, timesteps, context, y, control, transformer_options, **kwargs)

        g, static_x, static_t, static_ctx, static_y, static_out = entry
        static_x.copy_(x)
        static_t.copy_(timesteps)
        if static_ctx is not None:
            static_ctx.copy_(context)
        if static_y is not None:
            static_y.copy_(y)
        g.replay()
        return static_out.clone()

    def _clear_all_caches():
        qkv_cache.clear()
        kv_state["cache"].clear()
        kv_state["ref_ctx"] = None
        kv_state["ref_wsig"] = None
        kv_state["valid"] = False
        graph_state.clear()

    register_unload_cleanup(unet, _clear_all_caches)

    unet._forward = _optimized_unet_fwd
    unet._rocm_sdxl_opt_applied = True
    logging.info("[ROCm-Opt][SDXL] Patched UNet: %s (fast_ck_attn=%s, hip_graph=%s)", stats, cfg["fast_ck_attn"], cfg["hip_graph"])
    return stats
