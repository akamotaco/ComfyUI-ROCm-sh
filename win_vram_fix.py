"""Windows ROCm dedicated VRAM reporting fix and opt-in auto-unload on base model switch.

1. Windows ROCm dedicated VRAM fix (`COMFYUI_WIN_VRAM_FIX`, default 1 on win32+ROCm):
   On Windows WDDM + AMD ROCm, torch.cuda.mem_get_info() (hipMemGetInfo) reports
   dedicated + partial shared memory and ignores VRAM held by other processes
   (e.g. local LLM servers like gufo or llama-server). This hooks
   comfy.model_management.get_free_memory() and get_total_memory() using standard
   Windows DLLs (dxgi.dll + pdh.dll, ~0.09 ms/call) to report true system-wide
   dedicated VRAM headroom.

2. Auto-unload on base model switch (`COMFYUI_AUTO_UNLOAD_ON_SWITCH`, default 0):
   Wraps execution.PromptExecutor.execute_async() to track the active prompt's
   base models (checkpoints, UNets, CLIPs, VAEs — ignoring LoRAs, seeds, prompts,
   and disconnected canvas loaders). When the base model changes, automatically
   runs unload_all_models() + executor.reset() + gc.collect() + soft_empty_cache()
   before loading the new model so previous models do not accumulate in VRAM/RAM.
"""
from __future__ import annotations

import atexit
import ctypes
import ctypes.wintypes as wt
import gc
import logging
import os
import sys
import threading
import uuid

_LOG = logging.getLogger("ROCm-Opt.VRAM")


class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]


class _DXGI_ADAPTER_DESC1(ctypes.Structure):
    _fields_ = [
        ("Description", wt.WCHAR * 128),
        ("VendorId", wt.UINT),
        ("DeviceId", wt.UINT),
        ("SubSysId", wt.UINT),
        ("Revision", wt.UINT),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", _LUID),
        ("Flags", wt.UINT),
    ]


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wt.DWORD),
        ("Data2", wt.WORD),
        ("Data3", wt.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _PDH_FMT_COUNTERVALUE_LARGE(ctypes.Structure):
    _fields_ = [
        ("CStatus", wt.DWORD),
        ("_pad", wt.DWORD),
        ("largeValue", ctypes.c_longlong),
    ]


class _PDH_FMT_COUNTERVALUE_ITEM_W(ctypes.Structure):
    _fields_ = [
        ("szName", wt.LPWSTR),
        ("FmtValue", _PDH_FMT_COUNTERVALUE_LARGE),
    ]


def _get_dxgi_dedicated_total() -> int:
    iid = _GUID.from_buffer_copy(uuid.UUID("{770aae78-f26f-4dba-a829-253c83d1b387}").bytes_le)
    dxgi = ctypes.windll.dxgi
    factory = ctypes.c_void_p()
    if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
        return 0
    vt_f = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    enum_adapters1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p))(vt_f[12])
    rel_f = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)(vt_f[2])
    best = 0
    idx = 0
    try:
        while True:
            adp = ctypes.c_void_p()
            if enum_adapters1(factory, idx, ctypes.byref(adp)) != 0:
                break
            vt_a = ctypes.cast(ctypes.cast(adp, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            get_desc1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC1))(vt_a[10])
            rel_a = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)(vt_a[2])
            desc = _DXGI_ADAPTER_DESC1()
            if get_desc1(adp, ctypes.byref(desc)) == 0:
                if desc.DedicatedVideoMemory > best:
                    best = int(desc.DedicatedVideoMemory)
            rel_a(adp)
            idx += 1
    finally:
        rel_f(factory)
    return best


class _PdhDedicatedReader:
    _PDH_FMT_LARGE = 0x00000400

    def __init__(self):
        self._pdh = ctypes.windll.pdh
        self._lock = threading.Lock()
        self._query = ctypes.c_void_p()
        self._counter = ctypes.c_void_p()
        if self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query)) != 0:
            raise RuntimeError("PdhOpenQueryW failed")
        if self._pdh.PdhAddEnglishCounterW(
            self._query, r"\GPU Adapter Memory(*)\Dedicated Usage", 0, ctypes.byref(self._counter)
        ) != 0:
            self._pdh.PdhCloseQuery(self._query)
            raise RuntimeError("PdhAddEnglishCounterW failed")
        atexit.register(self.close)

    def read_dedicated_used(self) -> int | None:
        with self._lock:
            if not self._query:
                return None
            if self._pdh.PdhCollectQueryData(self._query) != 0:
                return None
            buf_size = wt.DWORD(0)
            item_count = wt.DWORD(0)
            self._pdh.PdhGetFormattedCounterArrayW(
                self._counter, self._PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), None
            )
            if buf_size.value == 0:
                return None
            buf = (ctypes.c_byte * buf_size.value)()
            st = self._pdh.PdhGetFormattedCounterArrayW(
                self._counter, self._PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), buf
            )
            if st != 0 or item_count.value == 0:
                return None
            items = ctypes.cast(buf, ctypes.POINTER(_PDH_FMT_COUNTERVALUE_ITEM_W))
            best = 0
            for j in range(item_count.value):
                val = int(items[j].FmtValue.largeValue)
                if val > best:
                    best = val
            return best

    def close(self):
        with self._lock:
            if self._query:
                try:
                    self._pdh.PdhCloseQuery(self._query)
                except Exception:
                    pass
                self._query = ctypes.c_void_p()


def install_win_vram_fix():
    if sys.platform != "win32":
        return
    if os.environ.get("COMFYUI_WIN_VRAM_FIX", "1").strip().lower() in ("0", "false", "off", "no"):
        _LOG.info("[ROCm-Opt][VRAM] Windows VRAM fix disabled via COMFYUI_WIN_VRAM_FIX=0")
        return

    import torch
    if getattr(torch.version, "hip", None) is None:
        return

    import comfy.model_management as mm
    if getattr(mm, "_win_rocm_true_vram_patched", False):
        return

    ded_total = _get_dxgi_dedicated_total()
    if ded_total <= 0:
        _LOG.warning("[ROCm-Opt][VRAM] Could not read DXGI DedicatedVideoMemory; skipping.")
        return

    try:
        reader = _PdhDedicatedReader()
        used_now = reader.read_dedicated_used()
        if used_now is None:
            raise RuntimeError("initial PDH read returned None")
    except Exception as exc:
        _LOG.warning("[ROCm-Opt][VRAM] PDH probe failed (%s); skipping.", exc)
        return

    try:
        margin_gib = float(os.environ.get("COMFYUI_WIN_VRAM_MARGIN_GIB", "2.0"))
    except ValueError:
        margin_gib = 2.0
    margin_bytes = max(0, int(margin_gib * (1 << 30)))
    safe_cap = max(0, ded_total - margin_bytes)

    orig_get_total = mm.get_total_memory
    orig_get_free = mm.get_free_memory

    def _is_gpu(dev) -> bool:
        if dev is None:
            dev = mm.get_torch_device()
        return hasattr(dev, "type") and dev.type == "cuda"

    def patched_get_total_memory(dev=None, torch_total_too=False):
        res = orig_get_total(dev=dev, torch_total_too=torch_total_too)
        if not _is_gpu(dev):
            return res
        if torch_total_too:
            mem_total, mem_total_torch = res
            return (min(mem_total, ded_total), mem_total_torch)
        return min(res, ded_total)

    def patched_get_free_memory(dev=None, torch_free_too=False):
        if not _is_gpu(dev):
            return orig_get_free(dev=dev, torch_free_too=torch_free_too)
        orig_free_total, mem_free_torch = orig_get_free(dev=dev, torch_free_too=True)
        orig_free_cuda = max(0, orig_free_total - mem_free_torch)
        used = reader.read_dedicated_used()
        if used is not None:
            real_free_cuda = max(0, safe_cap - used)
            eff_free_cuda = min(orig_free_cuda, real_free_cuda)
        else:
            eff_free_cuda = orig_free_cuda
        eff_free_total = eff_free_cuda + mem_free_torch
        if torch_free_too:
            return (eff_free_total, mem_free_torch)
        return eff_free_total

    orig_free_now = orig_get_free()
    mm.get_total_memory = patched_get_total_memory
    mm.get_free_memory = patched_get_free_memory
    mm.total_vram = min(mm.total_vram, ded_total / (1024 * 1024))
    mm._win_rocm_true_vram_patched = True

    fixed_free_now = patched_get_free_memory()
    _LOG.warning(
        "[ROCm-Opt][VRAM] Active: Dedicated=%.2f GiB, SafeCap=%.2f GiB (margin=%.1f GiB), "
        "AdapterUsed=%.2f GiB | vram_free: %.2f GiB -> %.2f GiB",
        ded_total / (1 << 30),
        safe_cap / (1 << 30),
        margin_gib,
        used_now / (1 << 30),
        orig_free_now / (1 << 30),
        fixed_free_now / (1 << 30),
    )


_MODEL_EXTS = (".safetensors", ".ckpt", ".gguf", ".sft", ".pt", ".pth", ".bin")
_IGNORE_KEY_PARTS = ("lora", "embedding", "upscale", "style", "preview", "filename", "image", "audio", "video")
_EXPLICIT_BASE_KEYS = (
    "ckpt_name",
    "unet_name",
    "diffusion_model",
    "vae_name",
    "control_net_name",
    "clip_vision_name",
    "ipadapter_file",
)


def extract_model_fingerprint(prompt: dict, execute_outputs=None) -> tuple[str, ...]:
    """Return a sorted tuple of base model identifiers used by active nodes in `prompt`."""
    if not isinstance(prompt, dict):
        return ()

    if execute_outputs:
        active_ids = set()
        stack = [str(nid) for nid in execute_outputs if str(nid) in prompt]
        while stack:
            nid = stack.pop()
            if nid in active_ids:
                continue
            active_ids.add(nid)
            node = prompt.get(nid)
            if not isinstance(node, dict):
                continue
            for val in (node.get("inputs") or {}).values():
                if isinstance(val, list) and len(val) >= 1 and isinstance(val[0], (str, int)):
                    src = str(val[0])
                    if src in prompt and src not in active_ids:
                        stack.append(src)
    else:
        active_ids = set(prompt.keys())

    models = set()
    for nid in active_ids:
        node = prompt.get(nid)
        if not isinstance(node, dict):
            continue
        cls_low = str(node.get("class_type", "")).lower()
        if "upscale" in cls_low or "lora" in cls_low:
            continue
        inputs = node.get("inputs") or {}
        for k, v in inputs.items():
            if not isinstance(v, str) or not v.strip():
                continue
            kl = k.lower()
            if any(bad in kl for bad in _IGNORE_KEY_PARTS):
                continue
            vl = v.strip().lower()
            is_base_key = (
                kl in _EXPLICIT_BASE_KEYS
                or kl.startswith("clip_name")
                or kl.endswith(("_ckpt_name", "_unet_name", "_vae_name", "_model_name"))
                or (kl == "model_name" and vl.endswith(_MODEL_EXTS))
            )
            if is_base_key or vl.endswith(_MODEL_EXTS):
                models.add(f"{kl}={v.strip()}")
    return tuple(sorted(models))


def install_auto_unload_on_switch():
    if os.environ.get("COMFYUI_AUTO_UNLOAD_ON_SWITCH", "0").strip().lower() not in ("1", "true", "on", "yes"):
        _LOG.info(
            "[ROCm-Opt][VRAM] Auto-unload on model switch: OFF "
            "(set COMFYUI_AUTO_UNLOAD_ON_SWITCH=1 or pass --auto-unload to enable)"
        )
        return

    import execution
    import comfy.model_management as mm

    pe_cls = execution.PromptExecutor
    if getattr(pe_cls, "_win_rocm_auto_unload_patched", False):
        return

    orig_execute_async = pe_cls.execute_async
    last_state = {"fp": None}

    async def patched_execute_async(self, prompt, prompt_id, extra_data={}, execute_outputs=[]):
        new_fp = extract_model_fingerprint(prompt, execute_outputs)
        prev_fp = last_state["fp"]
        if new_fp:
            if prev_fp is not None and new_fp != prev_fp:
                _LOG.warning(
                    "[ROCm-Opt][VRAM] Base model changed (%d -> %d models); "
                    "unloading previous models and clearing node cache.",
                    len(prev_fp),
                    len(new_fp),
                )
                mm.unload_all_models()
                self.reset()
                gc.collect()
                mm.soft_empty_cache()
            last_state["fp"] = new_fp
        return await orig_execute_async(self, prompt, prompt_id, extra_data, execute_outputs)

    pe_cls.execute_async = patched_execute_async
    pe_cls._win_rocm_auto_unload_patched = True
    _LOG.warning("[ROCm-Opt][VRAM] Auto-unload on base model switch: ENABLED")
