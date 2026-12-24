# SPDX-License-Identifier: Apache-2.0
"""The patched gates with the platform faked as sm_121 (GB10). Needs no GPU.
  PYTHONPATH=<image source with or without overlays> python test_guards_cpu.py
Kernels are not run here; the fp8 call is checked for routing only."""
import types

import torch

import vllm.platforms as P
from vllm.platforms.interface import DeviceCapability, Platform


class GB10(Platform):
    @classmethod
    def get_device_capability(cls, device_id=0):
        return DeviceCapability(12, 1)

    @classmethod
    def has_device_capability(cls, capability, device_id=0):
        c = capability if isinstance(capability, int) else capability[0] * 10 + capability[1]
        return 121 >= c

    is_cuda = classmethod(lambda cls: True)
    is_rocm = classmethod(lambda cls: False)
    is_cpu = classmethod(lambda cls: False)


fake = GB10()
fails = 0


def check(name, fn, want):
    global fails
    try:
        got = fn()
    except Exception as e:  # noqa: BLE001
        got = f"{type(e).__name__}: {str(e)[:110]}"
    ok = want(got) if callable(want) else got == want
    fails += not ok
    print("PASS" if ok else "FAIL", name, "->", got)


import vllm.v1.attention.backends.mla.flashmla_sparse as FM  # noqa: E402
import vllm.model_executor.layers.indexer_topk as TK  # noqa: E402

P._current_platform = fake
FM.current_platform = TK.current_platform = fake

B = FM.FlashMLASparseBackend
check("backend accepts capability 12.1", lambda: B.supports_compute_capability(DeviceCapability(12, 1)), True)
check("backend still accepts 9.0 and 10.0", lambda: all(B.supports_compute_capability(DeviceCapability(m, 0)) for m in (9, 10)), True)
check("backend still refuses 8.0", lambda: B.supports_compute_capability(DeviceCapability(8, 0)), False)
check("16 heads stay unpadded", lambda: FM.FlashMLASparseImpl._compute_fp8_decode_padded_heads(16), 16)
check("mixed-batch chunk", lambda: FM.fp8_mixed_batch_chunk_tokens(16), 8192)

seen = {}


def fake_kernel(**kw):
    seen.update({k: (tuple(v.shape) if isinstance(v, torch.Tensor) else v) for k, v in kw.items()})
    return "out", "lse"


FM.flash_mla_with_kvcache_sm12x = fake_kernel
impl = types.SimpleNamespace(softmax_scale=0.0625, num_heads=16,
                             _compute_fp8_decode_padded_heads=FM.FlashMLASparseImpl._compute_fp8_decode_padded_heads)
import inspect  # noqa: E402
sig = inspect.signature(FM.FlashMLASparseImpl._fp8_flash_mla_kernel)
print("fp8 kernel signature:", sig)
args = dict(q=torch.zeros(1, 3, 16, 576, dtype=torch.bfloat16),
            kv_c_and_k_pe_cache=torch.zeros(4, 64, 656, dtype=torch.uint8),
            topk_indices=torch.zeros(1, 3, 128, dtype=torch.int32), topk_length=None)
for n, p in sig.parameters.items():
    if n != "self" and n not in args and p.default is p.empty:
        args[n] = types.SimpleNamespace(tile_scheduler_metadata=None) if "metadata" in n else None
check("fp8 call reaches the SM12x kernel", lambda: (FM.FlashMLASparseImpl._fp8_flash_mla_kernel(impl, **args), seen["k_cache"], seen["indices"])[1:],
      ((4, 64, 1, 656), (1, 3, 128)))


def topk_module(backend):
    return TK.SparseIndexerTopk(backend)


check("top-k auto resolves to per_row",
      lambda: topk_module("auto")._resolve_auto(torch.zeros(4, 131072), 2048, 4), "per_row")

# GlmLoopForCausalLMConfig.verify_and_update_config on sm_121.
import vllm.platforms  # noqa: E402
from vllm.model_executor.models.config import GlmLoopForCausalLMConfig  # noqa: E402
from vllm.v1.attention.backends.registry import AttentionBackendEnum as AB  # noqa: E402

vllm.platforms.current_platform = fake


def config(dtype, backend=None):
    cfg = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype=dtype, block_size=64),
        attention_config=types.SimpleNamespace(backend=backend, sparse_mla_force_mqa=False, hisparse_config=None),
        model_config=types.SimpleNamespace(hf_text_config=types.SimpleNamespace(loop_swa_window=128), enforce_eager=False),
        speculative_config=None, additional_config={}, kv_transfer_config=None,
        compilation_config=types.SimpleNamespace(),
        parallel_config=types.SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1,
                                              tensor_parallel_size=4, pipeline_parallel_size=1, data_parallel_size=1,
                                              enable_expert_parallel=False, enable_eplb=False, set_dcp_defaults=lambda **k: None))
    GlmLoopForCausalLMConfig.verify_and_update_config(cfg)
    return cfg.attention_config.backend.name, cfg.cache_config.cache_dtype


# Stub: importing the SM100-only mega-moe module needs vllm._C and cutlass.
import sys  # noqa: E402
sys.modules["vllm.models.glm_loop.nvidia.ep_mega_moe"] = types.SimpleNamespace(ep_mega_moe_enabled=lambda c: False)
good = ("FLASHMLA_SPARSE", "fp8_ds_mla")
check("config auto", lambda: config("auto"), good)
check("config fp8", lambda: config("fp8"), good)
check("config explicit", lambda: config("fp8_ds_mla", AB.FLASHMLA_SPARSE), good)
refused = lambda got: str(got).startswith("ValueError")  # noqa: E731
check("config refuses bfloat16", lambda: config("bfloat16"), refused)
check("config refuses nvfp4_ds_mla", lambda: config("nvfp4_ds_mla"), refused)
check("config refuses FLASHINFER_MLA_SPARSE", lambda: config("fp8_ds_mla", AB.FLASHINFER_MLA_SPARSE), refused)
print("ALL PASS" if not fails else f"{fails} FAILED")
raise SystemExit(bool(fails))
