"""Custom 1-shot 4-node RoCE RDMA Verbs collectives on GB10 (WORLD=4):
- all_reduce (BF16, <= 512 KiB)
- all_gather (any dtype, <= 512 KiB per rank)
- reduce_scatter (BF16, <= 512 KiB per rank / <= 2 MiB total)
"""

from __future__ import annotations

import atexit
import ctypes
import os
from pathlib import Path

import torch
import torch.distributed as dist

RECV_MAX_BYTES = 524288
SEND_MAX_BYTES = 2097152
MAX_BYTES = RECV_MAX_BYTES
SLOTS = 8
WORLD = 4

_KERNEL_SRC = r"""
#define RECV_MAX_BYTES 524288ULL
#define SEND_MAX_BYTES 2097152ULL
#define SCATTER_FLAG   0x80000000u

__device__ __forceinline__ float bf16_lo_to_f32(unsigned int v) {
    return __uint_as_float((v & 0xFFFFu) << 16);
}
__device__ __forceinline__ float bf16_hi_to_f32(unsigned int v) {
    return __uint_as_float(v & 0xFFFF0000u);
}
__device__ __forceinline__ unsigned int f32pair_to_bf16_u32(float a, float b) {
    unsigned int ua = __float_as_uint(a);
    unsigned int ub = __float_as_uint(b);
    if ((ua & 0x7FFFFFFFu) <= 0x7F800000u) {
        ua = ua + 0x7FFFu + ((ua >> 16) & 1u);
    } else {
        ua = 0x7FC00000u;
    }
    if ((ub & 0x7FFFFFFFu) <= 0x7F800000u) {
        ub = ub + 0x7FFFu + ((ub >> 16) & 1u);
    } else {
        ub = 0x7FC00000u;
    }
    return ((ub >> 16) << 16) | (ua >> 16);
}

__device__ __forceinline__ void roce_trigger_and_wait(
    const int tid,
    const unsigned long long d_gpu_go_seq,
    const unsigned long long d_cpu_ready_seq,
    const unsigned long long d_slot_nbytes_base,
    const unsigned long long seq,
    const int slot,
    const unsigned int nbytes_word
) {
    __syncthreads();
    if (tid == 0) {
        volatile unsigned int* nb_ptr = (volatile unsigned int*)(d_slot_nbytes_base + (unsigned long long)slot * 4ULL);
        *nb_ptr = nbytes_word;
        __threadfence_system();
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(d_gpu_go_seq), "l"(seq) : "memory");
        unsigned long long rseq = 0;
        do {
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(rseq) : "l"(d_cpu_ready_seq) : "memory");
            if (rseq >= seq) break;
            asm volatile("nanosleep.u32 64;");
        } while (true);
    }
    __syncthreads();
}

extern "C" __global__ void roce_1shot_ar_bf16(
    const unsigned long long d_gpu_go_seq,
    const unsigned long long d_cpu_ready_seq,
    const unsigned long long d_slot_nbytes_base,
    const unsigned long long d_send_base,
    const unsigned long long d_recv_base,
    unsigned long long* __restrict__ dev_seq_ptr,
    const void* __restrict__ inp,
    void* __restrict__ out,
    const int n_vec16,
    const int peer0,
    const int peer1,
    const int peer2
) {
    const int tid = threadIdx.x;
    __shared__ unsigned long long s_seq;
    if (tid == 0) {
        unsigned long long seq = (*dev_seq_ptr) + 1ULL;
        *dev_seq_ptr = seq;
        s_seq = seq;
    }
    __syncthreads();

    const unsigned long long seq = s_seq;
    const int slot = (int)(seq & 7ULL);

    uint4* sbuf = (uint4*)(d_send_base + (unsigned long long)slot * SEND_MAX_BYTES);
    const uint4* x4 = (const uint4*)inp;
    for (int i = tid; i < n_vec16; i += 512) {
        uint4 v = x4[i];
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(sbuf + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }

    roce_trigger_and_wait(
        tid, d_gpu_go_seq, d_cpu_ready_seq, d_slot_nbytes_base,
        seq, slot, (unsigned int)(n_vec16 * 16)
    );

    const uint4* r0 = (const uint4*)(d_recv_base + ((unsigned long long)slot * 4ULL + (unsigned long long)peer0) * RECV_MAX_BYTES);
    const uint4* r1 = (const uint4*)(d_recv_base + ((unsigned long long)slot * 4ULL + (unsigned long long)peer1) * RECV_MAX_BYTES);
    const uint4* r2 = (const uint4*)(d_recv_base + ((unsigned long long)slot * 4ULL + (unsigned long long)peer2) * RECV_MAX_BYTES);
    uint4* o4 = (uint4*)out;

    for (int i = tid; i < n_vec16; i += 512) {
        uint4 v_self = x4[i];
        uint4 v0, v1, v2;
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v0.x), "=r"(v0.y), "=r"(v0.z), "=r"(v0.w) : "l"(r0 + i) : "memory");
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v1.x), "=r"(v1.y), "=r"(v1.z), "=r"(v1.w) : "l"(r1 + i) : "memory");
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v2.x), "=r"(v2.y), "=r"(v2.z), "=r"(v2.w) : "l"(r2 + i) : "memory");

        uint4 vo;
        vo.x = f32pair_to_bf16_u32(
            bf16_lo_to_f32(v_self.x) + bf16_lo_to_f32(v0.x) + bf16_lo_to_f32(v1.x) + bf16_lo_to_f32(v2.x),
            bf16_hi_to_f32(v_self.x) + bf16_hi_to_f32(v0.x) + bf16_hi_to_f32(v1.x) + bf16_hi_to_f32(v2.x));
        vo.y = f32pair_to_bf16_u32(
            bf16_lo_to_f32(v_self.y) + bf16_lo_to_f32(v0.y) + bf16_lo_to_f32(v1.y) + bf16_lo_to_f32(v2.y),
            bf16_hi_to_f32(v_self.y) + bf16_hi_to_f32(v0.y) + bf16_hi_to_f32(v1.y) + bf16_hi_to_f32(v2.y));
        vo.z = f32pair_to_bf16_u32(
            bf16_lo_to_f32(v_self.z) + bf16_lo_to_f32(v0.z) + bf16_lo_to_f32(v1.z) + bf16_lo_to_f32(v2.z),
            bf16_hi_to_f32(v_self.z) + bf16_hi_to_f32(v0.z) + bf16_hi_to_f32(v1.z) + bf16_hi_to_f32(v2.z));
        vo.w = f32pair_to_bf16_u32(
            bf16_lo_to_f32(v_self.w) + bf16_lo_to_f32(v0.w) + bf16_lo_to_f32(v1.w) + bf16_lo_to_f32(v2.w),
            bf16_hi_to_f32(v_self.w) + bf16_hi_to_f32(v0.w) + bf16_hi_to_f32(v1.w) + bf16_hi_to_f32(v2.w));
        o4[i] = vo;
    }
}

extern "C" __global__ void roce_1shot_ag_bytes(
    const unsigned long long d_gpu_go_seq,
    const unsigned long long d_cpu_ready_seq,
    const unsigned long long d_slot_nbytes_base,
    const unsigned long long d_send_base,
    const unsigned long long d_recv_base,
    unsigned long long* __restrict__ dev_seq_ptr,
    const void* __restrict__ inp,
    void* __restrict__ out,
    const int n_vec16,
    const int my_rank
) {
    const int tid = threadIdx.x;
    __shared__ unsigned long long s_seq;
    if (tid == 0) {
        unsigned long long seq = (*dev_seq_ptr) + 1ULL;
        *dev_seq_ptr = seq;
        s_seq = seq;
    }
    __syncthreads();

    const unsigned long long seq = s_seq;
    const int slot = (int)(seq & 7ULL);

    uint4* sbuf = (uint4*)(d_send_base + (unsigned long long)slot * SEND_MAX_BYTES);
    const uint4* x4 = (const uint4*)inp;
    for (int i = tid; i < n_vec16; i += 512) {
        uint4 v = x4[i];
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(sbuf + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }

    roce_trigger_and_wait(
        tid, d_gpu_go_seq, d_cpu_ready_seq, d_slot_nbytes_base,
        seq, slot, (unsigned int)(n_vec16 * 16)
    );

    uint4* o4 = (uint4*)out;
    for (int r = 0; r < 4; ++r) {
        uint4* dst = o4 + (unsigned long long)r * (unsigned long long)n_vec16;
        if (r == my_rank) {
            for (int i = tid; i < n_vec16; i += 512) {
                dst[i] = x4[i];
            }
        } else {
            const uint4* src = (const uint4*)(d_recv_base + ((unsigned long long)slot * 4ULL + (unsigned long long)r) * RECV_MAX_BYTES);
            for (int i = tid; i < n_vec16; i += 512) {
                uint4 v;
                asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + i) : "memory");
                dst[i] = v;
            }
        }
    }
}

extern "C" __global__ void roce_1shot_rs_bf16(
    const unsigned long long d_gpu_go_seq,
    const unsigned long long d_cpu_ready_seq,
    const unsigned long long d_slot_nbytes_base,
    const unsigned long long d_send_base,
    const unsigned long long d_recv_base,
    unsigned long long* __restrict__ dev_seq_ptr,
    const void* __restrict__ inp,
    void* __restrict__ out,
    const int chunk_vec16,
    const int my_rank,
    const int peer0,
    const int peer1,
    const int peer2
) {
    const int tid = threadIdx.x;
    __shared__ unsigned long long s_seq;
    if (tid == 0) {
        unsigned long long seq = (*dev_seq_ptr) + 1ULL;
        *dev_seq_ptr = seq;
        s_seq = seq;
    }
    __syncthreads();

    const unsigned long long seq = s_seq;
    const int slot = (int)(seq & 7ULL);

    // Stage only the 3 peer chunks into send_buf[slot][p * chunk_bytes]
    uint4* sbuf = (uint4*)(d_send_base + (unsigned long long)slot * SEND_MAX_BYTES);
    const uint4* x4 = (const uint4*)inp;
    int peers[3] = {peer0, peer1, peer2};
    for (int k = 0; k < 3; ++k) {
        int p = peers[k];
        const uint4* src = x4 + (unsigned long long)p * (unsigned long long)chunk_vec16;
        uint4* dst = sbuf + (unsigned long long)p * (unsigned long long)chunk_vec16;
        for (int i = tid; i < chunk_vec16; i += 512) {
            uint4 v = src[i];
            asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(dst + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
    }

    roce_trigger_and_wait(
        tid, d_gpu_go_seq, d_cpu_ready_seq, d_slot_nbytes_base,
        seq, slot, SCATTER_FLAG | (unsigned int)(chunk_vec16 * 16)
    );

    const uint4* self_c = x4 + (unsigned long long)my_rank * (unsigned long long)chunk_vec16;
    const uint4* r0 = (const uint4*)(d_recv_base + ((unsigned long long)slot * 4ULL + (unsigned long long)peer0) * RECV_MAX_BYTES);
    const uint4* r1 = (const uint4*)(d_recv_base + ((unsigned long long)slot * 4ULL + (unsigned long long)peer1) * RECV_MAX_BYTES);
    const uint4* r2 = (const uint4*)(d_recv_base + ((unsigned long long)slot * 4ULL + (unsigned long long)peer2) * RECV_MAX_BYTES);
    uint4* o4 = (uint4*)out;

    for (int i = tid; i < chunk_vec16; i += 512) {
        uint4 v_self = self_c[i];
        uint4 v0, v1, v2;
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v0.x), "=r"(v0.y), "=r"(v0.z), "=r"(v0.w) : "l"(r0 + i) : "memory");
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v1.x), "=r"(v1.y), "=r"(v1.z), "=r"(v1.w) : "l"(r1 + i) : "memory");
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v2.x), "=r"(v2.y), "=r"(v2.z), "=r"(v2.w) : "l"(r2 + i) : "memory");

        uint4 vo;
        vo.x = f32pair_to_bf16_u32(
            bf16_lo_to_f32(v_self.x) + bf16_lo_to_f32(v0.x) + bf16_lo_to_f32(v1.x) + bf16_lo_to_f32(v2.x),
            bf16_hi_to_f32(v_self.x) + bf16_hi_to_f32(v0.x) + bf16_hi_to_f32(v1.x) + bf16_hi_to_f32(v2.x));
        vo.y = f32pair_to_bf16_u32(
            bf16_lo_to_f32(v_self.y) + bf16_lo_to_f32(v0.y) + bf16_lo_to_f32(v1.y) + bf16_lo_to_f32(v2.y),
            bf16_hi_to_f32(v_self.y) + bf16_hi_to_f32(v0.y) + bf16_hi_to_f32(v1.y) + bf16_hi_to_f32(v2.y));
        vo.z = f32pair_to_bf16_u32(
            bf16_lo_to_f32(v_self.z) + bf16_lo_to_f32(v0.z) + bf16_lo_to_f32(v1.z) + bf16_lo_to_f32(v2.z),
            bf16_hi_to_f32(v_self.z) + bf16_hi_to_f32(v0.z) + bf16_hi_to_f32(v1.z) + bf16_hi_to_f32(v2.z));
        vo.w = f32pair_to_bf16_u32(
            bf16_lo_to_f32(v_self.w) + bf16_lo_to_f32(v0.w) + bf16_lo_to_f32(v1.w) + bf16_lo_to_f32(v2.w),
            bf16_hi_to_f32(v_self.w) + bf16_hi_to_f32(v0.w) + bf16_hi_to_f32(v1.w) + bf16_hi_to_f32(v2.w));
        o4[i] = vo;
    }
}
"""


def _load_shared(names: list[str]) -> ctypes.CDLL:
    for candidate in names:
        if os.path.sep in candidate and not os.path.exists(candidate):
            continue
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            pass
    raise RuntimeError(f"Could not load any shared library from {names}")


def compile_roce_1shot_ptx(arch: str = "sm_120") -> bytes:
    """Compile the RoCE 1-shot collectives CUDA kernels to PTX via libnvrtc."""
    for builtins in (
        "/usr/local/cuda/lib64/libnvrtc-builtins.so.13.2",
        "/usr/local/cuda-13.2/lib64/libnvrtc-builtins.so.13.2",
        "/usr/local/cuda-13.0/lib64/libnvrtc-builtins.so.13.0",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so.13.0",
        "libnvrtc-builtins.so.13.2",
        "libnvrtc-builtins.so.13.0",
    ):
        if os.path.sep in builtins and not os.path.exists(builtins):
            continue
        try:
            ctypes.CDLL(builtins, mode=ctypes.RTLD_GLOBAL)
            break
        except OSError:
            pass
    nvrtc = _load_shared([
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda-13.2/lib64/libnvrtc.so.13",
        "/usr/local/cuda-13.0/lib64/libnvrtc.so.13",
        "libnvrtc.so.13",
        "libnvrtc.so",
    ])
    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
    ]
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), _KERNEL_SRC.encode(), b"roce_1shot.cu", 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
    opts = (ctypes.c_char_p * 2)(f"--gpu-architecture={arch}".encode(), b"--use_fast_math")
    rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
    if rc != 0:
        lsz = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
        buf = ctypes.create_string_buffer(lsz.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"nvrtcCompileProgram({arch}) failed ({rc}):\n{buf.value.decode('utf-8', 'replace')}")
    psz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(psz))
    pbuf = ctypes.create_string_buffer(psz.value)
    nvrtc.nvrtcGetPTX(prog, pbuf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return pbuf.raw


class Roce1ShotAllReduce:
    """1-shot 4-node RoCE RDMA Verbs communicator supporting AR, AG, and RS."""

    def __init__(self, cpu_group: dist.ProcessGroup, device: torch.device) -> None:
        self.disabled = True
        self.handle = None
        self._registered = False
        self._host_ptr = None
        self.device = device
        self.world_size = dist.get_world_size(cpu_group)
        if self.world_size != WORLD:
            raise ValueError(f"Roce1ShotAllReduce requires world_size=4, got {self.world_size}")
        self.rank = dist.get_rank(cpu_group)
        self.peers = [p for p in range(WORLD) if p != self.rank]

        lib_path = os.environ.get("VLLM_ROCE_1SHOT_LIB", "/opt/flash-syslib/libroce_1shot_verbs.so")
        dev_name = os.environ.get("VLLM_ROCE_1SHOT_DEV", "rocep1s0f0")
        gid_idx = int(os.environ.get("VLLM_ROCE_1SHOT_GID", os.environ.get("NCCL_IB_GID_INDEX", "3")))

        self.lib = ctypes.CDLL(lib_path)
        self._bind_verbs_abi()
        self.handle = self.lib.roce_ar_create(self.rank, dev_name.encode(), gid_idx)
        if not self.handle:
            raise RuntimeError(f"roce_ar_create failed on rank {self.rank} dev={dev_name} gid={gid_idx}")

        loc_addr = ctypes.c_uint64()
        loc_rkey = ctypes.c_uint32()
        loc_qpns = (ctypes.c_uint32 * 4)()
        loc_gid = (ctypes.c_uint8 * 16)()
        self.lib.roce_ar_get_local_info(
            self.handle, ctypes.byref(loc_addr), ctypes.byref(loc_rkey), loc_qpns, loc_gid
        )
        local_meta = {
            "addr": int(loc_addr.value),
            "rkey": int(loc_rkey.value),
            "qpns": [int(loc_qpns[i]) for i in range(4)],
            "gid": bytes(loc_gid),
        }
        all_meta: list[dict] = [None] * WORLD  # type: ignore[list-item]
        dist.all_gather_object(all_meta, local_meta, group=cpu_group)

        rem_addrs = (ctypes.c_uint64 * 4)(*[m["addr"] for m in all_meta])
        rem_rkeys = (ctypes.c_uint32 * 4)(*[m["rkey"] for m in all_meta])
        rem_qpns = (ctypes.c_uint32 * 4)(*[all_meta[p]["qpns"][self.rank] for p in range(4)])
        rem_gids = ((ctypes.c_uint8 * 16) * 4)()
        for p in range(4):
            for b in range(16):
                rem_gids[p][b] = all_meta[p]["gid"][b]
        rc = self.lib.roce_ar_connect_and_start(self.handle, rem_addrs, rem_rkeys, rem_qpns, rem_gids)
        if rc != 0:
            raise RuntimeError(f"roce_ar_connect_and_start failed: rc={rc}")

        host_ptr = ctypes.c_void_p()
        total_bytes = ctypes.c_size_t()
        off_go = ctypes.c_size_t()
        off_ready = ctypes.c_size_t()
        off_nbytes = ctypes.c_size_t()
        off_send = ctypes.c_size_t()
        off_recv = ctypes.c_size_t()
        self.lib.roce_ar_get_region_ptrs(
            self.handle, ctypes.byref(host_ptr), ctypes.byref(total_bytes),
            ctypes.byref(off_go), ctypes.byref(off_ready), ctypes.byref(off_nbytes),
            ctypes.byref(off_send), ctypes.byref(off_recv),
        )

        self.cudart = _load_shared(["/usr/local/cuda/lib64/libcudart.so.13", "/usr/local/cuda-13.0/lib64/libcudart.so.13", "libcudart.so.13", "libcudart.so"])
        self.cuda_drv = _load_shared(["libcuda.so.1", "libcuda.so"])

        self.cudart.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        self.cudart.cudaHostRegister.restype = ctypes.c_int
        self.cudart.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
        self.cudart.cudaHostGetDevicePointer.restype = ctypes.c_int
        self.cudart.cudaHostUnregister.argtypes = [ctypes.c_void_p]
        self.cudart.cudaHostUnregister.restype = ctypes.c_int

        self.cuda_drv.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuda_drv.cuModuleLoadData.restype = ctypes.c_int
        self.cuda_drv.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.cuda_drv.cuModuleGetFunction.restype = ctypes.c_int
        self.cuda_drv.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.cuda_drv.cuLaunchKernel.restype = ctypes.c_int

        self._host_ptr = host_ptr
        err = self.cudart.cudaHostRegister(host_ptr, total_bytes, ctypes.c_uint(3))
        if err != 0:
            raise RuntimeError(f"cudaHostRegister failed with error {err}")
        self._registered = True

        dev_base = ctypes.c_void_p()
        err = self.cudart.cudaHostGetDevicePointer(ctypes.byref(dev_base), host_ptr, ctypes.c_uint(0))
        if err != 0:
            raise RuntimeError(f"cudaHostGetDevicePointer failed with error {err}")

        base_u64 = int(dev_base.value)
        self.d_gpu_go_seq = base_u64 + int(off_go.value)
        self.d_cpu_ready_seq = base_u64 + int(off_ready.value)
        self.d_slot_nbytes_base = base_u64 + int(off_nbytes.value)
        self.d_send_base = base_u64 + int(off_send.value)
        self.d_recv_base = base_u64 + int(off_recv.value)

        ptx = None
        last_exc: Exception | None = None
        for arch in ("compute_121", "compute_120", "sm_120", "sm_90"):
            try:
                ptx = compile_roce_1shot_ptx(arch)
                break
            except Exception as exc:
                last_exc = exc
        if ptx is None:
            raise RuntimeError(f"Failed NVRTC compile: {last_exc}")

        image = ptx
        ptxas = "/usr/local/cuda/bin/ptxas"
        if not os.path.exists(ptxas):
            ptxas = "/usr/local/cuda-13.0/bin/ptxas"
        if os.path.exists(ptxas):
            import subprocess, tempfile
            major, minor = torch.cuda.get_device_capability(self.device)
            with tempfile.NamedTemporaryFile(suffix=".ptx", delete=True) as f_ptx, tempfile.NamedTemporaryFile(suffix=".cubin", delete=True) as f_cub:
                f_ptx.write(ptx.rstrip(b"\x00"))
                f_ptx.flush()
                res = subprocess.run([ptxas, f"--gpu-name=sm_{major}{minor}", f_ptx.name, "-o", f_cub.name], capture_output=True)
                if res.returncode == 0:
                    image = Path(f_cub.name).read_bytes()

        self.cu_mod = ctypes.c_void_p()
        self.cu_fn_ar = ctypes.c_void_p()
        self.cu_fn_ag = ctypes.c_void_p()
        self.cu_fn_rs = ctypes.c_void_p()
        err = self.cuda_drv.cuModuleLoadData(ctypes.byref(self.cu_mod), image)
        if err != 0:
            raise RuntimeError(f"cuModuleLoadData failed: {err}")
        for attr, sym in (
            ("cu_fn_ar", b"roce_1shot_ar_bf16"),
            ("cu_fn_ag", b"roce_1shot_ag_bytes"),
            ("cu_fn_rs", b"roce_1shot_rs_bf16"),
        ):
            fn_ptr = getattr(self, attr)
            err = self.cuda_drv.cuModuleGetFunction(ctypes.byref(fn_ptr), self.cu_mod, sym)
            if err != 0:
                raise RuntimeError(f"cuModuleGetFunction({sym!r}) failed: {err}")

        self.dev_seq = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.disabled = False
        atexit.register(self.close)

    def _bind_verbs_abi(self) -> None:
        self.lib.roce_ar_create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        self.lib.roce_ar_create.restype = ctypes.c_void_p
        self.lib.roce_ar_get_local_info.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint8),
        ]
        self.lib.roce_ar_get_region_ptrs.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.roce_ar_connect_and_start.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
        ]
        self.lib.roce_ar_connect_and_start.restype = ctypes.c_int
        self.lib.roce_ar_destroy.argtypes = [ctypes.c_void_p]

    def should_use(self, inp: torch.Tensor) -> bool:
        return (
            not self.disabled
            and inp.is_cuda
            and inp.dtype == torch.bfloat16
            and inp.is_contiguous()
            and inp.numel() > 0
            and (inp.numel() & 7) == 0
            and (inp.numel() * 2) <= RECV_MAX_BYTES
            and (inp.data_ptr() & 15) == 0
        )

    def can_all_gather(self, inp: torch.Tensor) -> bool:
        return (
            not self.disabled
            and inp.is_cuda
            and inp.is_contiguous()
            and 0 < inp.nbytes <= RECV_MAX_BYTES
            and (inp.nbytes & 15) == 0
            and (inp.data_ptr() & 15) == 0
        )

    def can_reduce_scatter(self, inp_dim0: torch.Tensor) -> bool:
        if (
            self.disabled
            or not inp_dim0.is_cuda
            or inp_dim0.dtype != torch.bfloat16
            or not inp_dim0.is_contiguous()
            or inp_dim0.dim() == 0
            or inp_dim0.shape[0] % WORLD != 0
            or (inp_dim0.data_ptr() & 15) != 0
        ):
            return False
        chunk_bytes = inp_dim0.nbytes // WORLD
        return 0 < chunk_bytes <= RECV_MAX_BYTES and (chunk_bytes & 15) == 0

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(inp)
        n_vec16 = inp.numel() // 8
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        a0 = ctypes.c_uint64(self.d_gpu_go_seq)
        a1 = ctypes.c_uint64(self.d_cpu_ready_seq)
        a2 = ctypes.c_uint64(self.d_slot_nbytes_base)
        a3 = ctypes.c_uint64(self.d_send_base)
        a4 = ctypes.c_uint64(self.d_recv_base)
        a5 = ctypes.c_uint64(self.dev_seq.data_ptr())
        a6 = ctypes.c_uint64(inp.data_ptr())
        a7 = ctypes.c_uint64(out.data_ptr())
        a8 = ctypes.c_int32(n_vec16)
        a9 = ctypes.c_int32(self.peers[0])
        a10 = ctypes.c_int32(self.peers[1])
        a11 = ctypes.c_int32(self.peers[2])
        params = (ctypes.c_void_p * 12)(*[ctypes.addressof(x) for x in (a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11)])
        err = self.cuda_drv.cuLaunchKernel(self.cu_fn_ar, 1, 1, 1, 512, 1, 1, 0, ctypes.c_void_p(stream_ptr), params, None)
        if err != 0:
            raise RuntimeError(f"cuLaunchKernel(roce_1shot_ar_bf16) failed: {err}")
        return out

    def all_gather(self, inp: torch.Tensor, dim: int = 0) -> torch.Tensor:
        inp_c = inp.contiguous()
        out = torch.empty((WORLD,) + inp_c.shape, dtype=inp_c.dtype, device=inp_c.device)
        n_vec16 = inp_c.nbytes // 16
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        a0 = ctypes.c_uint64(self.d_gpu_go_seq)
        a1 = ctypes.c_uint64(self.d_cpu_ready_seq)
        a2 = ctypes.c_uint64(self.d_slot_nbytes_base)
        a3 = ctypes.c_uint64(self.d_send_base)
        a4 = ctypes.c_uint64(self.d_recv_base)
        a5 = ctypes.c_uint64(self.dev_seq.data_ptr())
        a6 = ctypes.c_uint64(inp_c.data_ptr())
        a7 = ctypes.c_uint64(out.data_ptr())
        a8 = ctypes.c_int32(n_vec16)
        a9 = ctypes.c_int32(self.rank)
        params = (ctypes.c_void_p * 10)(*[ctypes.addressof(x) for x in (a0,a1,a2,a3,a4,a5,a6,a7,a8,a9)])
        err = self.cuda_drv.cuLaunchKernel(self.cu_fn_ag, 1, 1, 1, 512, 1, 1, 0, ctypes.c_void_p(stream_ptr), params, None)
        if err != 0:
            raise RuntimeError(f"cuLaunchKernel(roce_1shot_ag_bytes) failed: {err}")
        s = inp_c.shape
        if dim == 0:
            return out.reshape((WORLD * s[0],) + s[1:])
        return out.movedim(0, dim).reshape(s[:dim] + (WORLD * s[dim],) + s[dim + 1:])

    def reduce_scatter_bf16(self, out: torch.Tensor, inp_dim0: torch.Tensor) -> None:
        chunk_vec16 = (inp_dim0.nbytes // WORLD) // 16
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        a0 = ctypes.c_uint64(self.d_gpu_go_seq)
        a1 = ctypes.c_uint64(self.d_cpu_ready_seq)
        a2 = ctypes.c_uint64(self.d_slot_nbytes_base)
        a3 = ctypes.c_uint64(self.d_send_base)
        a4 = ctypes.c_uint64(self.d_recv_base)
        a5 = ctypes.c_uint64(self.dev_seq.data_ptr())
        a6 = ctypes.c_uint64(inp_dim0.data_ptr())
        a7 = ctypes.c_uint64(out.data_ptr())
        a8 = ctypes.c_int32(chunk_vec16)
        a9 = ctypes.c_int32(self.rank)
        a10 = ctypes.c_int32(self.peers[0])
        a11 = ctypes.c_int32(self.peers[1])
        a12 = ctypes.c_int32(self.peers[2])
        params = (ctypes.c_void_p * 13)(*[ctypes.addressof(x) for x in (a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12)])
        err = self.cuda_drv.cuLaunchKernel(self.cu_fn_rs, 1, 1, 1, 512, 1, 1, 0, ctypes.c_void_p(stream_ptr), params, None)
        if err != 0:
            raise RuntimeError(f"cuLaunchKernel(roce_1shot_rs_bf16) failed: {err}")

    def close(self) -> None:
        self.disabled = True
        if getattr(self, "_registered", False) and getattr(self, "_host_ptr", None):
            try:
                self.cudart.cudaHostUnregister(self._host_ptr)
            except Exception:
                pass
            self._registered = False
        if getattr(self, "handle", None):
            try:
                self.lib.roce_ar_destroy(self.handle)
            except Exception:
                pass
            self.handle = None
