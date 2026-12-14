# SPDX-License-Identifier: Apache-2.0
"""Batched and single-user QSA Metal attention core (BF16 and Direct-Q8).

A decode step or verify window holds B left-padded sequences of L query rows
(including B=1 single-user decode and speculative verify). Row ``(b, l)`` sees
``key_len`` tokens of its own sequence, scores their ``key_len // ratio``
completed pooled blocks, keeps the top ``block_topk`` blocks plus the
incomplete tail, and attends those tokens directly without gathering K/V:

* block scores: coalesced 8-thread/block vec4 Metal scorer for B=1 Qwen4
  (D=128, H=4, L<=8) and general strided scorer for B>1 batches.
* selection: 4-bank zero-contention streaming radix top-k + threadgroup
  bitonic sort for power-of-2 K (works to 1M+ context, removing the 128K cap),
  with fallback to qsa_fast's radix selection for non-power-of-2 K.
* attention: vectorized BF16 split-K Metal attention, or hardware
  simdgroup_matrix Direct-Q8 split-K Metal attention (half DRAM bandwidth,
  zero gather copy) when keys/values are 8-bit group-64 affine tuples.
* prefill: ``sparse_gqa_q8_prefill`` runs hardware simdgroup_matrix Direct-Q8
  sparse GQA directly on quantized (w, s, b) caches during prefill.
"""

from __future__ import annotations

import logging
import math

import mlx.core as mx

from omlx.patches import live_rows

from . import qsa_fast

logger = logging.getLogger(__name__)

_KERNELS: dict[str, object] = {}
_I8_SG_ENGAGED_LOGGED = False
_SELECT_VALIDATED: set[tuple[int, int, int]] = set()
_SELECT_FAILED: set[tuple[int, int, int]] = set()
_SCORE_SIMDS = 8  # pooled blocks (simdgroups) per threadgroup
_SELECT_THREADS = 1024
_PARTS = 16  # parts of each row's token list, combined in order
_TILE = 8  # tokens per staged K/V tile

_SIMD_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

_SCORE_SOURCE = r"""
    // q: [B, H, L, D] strided, bank: [B, >= NMAX, D] strided, meta: [NMAX, blocks of each row].
    const uint lane = thread_index_in_simdgroup;
    const uint NMAX = uint(meta[0]);
    const uint j = threadgroup_position_in_grid.x * SIMDS + simdgroup_index_in_threadgroup;
    if (j >= NMAX) return;
    constexpr int PER = D / 32;
    const float div = divisor[0];
    for (int b = 0; b < B; ++b) {
        float k[PER];
        const device T* kp = bank + size_t(b) * bank_strides[0] + size_t(j) * bank_strides[1]
            + lane * PER * bank_strides[2];
        for (int t = 0; t < PER; ++t) k[t] = float(kp[t * bank_strides[2]]);
        for (int l = 0; l < L; ++l) {
            const int r = b * L + l;
            if (j >= uint(meta[1 + r])) {
                if (lane == 0) out[r * NMAX + j] = 0.0f;
                continue;
            }
            float total = 0.0f;
            for (int h = 0; h < H; ++h) {
                const device Q* qp = q + size_t(b) * q_strides[0] + h * q_strides[1]
                    + size_t(l) * q_strides[2] + lane * PER * q_strides[3];
                float acc = 0.0f;
                for (int t = 0; t < PER; ++t) acc = fma(float(qp[t * q_strides[3]]), k[t], acc);
                for (ushort sn = 16; sn >= 1; sn >>= 1) acc += simd_shuffle_down(acc, sn);
                total = (metal::isnan(acc) ? acc : (acc > 0.0f ? acc : 0.0f)) + total;
            }
            if (lane == 0) out[r * NMAX + j] = metal::precise::divide(total, div);
        }
    }
"""

# Coalesced 8-thread/block vec4 scorer with TG-cached queries for B=1, D=128, H=4, L<=8.
_SCORE_V3B_SOURCE = r"""
    constexpr uint TG = 256;
    constexpr uint TPB = 8; // 8 threads/block, each loads 4x vec<T,4> = 16 elements (D=128)
    constexpr uint BLKS_PER_TG = TG / TPB; // 32 blocks per TG
    const uint tid = thread_position_in_threadgroup.x;
    const uint blk_in_tg = tid / TPB;
    const uint sub = tid & (TPB - 1u);
    const uint NMAX = uint(meta[0]);

    threadgroup float tq[MAX_L * H * D];
    const uint total_q = uint(L) * uint(H) * uint(D);
    for (uint idx = tid; idx < total_q; idx += TG) {
        const uint d = idx % uint(D);
        const uint hl = idx / uint(D);
        const uint h = hl % uint(H);
        const uint l = hl / uint(H);
        tq[idx] = float(q[(size_t(h) * uint(L) + l) * uint(D) + d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint j_base = (threadgroup_position_in_grid.x * BLKS_PER_TG + blk_in_tg) * uint(BPS);
    const float inv_div = 1.0f / divisor[0];

    for (uint b_off = 0; b_off < uint(BPS); ++b_off) {
        const uint j = j_base + b_off;
        if (j >= NMAX) break;
        const device vec<T, 4>* kp4 = reinterpret_cast<const device vec<T, 4>*>(bank + size_t(j) * uint(D));
        float4 k0 = float4(kp4[sub]);
        float4 k1 = float4(kp4[8 + sub]);
        float4 k2 = float4(kp4[16 + sub]);
        float4 k3 = float4(kp4[24 + sub]);

        for (uint l = 0; l < uint(L); ++l) {
            if (j >= uint(meta[1 + l])) {
                if (sub == 0) out[size_t(l) * NMAX + j] = 0.0f;
                continue;
            }
            float total = 0.0f;
            const threadgroup float4* ql4 = reinterpret_cast<const threadgroup float4*>(tq + l * uint(H * D));
            for (uint h = 0; h < uint(H); ++h) {
                const threadgroup float4* qp4 = ql4 + h * (uint(D) / 4);
                float4 a = qp4[sub] * k0 + qp4[8 + sub] * k1 + qp4[16 + sub] * k2 + qp4[24 + sub] * k3;
                float acc = (a.x + a.y) + (a.z + a.w);
                acc += simd_shuffle_down(acc, 4);
                acc += simd_shuffle_down(acc, 2);
                acc += simd_shuffle_down(acc, 1);
                total = (metal::isnan(acc) ? acc : (acc > 0.0f ? acc : 0.0f)) + total;
            }
            if (sub == 0) {
                out[size_t(l) * NMAX + j] = total * inv_div;
            }
        }
    }
"""

_SELECT_PROLOGUE = r"""
    // block_scores: [rows, NMAX] FP32; meta: [W, (blocks, key_len) of each row].
    constexpr uint TG = 1024;
    const uint row = threadgroup_position_in_grid.y;
    const uint NMAX = uint(block_scores_shape[1]);
    const uint n = uint(meta[1 + row * 2]);
    const uint tail = uint(meta[2 + row * 2]) - n * uint(R);
    const device float* scores = block_scores + row * NMAX;
    device int* toks = tokens + row * uint(meta[0]);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup atomic_uint hist[256];
    threadgroup uint decided[2];
    threadgroup uint sg_counts[PER][TG / 32];

    uint keys[PER];
    for (uint j = 0; j < PER; ++j) {
        const uint e = j * TG + tid;
        keys[j] = e < n ? qsa_order_key(scores[e]) : 0u;
    }
"""

# Streaming 4-bank zero-contention radix top-k + bitonic sort (handles arbitrary N up to 1M+!).
# Bit-exact tie order with qsa_fast (highest-index ties win), K must be power of 2 <= 1024.
_SELECT_V2_SOURCE = r"""
    constexpr uint TG = 1024;
    constexpr uint BANKS = 4;
    const uint row = threadgroup_position_in_grid.y;
    const uint N_max = uint(block_scores_shape[1]);
    const uint out_w = uint(meta[0]);
    const uint n = uint(meta[1 + row * 2]);
    const uint key_len = uint(meta[2 + row * 2]);
    const uint tail = key_len - n * uint(R);
    const device float* sc = block_scores + size_t(row) * N_max;
    device int* out_tok = tokens + size_t(row) * out_w;

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint bank = sg & (BANKS - 1u);

    threadgroup atomic_uint hist[BANKS][256];
    threadgroup uint merged_hist[256];
    threadgroup uint decided[2];
    threadgroup uint winners[K];
    threadgroup uint sg_t[32];
    threadgroup atomic_uint win_cnt;
    threadgroup atomic_uint tie_cnt;

    uint prefix = 0;
    uint remaining = K;
    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24 - 8 * pass;
        atomic_store_explicit(&hist[tid >> 8][tid & 255u], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint e = tid; e < n; e += TG) {
            const uint k = qsa_order_key(sc[e]);
            if (pass == 0 || (k >> (shift + 8)) == prefix) {
                atomic_fetch_add_explicit(&hist[bank][(k >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 256) {
            uint sum = 0;
            for (uint b = 0; b < BANKS; ++b) {
                sum += atomic_load_explicit(&hist[b][tid], memory_order_relaxed);
            }
            merged_hist[tid] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            uint counts[8];
            uint owned = 0;
            for (uint j = 0; j < 8; ++j) {
                counts[j] = merged_hist[8 * lane + j];
                owned += counts[j];
            }
            const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
            if (above < remaining && remaining <= above + owned) {
                uint acc = above;
                for (int j = 7; j >= 0; --j) {
                    if (acc + counts[j] >= remaining) {
                        decided[0] = (prefix << 8) | (8 * lane + uint(j));
                        decided[1] = remaining - acc;
                        break;
                    }
                    acc += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = decided[0];
        remaining = decided[1];
    }

    const uint threshold = prefix;
    const uint total_ties = merged_hist[threshold & 255u];
    const uint need_ties = remaining;

    if (tid == 0) {
        atomic_store_explicit(&win_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tie_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (total_ties == need_ties) {
        for (uint e = tid; e < n; e += TG) {
            if (qsa_order_key(sc[e]) >= threshold) {
                const uint slot = atomic_fetch_add_explicit(&win_cnt, 1u, memory_order_relaxed);
                if (slot < K) winners[slot] = e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (uint e = tid; e < n; e += TG) {
            if (qsa_order_key(sc[e]) > threshold) {
                const uint slot = atomic_fetch_add_explicit(&win_cnt, 1u, memory_order_relaxed);
                if (slot < K) winners[slot] = e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint num_chunks = (n + TG - 1u) / TG;
        for (int c = int(num_chunks) - 1; c >= 0; --c) {
            if (atomic_load_explicit(&tie_cnt, memory_order_relaxed) >= need_ties) break;
            const uint base = uint(c) * TG;
            const uint e = base + tid;
            const uint is_tie = uint(e < n && qsa_order_key(sc[e]) == threshold);
            const uint st = simd_sum(is_tie);
            if (lane == 0) sg_t[sg] = st;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint v = sg_t[lane];
            const uint after_sg = simd_sum(v) - simd_prefix_inclusive_sum(v);
            const uint after_sg_me = simd_shuffle(after_sg, sg);
            const uint after_lane = simd_sum(is_tie) - simd_prefix_inclusive_sum(is_tie);
            const uint desc_rank_in_chunk = after_sg_me + after_lane;
            const uint prev_ties = atomic_load_explicit(&tie_cnt, memory_order_relaxed);
            if (is_tie && prev_ties + desc_rank_in_chunk < need_ties) {
                const uint slot = atomic_fetch_add_explicit(&win_cnt, 1u, memory_order_relaxed);
                if (slot < K) winners[slot] = e;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                atomic_fetch_add_explicit(&tie_cnt, simd_sum(v), memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Bitonic sort winners[0..K-1] ascending in TG memory.
    for (uint size = 2; size <= K; size <<= 1) {
        for (uint stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < K) {
                const uint ixj = tid ^ stride;
                if (ixj > tid) {
                    const uint a = winners[tid];
                    const uint b = winners[ixj];
                    const bool asc = ((tid & size) == 0);
                    if ((a > b) == asc) {
                        winners[tid] = b;
                        winners[ixj] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < K) {
        const uint blk = winners[tid];
        for (uint r = 0; r < uint(R); ++r) {
            out_tok[tid * uint(R) + r] = int(blk * uint(R) + r);
        }
    }
    if (tid < tail) {
        out_tok[K * R + tid] = int(n * R + tid);
    }
    for (uint t = tail + tid; t < uint(R - 1); t += TG) {
        out_tok[K * R + t] = 0;
    }
"""


def _select_source() -> str:
    epilogue = qsa_fast._DECODE_SELECT_TOKENS_EPILOGUE
    for old, new in (("tokens[", "toks["), ("uint(tail_in[0])", "tail")):
        assert old in epilogue
        epilogue = epilogue.replace(old, new)
    return _SELECT_PROLOGUE + qsa_fast._DECODE_SELECT_RADIX_CORE + epilogue


# Vectorized BF16 split-K attention (vec<T,4> loads when dim stride == 1, bit-identical).
_ATTEND_SOURCE = r"""
    constexpr int PD = D / 32;
    constexpr int D4 = D / 4;
    threadgroup T ks[TT * D];
    threadgroup T vs[TT * D];
    threadgroup vec<T, 4>* ks4 = reinterpret_cast<threadgroup vec<T, 4>*>(ks);
    threadgroup vec<T, 4>* vs4 = reinterpret_cast<threadgroup vec<T, 4>*>(vs);
    const int kvh = threadgroup_position_in_grid.x;
    const int row = threadgroup_position_in_grid.y;
    const int part = threadgroup_position_in_grid.z;
    const int b = row / L, l = row - b * L;
    const int g = simdgroup_index_in_threadgroup;
    const int lane = thread_index_in_simdgroup;
    const int tid = g * 32 + lane;
    const int nthreads = 32 * GQA;
    const int head = kvh * GQA + g;
    const int count = counts[row];
    const int per_part = (count + PARTS - 1) / PARTS;
    const int t0 = part * per_part;
    const int t1 = min(count, t0 + per_part);
    const float sc = scale[0];
    float q[PD];
    for (int i = 0; i < PD; ++i) {
        q[i] = sc * float(queries[b * queries_strides[0] + l * queries_strides[2]
            + head * queries_strides[1] + (lane * PD + i) * queries_strides[3]]);
    }
    float m = -INFINITY, s = 0.0f, o[PD];
    for (int i = 0; i < PD; ++i) o[i] = 0.0f;
    const device int* tl = tokens + row * tokens_shape[1];
    const device T* kbase = keys + b * keys_strides[0] + kvh * keys_strides[1]
        + long(pads[b]) * keys_strides[2];
    const device T* vbase = values + b * values_strides[0] + kvh * values_strides[1]
        + long(pads[b]) * values_strides[2];
    const long ks2 = keys_strides[2];
    const long vs2 = values_strides[2];
    const bool vec_ok = (keys_strides[3] == 1 && values_strides[3] == 1 && (ks2 & 3) == 0 && (vs2 & 3) == 0);
    for (int base = t0; base < t1; base += TT) {
        const int nt = min(TT, t1 - base);
        if (vec_ok) {
            for (int e = tid; e < nt * D4; e += nthreads) {
                const int j = e / D4, u = e - j * D4;
                const long tok = tl[base + j];
                ks4[e] = *reinterpret_cast<const device vec<T, 4>*>(kbase + tok * ks2 + u * 4);
                vs4[e] = *reinterpret_cast<const device vec<T, 4>*>(vbase + tok * vs2 + u * 4);
            }
        } else {
            for (int e = tid; e < nt * D; e += nthreads) {
                const int j = e / D, d = e - j * D;
                const long tok = tl[base + j];
                ks[e] = kbase[tok * ks2 + d * keys_strides[3]];
                vs[e] = vbase[tok * vs2 + d * values_strides[3]];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scs[TT];
        float cm = m;
        for (int j = 0; j < nt; ++j) {
            float dot = 0.0f;
            const int off = j * D + lane * PD;
            for (int i = 0; i < PD; ++i) dot = fma(q[i], float(ks[off + i]), dot);
            scs[j] = simd_sum(dot);
            cm = max(cm, scs[j]);
        }
        const float f = fast::exp(m - cm);
        s *= f;
        for (int i = 0; i < PD; ++i) o[i] *= f;
        for (int j = 0; j < nt; ++j) {
            const float e = fast::exp(scs[j] - cm);
            s += e;
            const int off = j * D + lane * PD;
            for (int i = 0; i < PD; ++i) o[i] = fma(e, float(vs[off + i]), o[i]);
        }
        m = cm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int slot = (row * HEADS + head) * PARTS + part;
    if (lane == 0) {
        pm[slot] = m;
        ps[slot] = s;
    }
    for (int i = 0; i < PD; ++i) po[slot * D + lane * PD + i] = o[i];
"""

# Direct-Q8 (bits=8, group_size=64, GQA=8, D=256) hardware simdgroup_matrix split-K attention.
_ATTEND_Q8_SG_SOURCE = r"""
    constexpr int TT = 16;
    constexpr int DW4 = D / 16;
    constexpr int NTHREADS = 128;

    threadgroup T q_tg[8 * D];
    threadgroup T kv_tg[TT * D];
    threadgroup float s_part[4 * 64];
    threadgroup T p_tg[8 * TT];
    threadgroup float m_tg[8];
    threadgroup float l_tg[8];
    threadgroup float rescale_tg[8];

    const int kvh = threadgroup_position_in_grid.x;
    const int row = threadgroup_position_in_grid.y;
    const int part = threadgroup_position_in_grid.z;
    const int b = row / L, l = row - b * L;
    const int sg = simdgroup_index_in_threadgroup;
    const int lane = thread_index_in_simdgroup;
    const int tid = sg * 32 + lane;
    const int qid = lane >> 2;
    const int my_row = (qid & 4) | ((lane >> 1) & 3);

    const int count = counts[row];
    const int per_part = (count + PARTS - 1) / PARTS;
    const int t0 = part * per_part;
    const int t1 = min(count, t0 + per_part);

    const float sc = scale[0];
    for (int e = tid; e < 8 * D; e += NTHREADS) {
        const int g = e / D;
        const int d = e - g * D;
        const int head = kvh * 8 + g;
        q_tg[e] = static_cast<T>(sc * float(queries[b * queries_strides[0] + l * queries_strides[2]
            + head * queries_strides[1] + d * queries_strides[3]]));
    }
    if (tid < 8) {
        m_tg[tid] = -INFINITY;
        l_tg[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> o_acc[8];
    for (int c = 0; c < 8; ++c) o_acc[c] = simdgroup_matrix<float, 8, 8>(0.0f);

    const device int* tl = tokens + row * tokens_shape[1];
    const long pad = long(pads[b]);
    const device uint* kw_base = k_w + b * k_w_strides[0] + kvh * k_w_strides[1] + pad * k_w_strides[2];
    const device T* ks_base = k_s + b * k_s_strides[0] + kvh * k_s_strides[1] + pad * k_s_strides[2];
    const device T* kb_base = k_b + b * k_b_strides[0] + kvh * k_b_strides[1] + pad * k_b_strides[2];
    const device uint* vw_base = v_w + b * v_w_strides[0] + kvh * v_w_strides[1] + pad * v_w_strides[2];
    const device T* vs_base = v_s + b * v_s_strides[0] + kvh * v_s_strides[1] + pad * v_s_strides[2];
    const device T* vb_base = v_b + b * v_b_strides[0] + kvh * v_b_strides[1] + pad * v_b_strides[2];
    const long kw_s2 = k_w_strides[2], ks_s2 = k_s_strides[2], kb_s2 = k_b_strides[2];
    const long vw_s2 = v_w_strides[2], vs_s2 = v_s_strides[2], vb_s2 = v_b_strides[2];
    const int s_col_blk = sg >> 1;
    const int s_k_half = sg & 1;

    for (int base = t0; base < t1; base += TT) {
        const int nt = min(TT, t1 - base);
        threadgroup vec<T, 4>* kv4 = reinterpret_cast<threadgroup vec<T, 4>*>(kv_tg);
        for (int e = tid; e < nt * DW4; e += NTHREADS) {
            const int j = e / DW4;
            const int u4 = e - j * DW4;
            const int grp = u4 >> 2;
            const long tok = tl[base + j];
            const uint4 kw = *reinterpret_cast<const device uint4*>(kw_base + tok * kw_s2 + u4 * 4);
            const float kscale = float(ks_base[tok * ks_s2 + grp]);
            const float kbias = float(kb_base[tok * kb_s2 + grp]);
            const int dst4 = j * (D / 4) + u4 * 4;
            const uint w0 = kw.x, w1 = kw.y, w2 = kw.z, w3 = kw.w;
            kv4[dst4 + 0] = vec<T, 4>(fma(float4(w0 & 0xFFu, (w0 >> 8) & 0xFFu, (w0 >> 16) & 0xFFu, w0 >> 24), kscale, kbias));
            kv4[dst4 + 1] = vec<T, 4>(fma(float4(w1 & 0xFFu, (w1 >> 8) & 0xFFu, (w1 >> 16) & 0xFFu, w1 >> 24), kscale, kbias));
            kv4[dst4 + 2] = vec<T, 4>(fma(float4(w2 & 0xFFu, (w2 >> 8) & 0xFFu, (w2 >> 16) & 0xFFu, w2 >> 24), kscale, kbias));
            kv4[dst4 + 3] = vec<T, 4>(fma(float4(w3 & 0xFFu, (w3 >> 8) & 0xFFu, (w3 >> 16) & 0xFFu, w3 >> 24), kscale, kbias));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> s_mat = simdgroup_matrix<float, 8, 8>(0.0f);
        if (s_col_blk * 8 < nt) {
            const int k0 = s_k_half * 128;
            for (int k = k0; k < k0 + 128; k += 8) {
                simdgroup_matrix<T, 8, 8> qa, kb;
                simdgroup_load(qa, q_tg + k, D, ulong2(0, 0), false);
                simdgroup_load(kb, kv_tg + (s_col_blk * 8) * D + k, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_mat, qa, kb, s_mat);
            }
        }
        simdgroup_store(s_mat, s_part + sg * 64, 8, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const int r = sg * 2 + (lane >> 4);
            const int c = lane & 15;
            const int blk = c >> 3;
            const int c_in = c & 7;
            float sv = -INFINITY;
            if (c < nt) {
                sv = s_part[(blk * 2) * 64 + r * 8 + c_in] + s_part[(blk * 2 + 1) * 64 + r * 8 + c_in];
            }
            float row_max = sv;
            row_max = max(row_max, simd_shuffle_xor(row_max, 8));
            row_max = max(row_max, simd_shuffle_xor(row_max, 4));
            row_max = max(row_max, simd_shuffle_xor(row_max, 2));
            row_max = max(row_max, simd_shuffle_xor(row_max, 1));
            const float old_m = m_tg[r];
            const float new_m = max(old_m, row_max);
            const float f = (old_m == -INFINITY) ? 0.0f : fast::exp(old_m - new_m);
            const float p = (c < nt) ? fast::exp(sv - new_m) : 0.0f;
            float row_sum = p;
            row_sum += simd_shuffle_xor(row_sum, 8);
            row_sum += simd_shuffle_xor(row_sum, 4);
            row_sum += simd_shuffle_xor(row_sum, 2);
            row_sum += simd_shuffle_xor(row_sum, 1);
            p_tg[r * TT + c] = static_cast<T>(p);
            if (c == 0) {
                m_tg[r] = new_m;
                l_tg[r] = l_tg[r] * f + row_sum;
                rescale_tg[r] = f;
            }
        }

        for (int e = tid; e < nt * DW4; e += NTHREADS) {
            const int j = e / DW4;
            const int u4 = e - j * DW4;
            const int grp = u4 >> 2;
            const long tok = tl[base + j];
            const uint4 vw = *reinterpret_cast<const device uint4*>(vw_base + tok * vw_s2 + u4 * 4);
            const float vscale = float(vs_base[tok * vs_s2 + grp]);
            const float vbias = float(vb_base[tok * vb_s2 + grp]);
            const int dst4 = j * (D / 4) + u4 * 4;
            const uint w0 = vw.x, w1 = vw.y, w2 = vw.z, w3 = vw.w;
            kv4[dst4 + 0] = vec<T, 4>(fma(float4(w0 & 0xFFu, (w0 >> 8) & 0xFFu, (w0 >> 16) & 0xFFu, w0 >> 24), vscale, vbias));
            kv4[dst4 + 1] = vec<T, 4>(fma(float4(w1 & 0xFFu, (w1 >> 8) & 0xFFu, (w1 >> 16) & 0xFFu, w1 >> 24), vscale, vbias));
            kv4[dst4 + 2] = vec<T, 4>(fma(float4(w2 & 0xFFu, (w2 >> 8) & 0xFFu, (w2 >> 16) & 0xFFu, w2 >> 24), vscale, vbias));
            kv4[dst4 + 3] = vec<T, 4>(fma(float4(w3 & 0xFFu, (w3 >> 8) & 0xFFu, (w3 >> 16) & 0xFFu, w3 >> 24), vscale, vbias));
        }
        if (nt < TT) {
            for (int e = tid + nt * (D / 4); e < TT * (D / 4); e += NTHREADS) {
                kv4[e] = vec<T, 4>(T(0));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float rf = rescale_tg[my_row];
        for (int c = 0; c < 8; ++c) {
            o_acc[c].thread_elements()[0] *= rf;
            o_acc[c].thread_elements()[1] *= rf;
        }
        const int col_base = sg * 64;
        const int k_steps = (nt + 7) / 8;
        for (int ks = 0; ks < k_steps; ++ks) {
            simdgroup_matrix<T, 8, 8> pm;
            simdgroup_load(pm, p_tg + ks * 8, TT, ulong2(0, 0), false);
            for (int c = 0; c < 8; ++c) {
                simdgroup_matrix<T, 8, 8> vm;
                simdgroup_load(vm, kv_tg + (ks * 8) * D + col_base + c * 8, D, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_acc[c], pm, vm, o_acc[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 8) {
        const int slot = (row * HEADS + kvh * 8 + tid) * PARTS + part;
        pm[slot] = m_tg[tid];
        ps[slot] = l_tg[tid];
    }
    const int col_base = sg * 64;
    const long po_base = long((row * HEADS + kvh * 8) * PARTS + part) * D;
    for (int c = 0; c < 8; ++c) {
        simdgroup_store(o_acc[c], po + po_base + col_base + c * 8, PARTS * D, ulong2(0, 0), false);
    }
"""

# Direct-Q8 (bits=8, group_size=64, GQA=8, D=256) hardware simdgroup_matrix prefill attention.
_PREFILL_Q8_SG_SOURCE = r"""
    constexpr int TT = 16;
    constexpr int DW4 = D / 16;
    constexpr int NTHREADS = 128;

    threadgroup T q_tg[8 * D];
    threadgroup T kv_tg[TT * D];
    threadgroup float s_part[4 * 64];
    threadgroup T p_tg[8 * TT];
    threadgroup float m_tg[8];
    threadgroup float l_tg[8];
    threadgroup float rescale_tg[8];
    threadgroup int tile_toks[TT];

    const int kvh = threadgroup_position_in_grid.x;
    const int q_idx = threadgroup_position_in_grid.y;
    const int sg = simdgroup_index_in_threadgroup;
    const int lane = thread_index_in_simdgroup;
    const int tid = sg * 32 + lane;
    const int qid = lane >> 2;
    const int my_row = (qid & 4) | ((lane >> 1) & 3);

    const int abs_q = q_offset[0] + q_idx;
    const int visible = abs_q + 1;
    const int complete = visible / R;
    const int n_blocks = min(complete, KBLK);
    const int tail_start = complete * R;
    const int tail_len = visible - tail_start;
    const int total_toks = n_blocks * R + tail_len;

    const float sc = scale[0];
    for (int e = tid; e < 8 * D; e += NTHREADS) {
        const int g = e / D;
        const int d = e - g * D;
        const int head = kvh * 8 + g;
        q_tg[e] = static_cast<T>(sc * float(queries[head * queries_strides[1]
            + q_idx * queries_strides[2] + d * queries_strides[3]]));
    }
    if (tid < 8) {
        m_tg[tid] = -INFINITY;
        l_tg[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> o_acc[8];
    for (int c = 0; c < 8; ++c) o_acc[c] = simdgroup_matrix<float, 8, 8>(0.0f);

    const device int* blks = selected_blocks + long(q_idx) * KBLK;
    const device uint* kw_base = k_w + kvh * k_w_strides[1];
    const device T* ks_base = k_s + kvh * k_s_strides[1];
    const device T* kb_base = k_b + kvh * k_b_strides[1];
    const device uint* vw_base = v_w + kvh * v_w_strides[1];
    const device T* vs_base = v_s + kvh * v_s_strides[1];
    const device T* vb_base = v_b + kvh * v_b_strides[1];
    const long kw_s2 = k_w_strides[2], ks_s2 = k_s_strides[2], kb_s2 = k_b_strides[2];
    const long vw_s2 = v_w_strides[2], vs_s2 = v_s_strides[2], vb_s2 = v_b_strides[2];
    const int s_col_blk = sg >> 1;
    const int s_k_half = sg & 1;

    for (int base = 0; base < total_toks; base += TT) {
        const int nt = min(TT, total_toks - base);
        if (tid < TT) {
            if (tid < nt) {
                const int pos_in_list = base + tid;
                if (pos_in_list < n_blocks * R) {
                    const int bi = pos_in_list / R;
                    const int br = pos_in_list - bi * R;
                    tile_toks[tid] = blks[bi] * R + br;
                } else {
                    tile_toks[tid] = tail_start + (pos_in_list - n_blocks * R);
                }
            } else {
                tile_toks[tid] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup vec<T, 4>* kv4 = reinterpret_cast<threadgroup vec<T, 4>*>(kv_tg);
        for (int e = tid; e < nt * DW4; e += NTHREADS) {
            const int j = e / DW4;
            const int u4 = e - j * DW4;
            const int grp = u4 >> 2;
            const long tok = tile_toks[j];
            const uint4 kw = *reinterpret_cast<const device uint4*>(kw_base + tok * kw_s2 + u4 * 4);
            const float kscale = float(ks_base[tok * ks_s2 + grp]);
            const float kbias = float(kb_base[tok * kb_s2 + grp]);
            const int dst4 = j * (D / 4) + u4 * 4;
            const uint w0 = kw.x, w1 = kw.y, w2 = kw.z, w3 = kw.w;
            kv4[dst4 + 0] = vec<T, 4>(fma(float4(w0 & 0xFFu, (w0 >> 8) & 0xFFu, (w0 >> 16) & 0xFFu, w0 >> 24), kscale, kbias));
            kv4[dst4 + 1] = vec<T, 4>(fma(float4(w1 & 0xFFu, (w1 >> 8) & 0xFFu, (w1 >> 16) & 0xFFu, w1 >> 24), kscale, kbias));
            kv4[dst4 + 2] = vec<T, 4>(fma(float4(w2 & 0xFFu, (w2 >> 8) & 0xFFu, (w2 >> 16) & 0xFFu, w2 >> 24), kscale, kbias));
            kv4[dst4 + 3] = vec<T, 4>(fma(float4(w3 & 0xFFu, (w3 >> 8) & 0xFFu, (w3 >> 16) & 0xFFu, w3 >> 24), kscale, kbias));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> s_mat = simdgroup_matrix<float, 8, 8>(0.0f);
        if (s_col_blk * 8 < nt) {
            const int k0 = s_k_half * 128;
            for (int k = k0; k < k0 + 128; k += 8) {
                simdgroup_matrix<T, 8, 8> qa, kb;
                simdgroup_load(qa, q_tg + k, D, ulong2(0, 0), false);
                simdgroup_load(kb, kv_tg + (s_col_blk * 8) * D + k, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_mat, qa, kb, s_mat);
            }
        }
        simdgroup_store(s_mat, s_part + sg * 64, 8, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const int r = sg * 2 + (lane >> 4);
            const int c = lane & 15;
            const int blk = c >> 3;
            const int c_in = c & 7;
            float sv = -INFINITY;
            if (c < nt) {
                sv = s_part[(blk * 2) * 64 + r * 8 + c_in] + s_part[(blk * 2 + 1) * 64 + r * 8 + c_in];
            }
            float row_max = sv;
            row_max = max(row_max, simd_shuffle_xor(row_max, 8));
            row_max = max(row_max, simd_shuffle_xor(row_max, 4));
            row_max = max(row_max, simd_shuffle_xor(row_max, 2));
            row_max = max(row_max, simd_shuffle_xor(row_max, 1));
            const float old_m = m_tg[r];
            const float new_m = max(old_m, row_max);
            const float f = (old_m == -INFINITY) ? 0.0f : fast::exp(old_m - new_m);
            const float p = (c < nt) ? fast::exp(sv - new_m) : 0.0f;
            float row_sum = p;
            row_sum += simd_shuffle_xor(row_sum, 8);
            row_sum += simd_shuffle_xor(row_sum, 4);
            row_sum += simd_shuffle_xor(row_sum, 2);
            row_sum += simd_shuffle_xor(row_sum, 1);
            p_tg[r * TT + c] = static_cast<T>(p);
            if (c == 0) {
                m_tg[r] = new_m;
                l_tg[r] = l_tg[r] * f + row_sum;
                rescale_tg[r] = f;
            }
        }

        for (int e = tid; e < nt * DW4; e += NTHREADS) {
            const int j = e / DW4;
            const int u4 = e - j * DW4;
            const int grp = u4 >> 2;
            const long tok = tile_toks[j];
            const uint4 vw = *reinterpret_cast<const device uint4*>(vw_base + tok * vw_s2 + u4 * 4);
            const float vscale = float(vs_base[tok * vs_s2 + grp]);
            const float vbias = float(vb_base[tok * vb_s2 + grp]);
            const int dst4 = j * (D / 4) + u4 * 4;
            const uint w0 = vw.x, w1 = vw.y, w2 = vw.z, w3 = vw.w;
            kv4[dst4 + 0] = vec<T, 4>(fma(float4(w0 & 0xFFu, (w0 >> 8) & 0xFFu, (w0 >> 16) & 0xFFu, w0 >> 24), vscale, vbias));
            kv4[dst4 + 1] = vec<T, 4>(fma(float4(w1 & 0xFFu, (w1 >> 8) & 0xFFu, (w1 >> 16) & 0xFFu, w1 >> 24), vscale, vbias));
            kv4[dst4 + 2] = vec<T, 4>(fma(float4(w2 & 0xFFu, (w2 >> 8) & 0xFFu, (w2 >> 16) & 0xFFu, w2 >> 24), vscale, vbias));
            kv4[dst4 + 3] = vec<T, 4>(fma(float4(w3 & 0xFFu, (w3 >> 8) & 0xFFu, (w3 >> 16) & 0xFFu, w3 >> 24), vscale, vbias));
        }
        if (nt < TT) {
            for (int e = tid + nt * (D / 4); e < TT * (D / 4); e += NTHREADS) {
                kv4[e] = vec<T, 4>(T(0));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float rf = rescale_tg[my_row];
        for (int c = 0; c < 8; ++c) {
            o_acc[c].thread_elements()[0] *= rf;
            o_acc[c].thread_elements()[1] *= rf;
        }
        const int col_base = sg * 64;
        const int k_steps = (nt + 7) / 8;
        for (int ks = 0; ks < k_steps; ++ks) {
            simdgroup_matrix<T, 8, 8> pm;
            simdgroup_load(pm, p_tg + ks * 8, TT, ulong2(0, 0), false);
            for (int c = 0; c < 8; ++c) {
                simdgroup_matrix<T, 8, 8> vm;
                simdgroup_load(vm, kv_tg + (ks * 8) * D + col_base + c * 8, D, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_acc[c], pm, vm, o_acc[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = (l_tg[my_row] == 0.0f) ? 0.0f : (1.0f / l_tg[my_row]);
    const int col_base = sg * 64;
    for (int c = 0; c < 8; ++c) {
        simdgroup_matrix<T, 8, 8> out_t;
        out_t.thread_elements()[0] = static_cast<T>(o_acc[c].thread_elements()[0] * inv_l);
        out_t.thread_elements()[1] = static_cast<T>(o_acc[c].thread_elements()[1] * inv_l);
        simdgroup_store(
            out_t,
            out + (long(q_idx) * HEADS + kvh * 8) * D + col_base + c * 8,
            D,
            ulong2(0, 0),
            false
        );
    }
"""

_COMBINE_SOURCE = r"""
    // TG (row * HEADS + head): 32 lanes, lane owns D/32 dims; parts combined in order.
    constexpr int PD = D / 32;
    const int rh = threadgroup_position_in_grid.x;
    const int lane = thread_index_in_simdgroup;
    float m = -INFINITY;
    for (int p = 0; p < PARTS; ++p) m = max(m, pm[rh * PARTS + p]);
    float s = 0.0f, o[PD];
    for (int i = 0; i < PD; ++i) o[i] = 0.0f;
    for (int p = 0; p < PARTS; ++p) {
        const float mp = pm[rh * PARTS + p];
        const float f = mp == -INFINITY ? 0.0f : fast::exp(mp - m);
        s += f * ps[rh * PARTS + p];
        for (int i = 0; i < PD; ++i) o[i] += f * po[(rh * PARTS + p) * D + lane * PD + i];
    }
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    for (int i = 0; i < PD; ++i) out[rh * D + lane * PD + i] = static_cast<T>(o[i] * inv);
"""


_I8_SCORE_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline uint qsa_order_key(float x) {
    uint u = as_type<uint>(x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

inline uint score_coarse_bin(float x) {
    uint u = as_type<uint>(x);
    if (u == 0u || (u & 0x80000000u) != 0u) return 0u;
    uint exp_sub = u >> 21;
    if (exp_sub < 468u) return 1u;
    uint b = exp_sub - 466u;
    return (b > 255u) ? 255u : b;
}
"""

# Hardware simdgroup_matrix<half, 8, 8> INT8 pooled index scorer + zero-global-atomic part_hist.
_SCORE_I8_SG_SOURCE = r"""
    constexpr uint NSG = 4;
    constexpr uint TG = NSG * 32;
    constexpr uint MT = (L * 4 + 7) / 8;
    constexpr uint BN = 16;
    constexpr uint BPT = NSG * BN;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tg_id = threadgroup_position_in_grid.y;
    const uint num_tg = threadgroups_per_grid.y;
    const uint NMAX = uint(meta[0]);

    threadgroup half q_tg[MT * 8 * 128];
    threadgroup half k_tg[NSG * BN * 32];
    threadgroup float c_tg[NSG * MT * 8 * BN];
    threadgroup atomic_uint tg_hist[L * 256];

    const uint q_rows = uint(L) * 4u;
    for (uint idx = tid; idx < MT * 8u * 128u; idx += TG) {
        const uint d = idx & 127u;
        const uint mr = idx >> 7;
        if (mr < q_rows) {
            const uint l = mr >> 2;
            const uint h = mr & 3u;
            q_tg[idx] = half(float(q[(size_t(h) * uint(L) + l) * 128u + d]));
        } else {
            q_tg[idx] = half(0.0f);
        }
    }
    for (uint idx = tid; idx < uint(L) * 256u; idx += TG) {
        atomic_store_explicit(&tg_hist[idx], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_div = 1.0f / divisor[0];
    uint row_n[L];
    for (uint l = 0; l < uint(L); ++l) row_n[l] = uint(meta[1 + l]);

    threadgroup half* my_k = k_tg + sg * (BN * 32);
    threadgroup float* my_c = c_tg + sg * (MT * 8 * BN);

    const uint blk_local = lane >> 1;
    const uint half_k32 = (lane & 1u) * 16u;
    const uint stride_blk = num_tg * BPT;

    for (uint j_base = tg_id * BPT + sg * BN; j_base < NMAX; j_base += stride_blk) {
        const uint j_valid = min(BN, NMAX - j_base);

        simdgroup_matrix<float, 8, 8> acc[MT][2];
        for (uint mt = 0; mt < MT; ++mt) {
            acc[mt][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[mt][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        const uint my_j = j_base + blk_local;
        const bool ok_j = (my_j < NMAX);

        for (uint kc = 0; kc < 128u; kc += 32u) {
            half4 h0 = half4(0.0h), h1 = half4(0.0h), h2 = half4(0.0h), h3 = half4(0.0h);
            if (ok_j) {
                const uint4 raw = *((const device uint4*)(bank_q + size_t(my_j) * 128u + kc + half_k32));
                h0 = half4(as_type<char4>(raw.x));
                h1 = half4(as_type<char4>(raw.y));
                h2 = half4(as_type<char4>(raw.z));
                h3 = half4(as_type<char4>(raw.w));
            }
            threadgroup half4* kd = reinterpret_cast<threadgroup half4*>(my_k + blk_local * 32u + half_k32);
            kd[0] = h0; kd[1] = h1; kd[2] = h2; kd[3] = h3;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0; ks < 32u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> bk0, bk1;
                simdgroup_load(bk0, my_k + 0u * 32u + ks, 32, ulong2(0, 0), true);
                simdgroup_load(bk1, my_k + 8u * 32u + ks, 32, ulong2(0, 0), true);
                for (uint mt = 0; mt < MT; ++mt) {
                    simdgroup_matrix<half, 8, 8> aq;
                    simdgroup_load(aq, q_tg + (mt * 8u) * 128u + kc + ks, 128, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(acc[mt][0], aq, bk0, acc[mt][0]);
                    simdgroup_multiply_accumulate(acc[mt][1], aq, bk1, acc[mt][1]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint mt = 0; mt < MT; ++mt) {
            simdgroup_store(acc[mt][0], my_c + (mt * 8u) * BN + 0u, BN);
            simdgroup_store(acc[mt][1], my_c + (mt * 8u) * BN + 8u, BN);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < j_valid) {
            const uint j = j_base + lane;
            const float bsc_div = float(bank_s[j]) * inv_div;
            for (uint l = 0; l < uint(L); ++l) {
                if (j >= row_n[l]) {
                    out_scores[size_t(l) * NMAX + j] = 0.0f;
                    continue;
                }
                const uint r0 = l * 4u;
                float a0 = my_c[(r0 + 0u) * BN + lane];
                float a1 = my_c[(r0 + 1u) * BN + lane];
                float a2 = my_c[(r0 + 2u) * BN + lane];
                float a3 = my_c[(r0 + 3u) * BN + lane];
                float total = (a0 > 0.0f ? a0 : 0.0f) + (a1 > 0.0f ? a1 : 0.0f)
                            + (a2 > 0.0f ? a2 : 0.0f) + (a3 > 0.0f ? a3 : 0.0f);
                const float sc = total * bsc_div;
                out_scores[size_t(l) * NMAX + j] = sc;
                const uint bin = score_coarse_bin(sc);
                atomic_fetch_add_explicit(&tg_hist[l * 256u + bin], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(L) * 256u; idx += TG) {
        const uint l = idx >> 8;
        const uint b = idx & 255u;
        part_hist[(size_t(l) * num_tg + tg_id) * 256u + b] = atomic_load_explicit(&tg_hist[idx], memory_order_relaxed);
    }
"""

_FILTER_PART_SOURCE = r"""
    constexpr uint TG = 256;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tg_x = threadgroup_position_in_grid.y;
    const uint num_tg = threadgroups_per_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint NMAX = uint(meta[0]);
    const uint n = uint(meta[1 + row * 2]);

    threadgroup uint tbin_tg;
    threadgroup uint hi_count_tg;
    threadgroup uint eq_count_tg;
    threadgroup uint hist_s[256];

    const uint ntg_hist = uint(part_hist_shape[1]);
    uint bsum = 0u;
    const device uint* ph = part_hist + size_t(row) * ntg_hist * 256u + tid;
    for (uint t = 0; t < ntg_hist; ++t) {
        bsum += ph[t * 256u];
    }
    hist_s[tid] = bsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        uint counts_l[8];
        uint owned = 0u;
        for (uint j = 0; j < 8u; ++j) {
            counts_l[j] = hist_s[8u * lane + j];
            owned += counts_l[j];
        }
        const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
        if (above < uint(K) && uint(K) <= above + owned) {
            uint acc = above;
            for (int j = 7; j >= 0; --j) {
                if (acc + counts_l[j] >= uint(K)) {
                    tbin_tg = 8u * lane + uint(j);
                    hi_count_tg = acc;
                    eq_count_tg = counts_l[j];
                    break;
                }
                acc += counts_l[j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tbin = tbin_tg;
    const uint hi_total = hi_count_tg;
    const uint eq_total = eq_count_tg;

    if (tg_x == 0 && tid == 0) {
        atomic_store_explicit(&row_info[row * 3u + 0u], tbin, memory_order_relaxed);
        atomic_store_explicit(&row_info[row * 3u + 1u], hi_total, memory_order_relaxed);
        atomic_store_explicit(&row_info[row * 3u + 2u], eq_total, memory_order_relaxed);
    }
    if (eq_total > uint(MAX_CAND)) return;

    const device float* sc = scores + size_t(row) * NMAX;
    const uint chunk = (n + num_tg - 1u) / num_tg;
    const uint start = tg_x * chunk;
    const uint end = min(n, start + chunk);

    for (uint e = start + tid; e < end; e += TG) {
        const float v = sc[e];
        const uint b = score_coarse_bin(v);
        if (b > tbin) {
            const uint slot = atomic_fetch_add_explicit(&counts[row * 2u + 0u], 1u, memory_order_relaxed);
            if (slot < uint(K)) {
                atomic_store_explicit(&win_hi[size_t(row) * uint(K) + slot], e, memory_order_relaxed);
            }
        } else if (b == tbin) {
            const uint slot = atomic_fetch_add_explicit(&counts[row * 2u + 1u], 1u, memory_order_relaxed);
            if (slot < uint(MAX_CAND)) {
                atomic_store_explicit(&cand_idx[size_t(row) * uint(MAX_CAND) + slot], e, memory_order_relaxed);
                atomic_store_explicit(&cand_key[size_t(row) * uint(MAX_CAND) + slot], qsa_order_key(v), memory_order_relaxed);
            }
        }
    }
"""

# Final exact top-K + bitonic sort on filtered candidates, with built-in zero-sync overflow fallback!
_FINAL_TOPK_SOURCE = r"""
    constexpr uint TG = 1024;
    constexpr uint BANKS = 4;
    const uint row = threadgroup_position_in_grid.y;
    const uint out_w = uint(meta[0]);
    const uint n = uint(meta[1 + row * 2]);
    const uint key_len = uint(meta[2 + row * 2]);
    const uint tail = key_len - n * uint(R);
    const uint N_max = uint(block_scores_shape[1]);
    device int* out_tok = tokens + size_t(row) * out_w;

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint bank = sg & (BANKS - 1u);

    const uint hi_cnt = row_info[row * 3u + 1u];
    const uint eq_cnt = row_info[row * 3u + 2u];
    const uint need_eq = uint(K) - hi_cnt;

    threadgroup uint winners[K];
    threadgroup atomic_uint hist[BANKS][256];
    threadgroup uint merged_hist[256];
    threadgroup uint decided[2];
    threadgroup atomic_uint win_cnt;
    threadgroup atomic_uint tie_cnt;
    threadgroup uint sg_t[32];

    if (eq_cnt > uint(MAX_CAND)) {
        // Overflow fallback: exact streaming radix select directly over block_scores[row].
        const device float* sc = block_scores + size_t(row) * N_max;
        uint prefix = 0u;
        uint remaining = uint(K);
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - pass * 8u;
            for (uint b = 0u; b < BANKS; ++b) {
                if (tid < 256u) atomic_store_explicit(&hist[b][tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = tid; e < n; e += TG) {
                const uint k = qsa_order_key(sc[e]);
                if (pass == 0u || (k >> (shift + 8u)) == prefix) {
                    atomic_fetch_add_explicit(&hist[bank][(k >> shift) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 256u) {
                uint sum = 0u;
                for (uint b = 0u; b < BANKS; ++b) sum += atomic_load_explicit(&hist[b][tid], memory_order_relaxed);
                merged_hist[tid] = sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                uint counts_l[8];
                uint owned = 0u;
                for (uint j = 0u; j < 8u; ++j) {
                    counts_l[j] = merged_hist[8u * lane + j];
                    owned += counts_l[j];
                }
                const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
                if (above < remaining && remaining <= above + owned) {
                    uint acc = above;
                    for (int j = 7; j >= 0; --j) {
                        if (acc + counts_l[j] >= remaining) {
                            decided[0] = (prefix << 8) | (8u * lane + uint(j));
                            decided[1] = remaining - acc;
                            break;
                        }
                        acc += counts_l[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix = decided[0];
            remaining = decided[1];
        }
        const uint threshold = prefix;
        const uint need_ties = remaining;
        if (tid == 0) {
            atomic_store_explicit(&win_cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(&tie_cnt, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < n; e += TG) {
            if (qsa_order_key(sc[e]) > threshold) {
                const uint slot = atomic_fetch_add_explicit(&win_cnt, 1u, memory_order_relaxed);
                if (slot < uint(K)) winners[slot] = e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint num_chunks = (n + TG - 1u) / TG;
        for (int c = int(num_chunks) - 1; c >= 0; --c) {
            if (atomic_load_explicit(&tie_cnt, memory_order_relaxed) >= need_ties) break;
            const uint base = uint(c) * TG;
            const uint e = base + tid;
            const uint is_tie = uint(e < n && qsa_order_key(sc[e]) == threshold);
            const uint st = simd_sum(is_tie);
            if (lane == 0) sg_t[sg] = st;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint v = sg_t[lane];
            const uint after_sg = simd_sum(v) - simd_prefix_inclusive_sum(v);
            const uint after_sg_me = simd_shuffle(after_sg, sg);
            const uint after_lane = simd_sum(is_tie) - simd_prefix_inclusive_sum(is_tie);
            const uint desc_rank = after_sg_me + after_lane;
            const uint prev_ties = atomic_load_explicit(&tie_cnt, memory_order_relaxed);
            if (is_tie && prev_ties + desc_rank < need_ties) {
                const uint slot = atomic_fetch_add_explicit(&win_cnt, 1u, memory_order_relaxed);
                if (slot < uint(K)) winners[slot] = e;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) atomic_fetch_add_explicit(&tie_cnt, simd_sum(v), memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        if (tid < hi_cnt) {
            winners[tid] = win_hi[size_t(row) * uint(K) + tid];
        }
        if (tid == 0) {
            atomic_store_explicit(&win_cnt, hi_cnt, memory_order_relaxed);
            atomic_store_explicit(&tie_cnt, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (need_eq > 0u) {
            const device uint* c_idx = cand_idx + size_t(row) * uint(MAX_CAND);
            const device uint* c_key = cand_key + size_t(row) * uint(MAX_CAND);

            if (eq_cnt <= need_eq) {
                for (uint i = tid; i < eq_cnt; i += TG) {
                    const uint slot = atomic_fetch_add_explicit(&win_cnt, 1u, memory_order_relaxed);
                    if (slot < uint(K)) winners[slot] = c_idx[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                uint prefix = 0u;
                uint remaining = need_eq;
                for (uint pass = 0u; pass < 4u; ++pass) {
                    const uint shift = 24u - pass * 8u;
                    for (uint b = 0u; b < BANKS; ++b) {
                        if (tid < 256u) atomic_store_explicit(&hist[b][tid], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint i = tid; i < eq_cnt; i += TG) {
                        const uint k = c_key[i];
                        if (pass == 0u || (k >> (shift + 8u)) == prefix) {
                            atomic_fetch_add_explicit(&hist[bank][(k >> shift) & 255u], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 256u) {
                        uint sum = 0u;
                        for (uint b = 0u; b < BANKS; ++b) sum += atomic_load_explicit(&hist[b][tid], memory_order_relaxed);
                        merged_hist[tid] = sum;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        uint counts_l[8];
                        uint owned = 0u;
                        for (uint j = 0u; j < 8u; ++j) {
                            counts_l[j] = merged_hist[8u * lane + j];
                            owned += counts_l[j];
                        }
                        const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
                        if (above < remaining && remaining <= above + owned) {
                            uint acc = above;
                            for (int j = 7; j >= 0; --j) {
                                if (acc + counts_l[j] >= remaining) {
                                    decided[0] = (prefix << 8) | (8u * lane + uint(j));
                                    decided[1] = remaining - acc;
                                    break;
                                }
                                acc += counts_l[j];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    prefix = decided[0];
                    remaining = decided[1];
                }
                const uint threshold = prefix;
                const uint total_ties = merged_hist[threshold & 255u];
                const uint need_ties = remaining;
                for (uint i = tid; i < eq_cnt; i += TG) {
                    if (c_key[i] > threshold) {
                        const uint slot = atomic_fetch_add_explicit(&win_cnt, 1u, memory_order_relaxed);
                        if (slot < uint(K)) winners[slot] = c_idx[i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (need_ties > 0u) {
                    if (total_ties == need_ties) {
                        for (uint i = tid; i < eq_cnt; i += TG) {
                            if (c_key[i] == threshold) {
                                const uint slot = atomic_fetch_add_explicit(&win_cnt, 1u, memory_order_relaxed);
                                if (slot < uint(K)) winners[slot] = c_idx[i];
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    } else {
                        for (uint i = tid; i < eq_cnt; i += TG) {
                            if (c_key[i] == threshold) {
                                const uint tslot = atomic_fetch_add_explicit(&tie_cnt, 1u, memory_order_relaxed);
                                if (tslot < need_ties) {
                                    const uint slot = atomic_fetch_add_explicit(&win_cnt, 1u, memory_order_relaxed);
                                    if (slot < uint(K)) winners[slot] = c_idx[i];
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }
    }

    // Bitonic sort winners[0..K-1] ascending in TG memory.
    for (uint size = 2u; size <= uint(K); size <<= 1) {
        for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
            if (tid < uint(K)) {
                const uint ixj = tid ^ stride;
                if (ixj > tid) {
                    const uint a = winners[tid];
                    const uint b = winners[ixj];
                    const bool asc = ((tid & size) == 0u);
                    if ((a > b) == asc) {
                        winners[tid] = b;
                        winners[ixj] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < uint(K)) {
        const uint blk = winners[tid];
        for (uint r = 0u; r < uint(R); ++r) {
            out_tok[tid * uint(R) + r] = int(blk * uint(R) + r);
        }
    }
    if (tid < tail) {
        out_tok[uint(K) * uint(R) + tid] = int(n * uint(R) + tid);
    }
    for (uint t = tail + tid; t < uint(R - 1); t += TG) {
        out_tok[uint(K) * uint(R) + t] = 0;
    }
"""


_QUANT_I8_BLOCKS_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint blk = threadgroup_position_in_grid.x * 4u + sg;
    const uint N = uint(x_shape[0]);
    if (blk >= N) return;
    const vec<T, 4> xv = *((const device vec<T, 4>*)(x + size_t(blk) * 128u + lane * 4u));
    const float4 fv = float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]));
    const float4 af = metal::abs(fv);
    float amax = metal::max(metal::max(af.x, af.y), metal::max(af.z, af.w));
    amax = simd_max(amax);
    const float sc = metal::max(amax * (1.0f / 127.0f), 1e-8f);
    const float inv = 1.0f / sc;
    const float4 qf = metal::clamp(metal::rint(fv * inv), -127.0f, 127.0f);
    *((device char4*)(out_q + size_t(blk) * 128u + lane * 4u)) = char4(qf);
    if (lane == 0u) out_s[blk] = T(sc);
"""


def quantize_pooled_i8(chunk: mx.array) -> tuple[mx.array, mx.array]:
    """Single-launch symmetric per-block INT8 quantizer for [1, N, 128] BF16/FP16."""
    n = int(chunk.shape[1])
    x2d = chunk.reshape(n, 128)
    ntg = (n + 3) // 4
    q, s = _kernel(
        "omlx_qwen4_qsa_quant_i8_blocks",
        ["x"],
        ["out_q", "out_s"],
        _QUANT_I8_BLOCKS_SOURCE,
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        contiguous=True,
    )(
        inputs=[x2d],
        template=[("T", x2d.dtype)],
        grid=(ntg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n, 128), (n,)],
        output_dtypes=[mx.int8, x2d.dtype],
    )
    return q.reshape(1, n, 128), s.reshape(1, n)


_SCORE_I8_SG_LIVE_SOURCE = (
    _SCORE_I8_SG_SOURCE.replace(
        "    const uint NMAX = uint(meta[0]);\n",
        "    const uint NMAX = uint(meta[0]);\n"
        "    const uint live_l = min(uint(L), uint(live_row_count[0]));\n"
        "    if (live_l == 0u) return;\n"
        "    const uint live_mt = (live_l * 4u + 7u) >> 3;\n",
        1,
    )
    .replace(
        "    const uint q_rows = uint(L) * 4u;",
        "    const uint q_rows = live_l * 4u;",
        1,
    )
    .replace(
        "    for (uint idx = tid; idx < uint(L) * 256u; idx += TG) {\n"
        "        atomic_store_explicit(&tg_hist[idx], 0u, memory_order_relaxed);",
        "    for (uint idx = tid; idx < live_l * 256u; idx += TG) {\n"
        "        atomic_store_explicit(&tg_hist[idx], 0u, memory_order_relaxed);",
        1,
    )
    .replace(
        "                for (uint mt = 0; mt < MT; ++mt) {\n"
        "                    simdgroup_matrix<half, 8, 8> aq;",
        "                for (uint mt = 0; mt < MT; ++mt) {\n"
        "                    if (mt >= live_mt) continue;\n"
        "                    simdgroup_matrix<half, 8, 8> aq;",
        1,
    )
    .replace(
        "        for (uint mt = 0; mt < MT; ++mt) {\n"
        "            simdgroup_store(acc[mt][0],",
        "        for (uint mt = 0; mt < MT; ++mt) {\n"
        "            if (mt >= live_mt) continue;\n"
        "            simdgroup_store(acc[mt][0],",
        1,
    )
    .replace(
        "            for (uint l = 0; l < uint(L); ++l) {\n"
        "                if (j >= row_n[l]) {",
        "            for (uint l = 0; l < uint(L); ++l) {\n"
        "                if (l >= live_l) continue;\n"
        "                if (j >= row_n[l]) {",
        1,
    )
    .replace(
        "    for (uint idx = tid; idx < uint(L) * 256u; idx += TG) {\n"
        "        const uint l = idx >> 8;",
        "    for (uint idx = tid; idx < live_l * 256u; idx += TG) {\n"
        "        const uint l = idx >> 8;",
        1,
    )
)


def _kernel(
    name,
    inputs,
    outputs,
    source,
    header="",
    contiguous=True,
    atomic_outputs=False,
    row=None,
    live_source=None,
    rows_fn=None,
):
    kernel = _KERNELS.get(name)
    if kernel is None:
        options = dict(
            name=name,
            input_names=inputs,
            output_names=outputs,
            header=header,
            source=source,
            ensure_row_contiguous=contiguous,
            atomic_outputs=atomic_outputs,
        )
        if live_source is not None:
            kernel = live_rows.kernel(live_source=live_source, rows=rows_fn, **options)
        elif row is not None:
            kernel = live_rows.kernel(row=row, rows=rows_fn, **options)
        else:
            kernel = mx.fast.metal_kernel(**options)
        _KERNELS[name] = kernel
    return kernel


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _is_q8_g64_kv(keys, values, dim: int, dtype) -> bool:
    if not (isinstance(keys, (tuple, list)) and isinstance(values, (tuple, list))):
        return False
    if len(keys) != 3 or len(values) != 3 or dim != 256:
        return False
    kw, ks, kb = keys
    vw, vs, vb = values
    return (
        kw.dtype == mx.uint32
        and vw.dtype == mx.uint32
        and kw.shape[-1] == 64
        and vw.shape[-1] == 64
        and ks.shape[-1] == 4
        and kb.shape[-1] == 4
        and vs.shape[-1] == 4
        and vb.shape[-1] == 4
        and ks.dtype == dtype
        and kb.dtype == dtype
        and vs.dtype == dtype
        and vb.dtype == dtype
    )


def sparse_gqa_q8_prefill(
    queries: mx.array,
    keys: tuple[mx.array, mx.array, mx.array],
    values: tuple[mx.array, mx.array, mx.array],
    selected_blocks: mx.array,
    *,
    q_offset: int,
    compress_ratio: int = 4,
    block_topk: int = 512,
    scale: float | None = None,
) -> mx.array | None:
    """Direct-Q8 hardware simdgroup_matrix sparse GQA prefill ``[1, Q, H, D]``."""
    if queries.ndim != 4 or queries.shape[0] != 1:
        return None
    _, heads, q_len, dim = queries.shape
    if not _is_q8_g64_kv(keys, values, dim, queries.dtype):
        return None
    kv_heads = int(keys[0].shape[1])
    if kv_heads <= 0 or heads != kv_heads * 8 or q_len <= 0:
        return None
    if queries.dtype not in (mx.bfloat16, mx.float16):
        return None
    if selected_blocks.shape != (1, q_len, block_topk):
        return None
    if scale is None:
        scale = dim**-0.5
    blks = mx.contiguous(selected_blocks.astype(mx.int32))
    return _kernel(
        "omlx_qwen4_qsa_prefill_q8_sg",
        [
            "queries",
            "k_w",
            "k_s",
            "k_b",
            "v_w",
            "v_s",
            "v_b",
            "selected_blocks",
            "scale",
            "q_offset",
        ],
        ["out"],
        _PREFILL_Q8_SG_SOURCE,
        header=_SIMD_HEADER,
        contiguous=False,
    )(
        inputs=[
            queries,
            keys[0],
            keys[1],
            keys[2],
            values[0],
            values[1],
            values[2],
            blks,
            mx.array([scale], dtype=mx.float32),
            mx.array([int(q_offset)], dtype=mx.int32),
        ],
        template=[
            ("T", queries.dtype),
            ("D", dim),
            ("GS", 64),
            ("HEADS", heads),
            ("R", compress_ratio),
            ("KBLK", block_topk),
        ],
        grid=(kv_heads * 128, q_len, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, q_len, heads, dim)],
        output_dtypes=[queries.dtype],
    )[0]


def batched_rows_attention(
    index_queries: mx.array,
    pooled: mx.array,
    queries: mx.array,
    keys: mx.array | tuple[mx.array, mx.array, mx.array],
    values: mx.array | tuple[mx.array, mx.array, mx.array],
    paddings: list[int],
    width: int,
    *,
    compress_ratio: int,
    block_topk: int,
    scale: float,
    tails: list[int] | None = None,
    pooled_i8: tuple[mx.array, mx.array] | None = None,
) -> mx.array | None:
    """QSA attention ``[B, L, H, D]`` of a left-padded batch (or B=1), or None.

    Accepts BF16/FP16 ``keys``/``values`` arrays OR 8-bit group-64 affine
    ``(w, s, b)`` tuples. Supports arbitrary context lengths (1M+ tokens) via
    streaming 4-bank radix selection.
    """
    batch, heads, length, dim = queries.shape
    is_q8 = isinstance(keys, (tuple, list)) or isinstance(values, (tuple, list))
    if is_q8:
        if not _is_q8_g64_kv(keys, values, dim, queries.dtype):
            return None
        kv_heads = int(keys[0].shape[1])
    else:
        kv_heads = int(keys.shape[1])
    gqa = heads // kv_heads
    if is_q8 and gqa != 8:
        return None
    if dim % 32 or gqa * 32 > 1024 or index_queries.shape[-1] % 32:
        return None
    tails = tails or [0] * len(paddings)
    key_lens = [
        width - pad - tail - length + 1 + r
        for pad, tail in zip(paddings, tails)
        for r in range(length)
    ]
    blocks = [k // compress_ratio for k in key_lens]
    nmax = max(blocks)
    if min(blocks) <= block_topk:
        return None

    rows = batch * length
    index_heads, index_dim = index_queries.shape[1], index_queries.shape[-1]
    use_v2_select = _is_power_of_two(block_topk) and block_topk <= 1024
    per = 1
    if not use_v2_select:
        while per * _SELECT_THREADS < nmax:
            per *= 2
        signature = (block_topk, compress_ratio, per)
        if per > qsa_fast._DECODE_SELECT_MAX_PER_THREAD or signature in _SELECT_FAILED:
            return None
    else:
        signature = None

    # Stage 1 + 2 Fast Path: Hardware simdgroup_matrix INT8 scorer + 40-core parallel filter!
    selected = block_topk * compress_ratio + compress_ratio - 1
    meta = [selected]
    for b_cnt, k_len in zip(blocks, key_lens):
        meta += [b_cnt, k_len]
    use_i8_sg_fast = (
        pooled_i8 is not None
        and batch == 1
        and index_dim == 128
        and index_heads == 4
        and 1 <= length <= 8
        and use_v2_select
        and index_queries.dtype in (mx.bfloat16, mx.float16)
        and int(pooled_i8[0].shape[1]) >= nmax
    )
    if use_i8_sg_fast:
        global _I8_SG_ENGAGED_LOGGED
        if not _I8_SG_ENGAGED_LOGGED:
            _I8_SG_ENGAGED_LOGGED = True
            logger.info(
                "[qsa-batch] M3 INT8 simdgroup_matrix QSA indexer + 40-core parallel top-K engaged (L=%d, nmax=%d, live=%s)",
                length,
                nmax,
                live_rows.active(length),
            )
        bank_q = pooled_i8[0][0, :nmax, :]
        bank_s = pooled_i8[1][0, :nmax]
        ntg_s = min(64, max(1, (nmax + 63) // 64))
        ftg = min(40, max(1, (nmax + 255) // 256))
        max_cand = 4096 if nmax <= 8192 else 8192
        score_meta = mx.array([nmax, *blocks], dtype=mx.int32)
        filt_meta_list = [nmax]
        for b_cnt, k_len in zip(blocks, key_lens):
            filt_meta_list += [b_cnt, k_len]
        filt_meta = mx.array(filt_meta_list, dtype=mx.int32)
        sel_meta = mx.array(meta, dtype=mx.int32)
        scores, part_hist = _kernel(
            "omlx_qwen4_qsa_score_i8_sg",
            ["q", "bank_q", "bank_s", "meta", "divisor"],
            ["out_scores", "part_hist"],
            _SCORE_I8_SG_SOURCE,
            header=_I8_SCORE_HEADER,
            contiguous=True,
            live_source=_SCORE_I8_SG_LIVE_SOURCE,
            rows_fn=live_rows.template_rows("L"),
        )(
            inputs=[
                index_queries,
                bank_q,
                bank_s,
                score_meta,
                mx.array([math.sqrt(index_dim)], dtype=mx.float32),
            ],
            template=[
                ("Q", index_queries.dtype),
                ("S", bank_s.dtype),
                ("L", length),
            ],
            grid=(128, ntg_s, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, nmax), (rows, ntg_s, 256)],
            output_dtypes=[mx.float32, mx.uint32],
        )
        win_hi, c_idx, c_key, _cnts, rinfo = _kernel(
            "omlx_qwen4_qsa_filter_part",
            ["scores", "part_hist", "meta"],
            ["win_hi", "cand_idx", "cand_key", "counts", "row_info"],
            _FILTER_PART_SOURCE,
            header=_I8_SCORE_HEADER,
            contiguous=True,
            atomic_outputs=True,
            row="int(threadgroup_position_in_grid.z)",
            rows_fn=live_rows.grid_rows(2),
        )(
            inputs=[scores, part_hist, filt_meta],
            template=[("K", block_topk), ("MAX_CAND", max_cand)],
            grid=(256, ftg, rows),
            threadgroup=(256, 1, 1),
            output_shapes=[
                (rows, block_topk),
                (rows, max_cand),
                (rows, max_cand),
                (rows, 2),
                (rows, 3),
            ],
            output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32, mx.uint32],
            init_value=0,
        )
        tokens = _kernel(
            "omlx_qwen4_qsa_final_topk",
            ["win_hi", "cand_idx", "cand_key", "row_info", "block_scores", "meta"],
            ["tokens"],
            _FINAL_TOPK_SOURCE,
            header=_I8_SCORE_HEADER,
            contiguous=True,
            row="int(threadgroup_position_in_grid.y)",
            rows_fn=live_rows.grid_rows(1),
        )(
            inputs=[win_hi, c_idx, c_key, rinfo, scores, sel_meta],
            template=[("K", block_topk), ("R", compress_ratio), ("MAX_CAND", max_cand)],
            grid=(_SELECT_THREADS, rows, 1),
            threadgroup=(_SELECT_THREADS, 1, 1),
            output_shapes=[(rows, selected)],
            output_dtypes=[mx.int32],
        )[0]
    else:
        # Stage 1: Block scores (V3B coalesced vec4 for B=1 Qwen4, general strided otherwise).
        use_v3b_score = (
            batch == 1
            and index_dim == 128
            and index_heads == 4
            and 1 <= length <= 8
            and pooled.dtype in (mx.bfloat16, mx.float16)
            and index_queries.dtype == pooled.dtype
            and int(pooled.shape[1]) >= nmax
        )
        if use_v3b_score:
            bps = 2
            tgs = (nmax + 32 * bps - 1) // (32 * bps)
            scores = _kernel(
                "omlx_qwen4_qsa_batch_rows_scores_v3b",
                ["q", "bank", "meta", "divisor"],
                ["out"],
                _SCORE_V3B_SOURCE,
                contiguous=True,
            )(
                inputs=[
                    index_queries,
                    pooled[:, :nmax, :],
                    mx.array([nmax, *blocks], dtype=mx.int32),
                    mx.array([math.sqrt(index_dim)], dtype=mx.float32),
                ],
                template=[
                    ("T", pooled.dtype),
                    ("L", length),
                    ("H", index_heads),
                    ("D", index_dim),
                    ("MAX_L", 8),
                    ("BPS", bps),
                ],
                grid=(tgs * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, nmax)],
                output_dtypes=[mx.float32],
            )[0]
        else:
            scores = _kernel(
                "omlx_qwen4_qsa_batch_rows_scores",
                ["q", "bank", "meta", "divisor"],
                ["out"],
                _SCORE_SOURCE,
                contiguous=False,
            )(
                inputs=[
                    index_queries,
                    pooled,
                    mx.array([nmax, *blocks], dtype=mx.int32),
                    mx.array([math.sqrt(index_dim)], dtype=mx.float32),
                ],
                template=[
                    ("T", pooled.dtype),
                    ("Q", index_queries.dtype),
                    ("B", batch),
                    ("L", length),
                    ("H", index_heads),
                    ("D", index_dim),
                    ("SIMDS", _SCORE_SIMDS),
                ],
                grid=(32 * _SCORE_SIMDS * (-(-nmax // _SCORE_SIMDS)), 1, 1),
                threadgroup=(32 * _SCORE_SIMDS, 1, 1),
                output_shapes=[(rows, nmax)],
                output_dtypes=[mx.float32],
            )[0]

        # Stage 2: Top-K block selection + chronological sort + tail emission.
        if use_v2_select:
            tokens = _kernel(
                "omlx_qwen4_qsa_batch_rows_select_v2",
                ["block_scores", "meta"],
                ["tokens"],
                _SELECT_V2_SOURCE,
                header=qsa_fast._DECODE_SELECT_HEADER,
                contiguous=True,
            )(
                inputs=[scores, mx.array(meta, dtype=mx.int32)],
                template=[("K", block_topk), ("R", compress_ratio)],
                grid=(_SELECT_THREADS, rows, 1),
                threadgroup=(_SELECT_THREADS, 1, 1),
                output_shapes=[(rows, selected)],
                output_dtypes=[mx.int32],
                init_value=0,
            )[0]
        else:
            tokens = _kernel(
                "omlx_qwen4_qsa_batch_rows_select",
                ["block_scores", "meta"],
                ["tokens"],
                _select_source(),
                header=qsa_fast._DECODE_SELECT_HEADER,
            )(
                inputs=[scores, mx.array(meta, dtype=mx.int32)],
                template=[("K", block_topk), ("R", compress_ratio), ("PER", per)],
                grid=(_SELECT_THREADS, rows, 1),
                threadgroup=(_SELECT_THREADS, 1, 1),
                output_shapes=[(rows, selected)],
                output_dtypes=[mx.int32],
                init_value=0,
            )[0]
            if signature not in _SELECT_VALIDATED:
                try:
                    mx.eval(tokens)
                except ValueError:
                    _SELECT_FAILED.add(signature)
                    return None
                _SELECT_VALIDATED.add(signature)

    counts = [
        block_topk * compress_ratio + k - b_cnt * compress_ratio
        for b_cnt, k in zip(blocks, key_lens)
    ]

    # Stage 3: Zero-copy split-K attention (Direct-Q8 simdgroup MMA or vectorized BF16).
    slots = rows * heads * _PARTS
    b1_live = batch == 1
    if is_q8:
        attend_q8 = _kernel(
            "omlx_qwen4_qsa_batch_rows_attend_q8_sg_b1" if b1_live else "omlx_qwen4_qsa_batch_rows_attend_q8_sg",
            [
                "queries",
                "k_w",
                "k_s",
                "k_b",
                "v_w",
                "v_s",
                "v_b",
                "tokens",
                "counts",
                "scale",
                "pads",
            ],
            ["po", "pm", "ps"],
            _ATTEND_Q8_SG_SOURCE,
            header=_SIMD_HEADER,
            contiguous=False,
            row="int(threadgroup_position_in_grid.y)" if b1_live else None,
            rows_fn=live_rows.template_rows("L") if b1_live else None,
        )
        po, pm, ps = attend_q8(
            inputs=[
                queries,
                keys[0],
                keys[1],
                keys[2],
                values[0],
                values[1],
                values[2],
                tokens,
                mx.array(counts, dtype=mx.int32),
                mx.array([scale], dtype=mx.float32),
                mx.array(paddings, dtype=mx.int32),
            ],
            template=[
                ("T", queries.dtype),
                ("D", dim),
                ("HEADS", heads),
                ("PARTS", _PARTS),
                ("L", length),
            ],
            grid=(kv_heads * 128, rows, _PARTS),
            threadgroup=(128, 1, 1),
            output_shapes=[(slots, dim), (slots,), (slots,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    else:
        attend_bf16 = _kernel(
            "omlx_qwen4_qsa_batch_rows_attend_b1" if b1_live else "omlx_qwen4_qsa_batch_rows_attend",
            ["queries", "keys", "values", "tokens", "counts", "scale", "pads"],
            ["po", "pm", "ps"],
            _ATTEND_SOURCE,
            contiguous=False,
            row="int(threadgroup_position_in_grid.y)" if b1_live else None,
            rows_fn=live_rows.template_rows("L") if b1_live else None,
        )
        po, pm, ps = attend_bf16(
            inputs=[
                queries,
                keys,
                values,
                tokens,
                mx.array(counts, dtype=mx.int32),
                mx.array([scale], dtype=mx.float32),
                mx.array(paddings, dtype=mx.int32),
            ],
            template=[
                ("T", queries.dtype),
                ("D", dim),
                ("GQA", gqa),
                ("HEADS", heads),
                ("PARTS", _PARTS),
                ("TT", _TILE),
                ("L", length),
            ],
            grid=(kv_heads * 32, rows * gqa, _PARTS),
            threadgroup=(32, gqa, 1),
            output_shapes=[(slots, dim), (slots,), (slots,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )

    combine_k = _kernel(
        "omlx_qwen4_qsa_batch_rows_combine_b1" if b1_live else "omlx_qwen4_qsa_batch_rows_combine",
        ["po", "pm", "ps"],
        ["out"],
        _COMBINE_SOURCE,
        row="int(threadgroup_position_in_grid.x) / HEADS" if b1_live else None,
        rows_fn=live_rows.template_rows("ROWS") if b1_live else None,
    )
    combine_tmpl = [("T", queries.dtype), ("D", dim), ("PARTS", _PARTS)]
    if b1_live:
        combine_tmpl += [("HEADS", heads), ("ROWS", rows)]
    out = combine_k(
        inputs=[po, pm, ps],
        template=combine_tmpl,
        grid=(rows * heads * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows * heads, dim)],
        output_dtypes=[queries.dtype],
    )[0]
    return out.reshape(batch, length, heads, dim)
