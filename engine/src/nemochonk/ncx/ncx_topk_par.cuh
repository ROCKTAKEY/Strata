// ncx_topk_par.cuh - Cleanroom multi-block ordered parallel exact radix Top-K for long-context DSA decode/verify (CUDA & HIP Wave32).
// Exact ascending index order with lowest-index tie-breaking, bit-identical to k_topk_det_fast.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

namespace ncx {
namespace dsapp {

constexpr int TKP_CHUNK = 4096;
constexpr int TKP_MAX_CHUNKS = 256;
constexpr int TKP_ROW_WORDS = 2048 + 8 + 2 * TKP_MAX_CHUNKS;

template <int PASS>
__global__ void __launch_bounds__(256) k_tkp_hist(
    const float* __restrict__ scores, int stride, int pos_start, uint32_t* __restrict__ scratch) {
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int kv_len = pos_start + t + 1;
    const int end = min((c + 1) * TKP_CHUNK, kv_len);
    const float* s_row = scores + (size_t)t * stride;
    uint32_t* row = scratch + (size_t)t * TKP_ROW_WORDS;
    __shared__ uint32_t s_hist[2048];
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();
    const uint32_t pre = PASS == 0 ? 0u : row[2048];
    for (int j = c * TKP_CHUNK + tid; j < end; j += 256) {
        const uint32_t k = ord_u32(__ldg(s_row + j));
        if constexpr (PASS == 0) atomicAdd(&s_hist[k >> 21], 1u);
        else if constexpr (PASS == 1) { if ((k >> 21) == (pre >> 21)) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u); }
        else { if ((k >> 10) == (pre >> 10)) atomicAdd(&s_hist[k & 0x3FFu], 1u); }
    }
    __syncthreads();
    for (int b = tid; b < 2048; b += 256) {
        const uint32_t cnt = s_hist[b];
        if (cnt) atomicAdd(&row[b], cnt);
    }
}

template <int PASS>
__global__ void __launch_bounds__(256) k_tkp_find(uint32_t* __restrict__ scratch, int topk) {
    const int tid = threadIdx.x;
    uint32_t* row = scratch + (size_t)blockIdx.x * TKP_ROW_WORDS;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_bin, s_rem, s_cnt;
    for (int b = tid; b < 2048; b += 256) { s_hist[b] = row[b]; row[b] = 0u; }
    __syncthreads();
    find_bin_desc<PASS == 2 ? 1024 : 2048>(s_hist, s_grp, tid, PASS == 0 ? (uint32_t)topk : row[2049], s_bin, s_rem, s_cnt);
    if (tid == 0) {
        row[2048] = PASS == 0 ? (s_bin << 21) : (row[2048] | (PASS == 1 ? (s_bin << 10) : s_bin));
        row[2049] = s_rem;
    }
}

__global__ void __launch_bounds__(256) k_tkp_count(
    const float* __restrict__ scores, int stride, int pos_start, uint32_t* __restrict__ scratch) {
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int end = min((c + 1) * TKP_CHUNK, pos_start + t + 1);
    const float* s_row = scores + (size_t)t * stride;
    uint32_t* row = scratch + (size_t)t * TKP_ROW_WORDS;
    const uint32_t thresh = row[2048];
    __shared__ uint32_t s_gt, s_eq;
    if (tid == 0) { s_gt = 0u; s_eq = 0u; }
    __syncthreads();
    uint32_t gt = 0u, eq = 0u;
    for (int j = c * TKP_CHUNK + tid; j < end; j += 256) {
        const uint32_t k = ord_u32(__ldg(s_row + j));
        gt += (uint32_t)(k > thresh);
        eq += (uint32_t)(k == thresh);
    }
    if (gt) atomicAdd(&s_gt, gt);
    if (eq) atomicAdd(&s_eq, eq);
    __syncthreads();
    if (tid == 0) { row[2056 + c] = s_gt; row[2056 + TKP_MAX_CHUNKS + c] = s_eq; }
}

__global__ void __launch_bounds__(256) k_tkp_scan(uint32_t* __restrict__ scratch, int chunks) {
    const int tid = threadIdx.x;
    uint32_t* row = scratch + (size_t)blockIdx.x * TKP_ROW_WORDS;
    __shared__ uint32_t s_gt[TKP_MAX_CHUNKS], s_eq[TKP_MAX_CHUNKS];
    if (tid < chunks) { s_gt[tid] = row[2056 + tid]; s_eq[tid] = row[2056 + TKP_MAX_CHUNKS + tid]; }
    __syncthreads();
    if (tid == 0) {
        const uint32_t need = row[2049];
        uint32_t out = 0u, ties = 0u;
        for (int c = 0; c < chunks; ++c) {
            const uint32_t g = s_gt[c], q = s_eq[c];
            s_gt[c] = out;
            s_eq[c] = ties;
            out += g + (ties < need ? min(q, need - ties) : 0u);
            ties += q;
        }
    }
    __syncthreads();
    if (tid < chunks) { row[2056 + tid] = s_gt[tid]; row[2056 + TKP_MAX_CHUNKS + tid] = s_eq[tid]; }
}

template<int CompactChunk>
__global__ void __launch_bounds__(256) k_tkp_emit(
    const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk,
    const uint32_t* __restrict__ scratch) {
    constexpr int tile = CompactChunk ? CompactChunk : TKP_CHUNK;
    constexpr int EPT = tile / 256;
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kv_len = pos_start + t + 1;
    const float* s_row = scores + (size_t)t * stride;
    const uint32_t* row = scratch + (size_t)t * TKP_ROW_WORDS;
    int32_t* dst = topk_out + (size_t)t * topk;
    const uint32_t thresh = row[2048], need = row[2049];
    uint32_t out0, ties0;
    if constexpr (CompactChunk) {
        // Every wave scans the same short list of preceding chunks.
        // All wave lanes take part, including lanes beyond the last chunk.
        unsigned larger = 0, tied = 0;
        for (int i = lane; i < c; i += 32) {
            larger += row[2056 + i];
            tied += row[2056 + TKP_MAX_CHUNKS + i];
        }
        ties0 = __shfl_sync(0xffffffffu, warp_inc_scan(tied, lane), 31);
        out0 = __shfl_sync(0xffffffffu, warp_inc_scan(larger, lane), 31) + min(ties0, need);
    } else {
        out0 = row[2056 + c];
        ties0 = row[2056 + TKP_MAX_CHUNKS + c];
    }
    __shared__ uint32_t s_w[8], s_o[8];
    const int j0 = c * tile + tid * EPT;
    uint32_t sel = 0u, eq = 0u;
    for (int m = 0; m < EPT; ++m) {
        if (j0 + m >= kv_len) break;
        const uint32_t k = ord_u32(__ldg(s_row + j0 + m));
        if (k > thresh) sel |= 1u << m;
        else if (k == thresh) eq |= 1u << m;
    }
    const uint32_t n_eq = (uint32_t)__popc(eq), eq_inc = warp_inc_scan(n_eq, lane);
    if (lane == 31) s_w[warp] = eq_inc;
    __syncthreads();
    uint32_t e = ties0 + eq_inc - n_eq;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) e += s_w[w];
    for (uint32_t q = eq; q && e < need; q &= q - 1u, ++e) sel |= q & (0u - q);
    const uint32_t n_sel = (uint32_t)__popc(sel), sel_inc = warp_inc_scan(n_sel, lane);
    if (lane == 31) s_o[warp] = sel_inc;
    __syncthreads();
    uint32_t o = out0 + sel_inc - n_sel;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) o += s_o[w];
    for (; sel && o < (uint32_t)topk; sel &= sel - 1u, ++o) dst[o] = j0 + (__ffs((int)sel) - 1);
}

#if defined(STRATA_USE_HIP)
// Compact RDNA3, topk = 2048. A row uses four 256-bin histograms
// [0, 1024), three intermediate (prefix, rank) pairs [1024, 1030),
// then the standard threshold, rank and per-chunk counts at 2048+.
// One chunk fits in each half of a packed pair of 16-bit counts.
// One 8-bit radix pass per launch. Each workgroup resolves the previous
// histogram locally before scoring its own chunk. Histograms and prefixes
// occupy separate ranges per pass so that workgroups need no grid barrier.
template<int Pass, int Copies, int Tile>
__global__ void __launch_bounds__(256) k_compact_chunk(
    const float* __restrict__ scores, int stride, int start, uint32_t* __restrict__ scratch) {
    const int chunk = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int lane = tid & 31;
    const float* src = scores + (size_t)t * stride;
    uint32_t* row = scratch + (size_t)t * TKP_ROW_WORDS;
    __shared__ unsigned waves[8], threshold, remain;
    if constexpr (Pass > 0) {
        const unsigned prev = Pass == 1 ? 0u : row[1024 + 2 * (Pass - 2)];
        const unsigned need = Pass == 1 ? 2048u : row[1025 + 2 * (Pass - 2)];
        const unsigned bin = 255u - tid;
        const unsigned count = row[(Pass - 1) * 256 + bin];
        const unsigned inc = warp_inc_scan(count, lane);
        if (lane == 31) waves[tid >> 5] = inc;
        __syncthreads();
        unsigned before = inc - count;
        #pragma unroll
        for (int w = 0; w < 7; ++w) if (w < tid / 32) before += waves[w];
        if (before < need && need <= before + count) {
            threshold = prev | (bin << (32 - 8 * Pass));
            remain = need - before;
        }
        __syncthreads();
        if (tid == 0 && chunk == 0) {
            constexpr int target = Pass == 4 ? 2048 : 1024 + 2 * (Pass - 1);
            row[target] = threshold;
            row[target + 1] = remain;
        }
    }
    const unsigned prefix = Pass == 0 ? 0u : threshold;
    const int end = min((chunk + 1) * Tile, start + t + 1);
    if constexpr (Pass < 4) {
        constexpr unsigned mask = Pass == 0 ? 0u : ~0u << (32 - Pass * 8);
        __shared__ unsigned hist[256 * Copies];
        #pragma unroll
        for (int b = tid; b < 256 * Copies; b += 256) hist[b] = 0u;
        __syncthreads();
        #pragma unroll 4
        for (int j = chunk * Tile + tid; j < end; j += 256) {
            const unsigned k = ord_u32(__ldg(src + j));
            if ((k & mask) == prefix) {
                const unsigned bin = (k >> (24 - Pass * 8)) & 255u;
                atomicAdd(&hist[bin * Copies + (tid & (Copies - 1))], 1u);
            }
        }
        __syncthreads();
        unsigned total = 0;
        #pragma unroll
        for (int i = 0; i < Copies; ++i) total += hist[tid * Copies + i];
        if (total) atomicAdd(&row[Pass * 256 + tid], total);
    } else {
        unsigned both = 0;
        #pragma unroll 4
        for (int j = chunk * Tile + tid; j < end; j += 256) {
            const unsigned k = ord_u32(__ldg(src + j));
            both += k > prefix ? 65536u : (unsigned)(k == prefix);
        }
        const unsigned inc = warp_inc_scan(both, lane);
        if (lane == 31) waves[tid >> 5] = inc;
        __syncthreads();
        if (!tid) {
            unsigned count = 0;
            for (int i = 0; i < 8; ++i) count += waves[i];
            row[2056 + chunk] = count >> 16;
            row[2056 + TKP_MAX_CHUNKS + chunk] = count & 65535u;
        }
    }
}

// Longer verification windows already supply multiple rows of work.
// Let those blocks cover more keys to reduce histogram and scan traffic.
template<int Tile>
static void launch_compact_chunks(const float* scores, int stride, int32_t* topk_out, int pos_start,
                                  int T, int topk, uint32_t* scratch, cudaStream_t st) {
    static_assert(Tile * TKP_MAX_CHUNKS >= 131072, "scratch must cover every tile");
    const dim3 tiles((stride + Tile - 1) / Tile, T);
    k_compact_chunk<0, 8, Tile><<<tiles, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_compact_chunk<1, 2, Tile><<<tiles, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_compact_chunk<2, 2, Tile><<<tiles, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_compact_chunk<3, 2, Tile><<<tiles, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_compact_chunk<4, 1, Tile><<<tiles, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_tkp_emit<Tile><<<tiles, 256, 0, st>>>(scores, stride, topk_out, pos_start, topk, scratch);
}
#endif

static bool launch_topk_par(
    const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk,
    uint32_t* scratch, size_t scratch_words, cudaStream_t st) {
    static const bool tkp_on = !std::getenv("NCX_TOPK_PAR") || std::atoi(std::getenv("NCX_TOPK_PAR")) != 0;
    if (!tkp_on) return false;
#if defined(STRATA_USE_HIP)
    // The single-block variants cache at most B * R keys through 32K.
    // Above 48K the streaming variant needs a fourth output tile. Split
    // those long rows across workgroups when scratch is available.
    if (hipgemm::g_compact_i8 && T > 0 && T <= 8 && topk == 2048 &&
        stride == pos_start + T && stride > topk && stride <= 131072) {
        if (stride > 49152 && scratch && scratch_words >= (size_t)T * TKP_ROW_WORDS) {
            cudaMemsetAsync(scratch, 0, (size_t)T * TKP_ROW_WORDS * sizeof(uint32_t), st);
            if (T < 4)
                launch_compact_chunks<1024>(scores, stride, topk_out, pos_start, T, topk, scratch, st);
            else
                launch_compact_chunks<2048>(scores, stride, topk_out, pos_start, T, topk, scratch, st);
            return true;
        }
        if (stride > 65536) return false;  // preserve the no-scratch fallback
        if (stride <= 4096)
            k_compact_stable<1024, 4, 9, 4, true><<<T, 1024, 0, st>>>(scores, stride, topk_out, pos_start);
        else if (stride <= 8192)
            k_compact_stable<1024, 8, 8, 8, true><<<T, 1024, 0, st>>>(scores, stride, topk_out, pos_start);
        else if (stride <= 12288)
            k_compact_stable<1024, 8, 8, 12, true><<<T, 1024, 0, st>>>(scores, stride, topk_out, pos_start);
        else if (stride <= 16384)
            k_compact_stable<1024, 8, 8, 16, true><<<T, 1024, 0, st>>>(scores, stride, topk_out, pos_start);
        else if (stride <= 24576)
            k_compact_stable<1024, 8, 8, 24, true><<<T, 1024, 0, st>>>(scores, stride, topk_out, pos_start);
        else if (stride <= 32768)
            k_compact_stable<1024, 8, 10, 32, true><<<T, 1024, 0, st>>>(scores, stride, topk_out, pos_start);
        else
            k_compact_stable<1024, 4, 11, 16><<<T, 1024, 0, st>>>(scores, stride, topk_out, pos_start);
        return true;
    }
#endif
    const int chunks = (pos_start + T + TKP_CHUNK - 1) / TKP_CHUNK;
    if (T <= 0 || T > 8 || topk <= 0 || pos_start < 4 * TKP_CHUNK || pos_start < topk || chunks > TKP_MAX_CHUNKS ||
        !scratch || scratch_words < (size_t)T * TKP_ROW_WORDS) return false;
    const dim3 grid(chunks, T);
    cudaMemsetAsync(scratch, 0, (size_t)T * TKP_ROW_WORDS * sizeof(uint32_t), st);
    k_tkp_hist<0><<<grid, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_tkp_find<0><<<T, 256, 0, st>>>(scratch, topk);
    k_tkp_hist<1><<<grid, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_tkp_find<1><<<T, 256, 0, st>>>(scratch, topk);
    k_tkp_hist<2><<<grid, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_tkp_find<2><<<T, 256, 0, st>>>(scratch, topk);
    k_tkp_count<<<grid, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_tkp_scan<<<T, 256, 0, st>>>(scratch, chunks);
    k_tkp_emit<0><<<grid, 256, 0, st>>>(scores, stride, topk_out, pos_start, topk, scratch);
    return true;
}

}  // namespace dsapp
}  // namespace ncx
