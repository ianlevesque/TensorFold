// EXLR8 trellis jobs for prompt rows on the tensor units (after exlr8_projection.metal): exact bf16 tiles, bf16 rows.
#include "../nax.h"

constant constexpr int TF_PR = 32;
constant constexpr int TF_PLD = 128 + 8;
constant constexpr int TF_WLD = 16 + 8;

// One job over up to 32 rows: simdgroup sg's outputs [16 sg, +16) a W^T tile a step; block scales on the fp32 sums.
kernel void tf_exlr8_prompt(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                            const device ulong* bases [[buffer(2)]], const device half* halves [[buffer(3)]],
                            const device char* signs [[buffer(4)]], const device TfExlr8Job* jobs [[buffer(5)]],
                            constant TfExlr8Rows& a [[buffer(6)]], device uchar* Y [[buffer(7)]],
                            const device uint* members [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
                            uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup bfloat xs[TF_PR * TF_PLD];
  threadgroup bfloat ws[8 * 16 * TF_WLD];
  threadgroup float zs[TF_PR * 128];
  // member jobs map their rows; others take rows [32 tg.y, +32) of the window
  const TfExlr8Job j = jobs[tg.x];
  const uint row0 = j.count ? 0u : TF_PR * tg.y, rows = min(j.count ? j.count : a.rows - row0, uint(TF_PR));
  // New codebooks retain FP32 decoded values and activations through the existing fixed-order lane body.
  if (j.k & 65536u) {
    for (uint first = 0; first < rows; first += 16) {
      TfExlr8Rows b = a;
      b.rows = min(16u, rows - first);
      TfExlr8Job q = j;
      const device float* x = X;
      device uchar* y = Y;
      if (j.count) { q.members += first; q.count = b.rows; }
      else {
        x += ulong(row0 + first) * a.x_stride;
        y += ulong(row0 + first) * a.y_stride * (j.raw || a.y_f32 ? 4u : 2u);
      }
      if ((j.k & 0x3FF00u) == 0x10200u) tf_exlr8_job<1, 16>(x, W, bases, halves, signs, b, q, y, members, sg, lane, tid, zs, zs + 16 * 128);
      else tf_exlr8_job<0, 16>(x, W, bases, halves, signs, b, q, y, members, sg, lane, tid, zs, zs + 16 * 128);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }
  const short2 home = tfp::frag_home(ushort(lane));
  threadgroup bfloat* w16 = ws + sg * 16 * TF_WLD;
  tfp::frag<float> total[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
  for (uint ib = 0; ib < j.blocks; ++ib) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < TF_PR * 128; i += 256) {
      const uint rr = i / 128;
      const ulong xr = j.count ? members[j.members + rr] >> 16 : row0 + rr;
      xs[rr * TF_PLD + i % 128] = rr < rows ? bfloat(X[xr * a.x_stride + j.x_col + ib * 128 + i % 128]) : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uchar* run = W + bases[j.base + ib];
    tfp::frag<float> part[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
    for (uint r = 0; r < 8; ++r) {
      half w[8];
      const device uint* tile = reinterpret_cast<const device uint*>(run + (8 * r + sg) * 32 * j.k);
      switch (j.k) {
        case 2: tf_exlr8_decode<2>(tile, lane, w); break;
        case 3: tf_exlr8_decode<3>(tile, lane, w); break;
        default: tf_exlr8_decode<4>(tile, lane, w); break;
      }
      // the decoded lane's inputs 2q, 2q + 1, 2q + 8, 2q + 9 and outputs c, c + 8 into W^T's 16 x 16 tile
      for (uint n = 0; n < 8; ++n) {
        const uint in = 2 * (lane % 4) + (n & 1) + 8 * ((n >> 1) & 1), out = lane / 4 + 8 * (n >> 2);
        w16[out * TF_WLD + in] = bfloat(float(w[n]));
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tfp::frag<bfloat> wt, x0, x1;
      tfp::frag_get(wt, w16, TF_WLD, 0, 0, home);
      tfp::frag_get_t(x0, xs, TF_PLD, 0, 16 * r, home);
      tfp::frag_get_t(x1, xs, TF_PLD, 16, 16 * r, home);
      tfp::mma_16x32<false, true>(part[0], part[1], wt, x0, x1);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float s = j.in_scale == TF_NONE ? 1.0f : float(halves[j.in_scale + ib]);
    for (uint h = 0; h < 2; ++h)
      for (short e = 0; e < 8; ++e) total[h][e] = fma(s, part[h][e], total[h][e]);
  }
  for (uint h = 0; h < 2; ++h)
    for (short e = 0; e < 8; ++e) {
      const uint out = 16 * sg + home.y + (e >> 2) * 8, row = 16 * h + home.x + TF_COL(e);
      zs[row * 128 + out] = total[h][e];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = sg; i < rows; i += 8) {
    float v[4];
    for (uint q = 0; q < 4; ++q) v[q] = zs[i * 128 + lane + 32 * q];
    const ulong row = ulong(j.count ? members[j.members + i] & 0xFFFFu : row0 + i) * a.y_stride + j.y_col;
    if (j.raw) {
      for (uint q = 0; q < 4; ++q) reinterpret_cast<device float*>(Y)[row + lane + 32 * q] = v[q];
      continue;
    }
    tf_exlr8_fwht(v, lane);
    const float block = j.out_block == TF_NONE ? 1.0f : float(halves[j.out_block]);
    for (uint q = 0; q < 4; ++q) {
      const uint c = lane + 32 * q;
      float scale = block * 0.0078125f;
      if (j.out_scale != TF_NONE) scale *= float(halves[j.out_scale + c]);
      if (j.out_sign != TF_NONE) scale *= float(signs[j.out_sign + c]);
      tf_exlr8_store(Y, row + c, v[q] * scale, a.y_f32);
    }
  }
}

#ifndef TF_SIMD_FRAGS
// Direct register permutation from lane's 8 decoded weights into M5 NAX frag_home(lane): 0 threadgroup stores/loads/barriers.
template <typename WT>
inline tfp::frag<bfloat> tf_exlr8_nax_wt(thread const WT (&w)[8], short2 home, uint lane, float w_scale = 1.0f) {
  const ushort sA = ushort((home.y << 2) | ((lane & 1u) << 1));
  const ushort sB = sA | 1u;
  const uint p00 = as_type<uint>(bfloat2(bfloat(float(w[0]) * w_scale), bfloat(float(w[1]) * w_scale)));
  const uint p01 = as_type<uint>(bfloat2(bfloat(float(w[2]) * w_scale), bfloat(float(w[3]) * w_scale)));
  const uint p10 = as_type<uint>(bfloat2(bfloat(float(w[4]) * w_scale), bfloat(float(w[5]) * w_scale)));
  const uint p11 = as_type<uint>(bfloat2(bfloat(float(w[6]) * w_scale), bfloat(float(w[7]) * w_scale)));
  const uint a00 = simd_shuffle(p00, sA), a01 = simd_shuffle(p01, sA);
  const uint b00 = simd_shuffle(p00, sB), b01 = simd_shuffle(p01, sB);
  const uint a10 = simd_shuffle(p10, sA), a11 = simd_shuffle(p11, sA);
  const uint b10 = simd_shuffle(p10, sB), b11 = simd_shuffle(p11, sB);
  const bool hi_k = (lane & 8u) != 0u;
  const bfloat2 e01 = as_type<bfloat2>(hi_k ? a01 : a00);
  const bfloat2 e23 = as_type<bfloat2>(hi_k ? b01 : b00);
  const bfloat2 e45 = as_type<bfloat2>(hi_k ? a11 : a10);
  const bfloat2 e67 = as_type<bfloat2>(hi_k ? b11 : b10);
  return tfp::frag<bfloat>{e01.x, e01.y, e23.x, e23.y, e45.x, e45.y, e67.x, e67.y};
}

// 16-row M5 NAX Tensor Unit kernel for 2..16-row verify/decode experts and 4..16-row shared experts (0 32-row padding waste!).
constant constexpr int TF_PR16 = 16;
kernel void tf_exlr8_prompt_nax16(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                                  const device ulong* bases [[buffer(2)]], const device half* halves [[buffer(3)]],
                                  const device char* signs [[buffer(4)]], const device TfExlr8Job* jobs [[buffer(5)]],
                                  constant TfExlr8Rows& a [[buffer(6)]], device uchar* Y [[buffer(7)]],
                                  const device uint* members [[buffer(8)]], const device half2* pmcgx_lut [[buffer(9)]],
                                  const device short2* pmul1x_lut [[buffer(10)]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
                                  uint2 tg [[threadgroup_position_in_grid]]) {
  (void)pmul1x_lut;
  alignas(16) threadgroup uchar tg_raw[17408];
  threadgroup bfloat* xs = reinterpret_cast<threadgroup bfloat*>(tg_raw);
  threadgroup float* zs = reinterpret_cast<threadgroup float*>(tg_raw);
  const TfExlr8Job j = jobs[tg.x];
  const uint row0 = j.count ? 0u : uint(TF_PR16) * tg.y;
  if (!j.count && row0 >= a.rows) return;
  const uint rows = min(j.count ? j.count : a.rows - row0, uint(TF_PR16));
  const bool pmcgx = (j.k & 0x3FF00u) == 0x10200u;
  const bool pmul1x = (j.k & 0x3FF00u) == 0x10700u;
  const bool v4_pair = pmcgx || pmul1x;
  if ((j.k & 65536u) && !v4_pair) {
    TfExlr8Rows b = a;
    b.rows = rows;
    const device float* x = j.count ? X : X + ulong(row0) * a.x_stride;
    device uchar* y = j.count ? Y : Y + ulong(row0) * a.y_stride * (j.raw || a.y_f32 ? 4u : 2u);
    tf_exlr8_job<0, 16>(x, W, bases, halves, signs, b, j, y, members, sg, lane, tid, zs, zs + 16 * 128);
    return;
  }
  const TfExlr8Lane L = v4_pair ? tf_exlr8_lane(j.k, lane) : TfExlr8Lane{0, 0, 0, 0, 0};
  const uint TB = v4_pair ? 16u * L.h : 32u * j.k;
  const short2 home = tfp::frag_home(ushort(lane));
  const float w_scale = pmul1x ? tf_e8_half(0x1EEEu) : 1.0f;
  tfp::frag<float> total = tfp::frag<float>(0.0f);
  threadgroup uint* m_xr = reinterpret_cast<threadgroup uint*>(tg_raw + 16384);
  threadgroup uint* m_yr = m_xr + 16;
  if (tid < rows) {
    const uint mv = j.count ? members[j.members + tid] : (((row0 + tid) << 16) | (row0 + tid));
    m_xr[tid] = mv >> 16;
    m_yr[tid] = mv & 0xFFFFu;
  }
  const bool vec4_ok = (((a.x_stride | j.x_col) & 3u) == 0u) && ((j.k & 131072u) == 0u);
  const device uchar* run = j.blocks ? W + bases[j.base] : W;
  uint3 next_words = (v4_pair && j.blocks)
      ? tf_exlr8_job_words<1>(reinterpret_cast<const device uint*>(run + sg * TB), lane, L)
      : uint3(0u);
  for (uint ib = 0; ib < j.blocks; ++ib) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (vec4_ok) {
      TF_UNROLL
      for (uint u = 0; u < 2u; ++u) {
        const uint idx4 = tid + 256u * u;
        const uint rr = idx4 >> 5, c4 = (idx4 & 31u) << 2;
        bfloat4 bv = bfloat4(bfloat(0.0f));
        if (rr < rows) {
          const float4 fv = *(const device float4*)(X + ulong(m_xr[rr]) * a.x_stride + j.x_col + ib * 128u + c4);
          bv = bfloat4(bfloat(fv.x), bfloat(fv.y), bfloat(fv.z), bfloat(fv.w));
        }
        *(threadgroup bfloat4*)(xs + rr * TF_PLD + c4) = bv;
      }
    } else {
      for (uint i = tid; i < uint(TF_PR16) * 128; i += 256) {
        const uint rr = i / 128;
        xs[rr * TF_PLD + i % 128] = (rr < rows)
            ? bfloat(tf_exlr8_v4_activation(j.k, X[ulong(m_xr[rr]) * a.x_stride + j.x_col + ib * 128 + i % 128]))
            : bfloat(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uchar* later = ib + 1 < j.blocks ? W + bases[j.base + ib + 1] : run;
    tfp::frag<float> part = tfp::frag<float>(0.0f);
    for (uint rq = 0; rq < 4; ++rq) {
      tfp::frag<bfloat> wt[2];
      TF_UNROLL
      for (uint sub = 0; sub < 2; ++sub) {
        const uint r = 2 * rq + sub;
        if (pmul1x) {
          const uint3 now = next_words;
          next_words = tf_exlr8_job_words<1>(
              reinterpret_cast<const device uint*>((r < 7 ? run + (8 * r + 8) * TB : later) + sg * TB), lane, L);
          float wf[8];
          tf_exlr8_job_unpack<5>(now, lane, j.k, L, wf);
          wt[sub] = tf_exlr8_nax_wt(wf, home, lane, w_scale);
        } else {
          half wh[8];
          if (v4_pair) {
            const uint3 now = next_words;
            next_words = tf_exlr8_job_words<1>(
                reinterpret_cast<const device uint*>((r < 7 ? run + (8 * r + 8) * TB : later) + sg * TB), lane, L);
            tf_exlr8_job_unpack<1>(now, lane, j.k, L, wh, pmcgx_lut);
          } else {
            const device uint* tile = reinterpret_cast<const device uint*>(run + (8 * r + sg) * TB);
            switch (j.k) {
              case 2: tf_exlr8_decode<2>(tile, lane, wh); break;
              case 3: tf_exlr8_decode<3>(tile, lane, wh); break;
              default: tf_exlr8_decode<4>(tile, lane, wh); break;
            }
          }
          wt[sub] = tf_exlr8_nax_wt(wh, home, lane, w_scale);
        }
      }
      tfp::frag<bfloat> x0, x1;
      tfp::frag_get_tg(x0, xs, TF_PLD, 0, 32 * rq, home);
      tfp::frag_get_tg(x1, xs, TF_PLD, 0, 32 * rq + 16, home);
      tfp::mma_16x16x32<false, true>(part, wt[0], wt[1], x0, x1);
    }
    run = later;
    const float s = j.in_scale == TF_NONE ? 1.0f : float(halves[j.in_scale + ib]);
    for (short e = 0; e < 8; ++e) total[e] = fma(s, part[e], total[e]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (short e = 0; e < 8; ++e) {
    const uint out = 16 * sg + home.y + (e >> 2) * 8, row = home.x + TF_COL(e);
    zs[row * 128 + out] = total[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = sg; i < rows; i += 8) {
    float v[4];
    for (uint q = 0; q < 4; ++q) v[q] = zs[i * 128 + lane + 32 * q];
    const ulong row = ulong(m_yr[i]) * a.y_stride + j.y_col;
    if (j.raw) {
      for (uint q = 0; q < 4; ++q) reinterpret_cast<device float*>(Y)[row + lane + 32 * q] = v[q];
      continue;
    }
    tf_exlr8_fwht(v, lane);
    const float block = j.out_block == TF_NONE ? 1.0f : float(halves[j.out_block]);
    for (uint q = 0; q < 4; ++q) {
      const uint c = lane + 32 * q;
      float scale = block * 0.0078125f;
      if (j.out_scale != TF_NONE) scale *= float(halves[j.out_scale + c]);
      if (j.out_sign != TF_NONE) scale *= float(signs[j.out_sign + c]);
      tf_exlr8_store(Y, row + c, v[q] * scale, a.y_f32);
    }
  }
}
#endif

// NAX Tensor Unit prompt projection supporting legacy mcg (K=2..4), EXLR8 v4 pmcgx E4M3 (0x10200u), and pure-register pmul1x-f16 (0x10700u).
kernel void tf_exlr8_prompt_nax(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                                const device ulong* bases [[buffer(2)]], const device half* halves [[buffer(3)]],
                                const device char* signs [[buffer(4)]], const device TfExlr8Job* jobs [[buffer(5)]],
                                constant TfExlr8Rows& a [[buffer(6)]], device uchar* Y [[buffer(7)]],
                                const device uint* members [[buffer(8)]], const device half2* pmcgx_lut [[buffer(9)]],
                                const device short2* pmul1x_lut [[buffer(10)]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
                                uint2 tg [[threadgroup_position_in_grid]]) {
  (void)pmul1x_lut;
#ifndef TF_SIMD_FRAGS
  alignas(16) threadgroup uchar tg_raw[17408];
  threadgroup bfloat* xs = reinterpret_cast<threadgroup bfloat*>(tg_raw);
  threadgroup float* zs = reinterpret_cast<threadgroup float*>(tg_raw);
#else
  alignas(16) threadgroup bfloat xs[TF_PR * TF_PLD];
  alignas(16) threadgroup bfloat ws[8 * 16 * TF_WLD];
  threadgroup float zs[TF_PR * 128];
#endif
  const TfExlr8Job j = jobs[tg.x];
  const uint row0 = j.count ? 0u : TF_PR * tg.y;
  if (!j.count && row0 >= a.rows) return;
  const uint rows = min(j.count ? j.count : a.rows - row0, uint(TF_PR));
  const bool pmcgx = (j.k & 0x3FF00u) == 0x10200u;
  const bool pmul1x = (j.k & 0x3FF00u) == 0x10700u;
  const bool v4_pair = pmcgx || pmul1x;
  if ((j.k & 65536u) && !v4_pair) {
    for (uint first = 0; first < rows; first += 16) {
      TfExlr8Rows b = a;
      b.rows = min(16u, rows - first);
      TfExlr8Job q = j;
      const device float* x = X;
      device uchar* y = Y;
      if (j.count) { q.members += first; q.count = b.rows; }
      else {
        x += ulong(row0 + first) * a.x_stride;
        y += ulong(row0 + first) * a.y_stride * (j.raw || a.y_f32 ? 4u : 2u);
      }
      tf_exlr8_job<0, 16>(x, W, bases, halves, signs, b, q, y, members, sg, lane, tid, zs, zs + 16 * 128);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }
  const TfExlr8Lane L = v4_pair ? tf_exlr8_lane(j.k, lane) : TfExlr8Lane{0, 0, 0, 0, 0};
  const uint TB = v4_pair ? 16u * L.h : 32u * j.k;
  const short2 home = tfp::frag_home(ushort(lane));
  const float w_scale = pmul1x ? tf_e8_half(0x1EEEu) : 1.0f;
#ifdef TF_SIMD_FRAGS
  threadgroup bfloat* w16 = ws + sg * 16 * TF_WLD;
#endif
  tfp::frag<float> total[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
#ifndef TF_SIMD_FRAGS
  threadgroup uint* m_xr = reinterpret_cast<threadgroup uint*>(tg_raw + 16384);
  threadgroup uint* m_yr = m_xr + 32;
#else
  threadgroup uint m_xr[32], m_yr[32];
#endif
  if (tid < rows) {
    const uint mv = j.count ? members[j.members + tid] : (((row0 + tid) << 16) | (row0 + tid));
    m_xr[tid] = mv >> 16;
    m_yr[tid] = mv & 0xFFFFu;
  }
  const bool vec4_ok = (((a.x_stride | j.x_col) & 3u) == 0u) && ((j.k & 131072u) == 0u);
  const device uchar* run = j.blocks ? W + bases[j.base] : W;
  uint3 next_words = (v4_pair && j.blocks)
      ? tf_exlr8_job_words<1>(reinterpret_cast<const device uint*>(run + sg * TB), lane, L)
      : uint3(0u);
  for (uint ib = 0; ib < j.blocks; ++ib) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (vec4_ok) {
      TF_UNROLL
      for (uint u = 0; u < 4u; ++u) {
        const uint idx4 = tid + 256u * u;
        const uint rr = idx4 >> 5, c4 = (idx4 & 31u) << 2;
        bfloat4 bv = bfloat4(bfloat(0.0f));
        if (rr < rows) {
          const float4 fv = *(const device float4*)(X + ulong(m_xr[rr]) * a.x_stride + j.x_col + ib * 128u + c4);
          bv = bfloat4(bfloat(fv.x), bfloat(fv.y), bfloat(fv.z), bfloat(fv.w));
        }
        *(threadgroup bfloat4*)(xs + rr * TF_PLD + c4) = bv;
      }
    } else {
      for (uint i = tid; i < TF_PR * 128; i += 256) {
        const uint rr = i / 128;
        xs[rr * TF_PLD + i % 128] = (rr < rows)
            ? bfloat(tf_exlr8_v4_activation(j.k, X[ulong(m_xr[rr]) * a.x_stride + j.x_col + ib * 128 + i % 128]))
            : bfloat(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uchar* later = ib + 1 < j.blocks ? W + bases[j.base + ib + 1] : run;
    tfp::frag<float> part[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
    for (uint r = 0; r < 8; ++r) {
#ifndef TF_SIMD_FRAGS
      tfp::frag<bfloat> wt;
      if (pmul1x) {
        const uint3 now = next_words;
        next_words = tf_exlr8_job_words<1>(
            reinterpret_cast<const device uint*>((r < 7 ? run + (8 * r + 8) * TB : later) + sg * TB), lane, L);
        float wf[8];
        tf_exlr8_job_unpack<5>(now, lane, j.k, L, wf);
        wt = tf_exlr8_nax_wt(wf, home, lane, w_scale);
      } else {
        half wh[8];
        if (v4_pair) {
          const uint3 now = next_words;
          next_words = tf_exlr8_job_words<1>(
              reinterpret_cast<const device uint*>((r < 7 ? run + (8 * r + 8) * TB : later) + sg * TB), lane, L);
          tf_exlr8_job_unpack<1>(now, lane, j.k, L, wh, pmcgx_lut);
        } else {
          const device uint* tile = reinterpret_cast<const device uint*>(run + (8 * r + sg) * TB);
          switch (j.k) {
            case 2: tf_exlr8_decode<2>(tile, lane, wh); break;
            case 3: tf_exlr8_decode<3>(tile, lane, wh); break;
            default: tf_exlr8_decode<4>(tile, lane, wh); break;
          }
        }
        wt = tf_exlr8_nax_wt(wh, home, lane, w_scale);
      }
      tfp::frag<bfloat> x0, x1;
      tfp::frag_get_tg(x0, xs, TF_PLD, 0, 16 * r, home);
      tfp::frag_get_tg(x1, xs, TF_PLD, 16, 16 * r, home);
      tfp::mma_16x32<false, true>(part[0], part[1], wt, x0, x1);
#else
      half wh[8];
      if (v4_pair) {
        const uint3 now = next_words;
        next_words = tf_exlr8_job_words<1>(
            reinterpret_cast<const device uint*>((r < 7 ? run + (8 * r + 8) * TB : later) + sg * TB), lane, L);
        if (pmul1x) tf_exlr8_job_unpack<5>(now, lane, j.k, L, wh);
        else tf_exlr8_job_unpack<1>(now, lane, j.k, L, wh, pmcgx_lut);
      } else {
        const device uint* tile = reinterpret_cast<const device uint*>(run + (8 * r + sg) * TB);
        switch (j.k) {
          case 2: tf_exlr8_decode<2>(tile, lane, wh); break;
          case 3: tf_exlr8_decode<3>(tile, lane, wh); break;
          default: tf_exlr8_decode<4>(tile, lane, wh); break;
        }
      }
      TF_UNROLL
      for (uint n = 0; n < 8; ++n) {
        const uint in = 2 * (lane % 4) + (n & 1) + 8 * ((n >> 1) & 1), out = lane / 4 + 8 * (n >> 2);
        w16[out * TF_WLD + in] = bfloat(float(wh[n]) * w_scale);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tfp::frag<bfloat> wt, x0, x1;
      tfp::frag_get(wt, w16, TF_WLD, 0, 0, home);
      tfp::frag_get_t(x0, xs, TF_PLD, 0, 16 * r, home);
      tfp::frag_get_t(x1, xs, TF_PLD, 16, 16 * r, home);
      tfp::mma_16x32<false, true>(part[0], part[1], wt, x0, x1);
      simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }
    run = later;
    const float s = j.in_scale == TF_NONE ? 1.0f : float(halves[j.in_scale + ib]);
    for (uint h = 0; h < 2; ++h)
      for (short e = 0; e < 8; ++e) total[h][e] = fma(s, part[h][e], total[h][e]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint h = 0; h < 2; ++h)
    for (short e = 0; e < 8; ++e) {
      const uint out = 16 * sg + home.y + (e >> 2) * 8, row = 16 * h + home.x + TF_COL(e);
      zs[row * 128 + out] = total[h][e];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = sg; i < rows; i += 8) {
    float v[4];
    for (uint q = 0; q < 4; ++q) v[q] = zs[i * 128 + lane + 32 * q];
    const ulong row = ulong(m_yr[i]) * a.y_stride + j.y_col;
    if (j.raw) {
      for (uint q = 0; q < 4; ++q) reinterpret_cast<device float*>(Y)[row + lane + 32 * q] = v[q];
      continue;
    }
    tf_exlr8_fwht(v, lane);
    const float block = j.out_block == TF_NONE ? 1.0f : float(halves[j.out_block]);
    for (uint q = 0; q < 4; ++q) {
      const uint c = lane + 32 * q;
      float scale = block * 0.0078125f;
      if (j.out_scale != TF_NONE) scale *= float(halves[j.out_scale + c]);
      if (j.out_sign != TF_NONE) scale *= float(signs[j.out_sign + c]);
      tf_exlr8_store(Y, row + c, v[q] * scale, a.y_f32);
    }
  }
}

// 64-row NAX prompt projection for both member (33..64-row routed experts) and non-member (shared experts): decodes each weight tile ONCE per 64 rows.
constant constexpr int TF_PR64 = 64;
kernel void tf_exlr8_prompt_nax64(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                                  const device ulong* bases [[buffer(2)]], const device half* halves [[buffer(3)]],
                                  const device char* signs [[buffer(4)]], const device TfExlr8Job* jobs [[buffer(5)]],
                                  constant TfExlr8Rows& a [[buffer(6)]], device uchar* Y [[buffer(7)]],
                                  const device uint* members [[buffer(8)]], const device half2* pmcgx_lut [[buffer(9)]],
                                  const device short2* pmul1x_lut [[buffer(10)]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
                                  uint2 tg [[threadgroup_position_in_grid]]) {
  (void)pmul1x_lut;
#ifndef TF_SIMD_FRAGS
  alignas(16) threadgroup uchar tg_raw[18432];
  threadgroup bfloat* xs = reinterpret_cast<threadgroup bfloat*>(tg_raw);
  threadgroup float* zs = reinterpret_cast<threadgroup float*>(tg_raw);
#else
  alignas(16) threadgroup uchar tg_raw[24576];
  threadgroup bfloat* xs = reinterpret_cast<threadgroup bfloat*>(tg_raw);
  threadgroup bfloat* ws = reinterpret_cast<threadgroup bfloat*>(tg_raw + TF_PR64 * TF_PLD * sizeof(bfloat));
  threadgroup float* zs = reinterpret_cast<threadgroup float*>(tg_raw);
  threadgroup bfloat* w16 = ws + sg * 16 * TF_WLD;
#endif
  const TfExlr8Job j = jobs[tg.x];
  const uint row0 = j.count ? 0u : uint(TF_PR64) * tg.y;
  if (!j.count && row0 >= a.rows) return;
  const uint rows = min(j.count ? j.count : a.rows - row0, uint(TF_PR64));
  const bool pmcgx = (j.k & 0x3FF00u) == 0x10200u;
  const bool pmul1x = (j.k & 0x3FF00u) == 0x10700u;
  const bool v4_pair = pmcgx || pmul1x;
  const TfExlr8Lane L = v4_pair ? tf_exlr8_lane(j.k, lane) : TfExlr8Lane{0, 0, 0, 0, 0};
  const uint TB = v4_pair ? 16u * L.h : 32u * j.k;
  const short2 home = tfp::frag_home(ushort(lane));
  const float w_scale = pmul1x ? tf_e8_half(0x1EEEu) : 1.0f;
  tfp::frag<float> total[4] = {
      tfp::frag<float>(0.0f), tfp::frag<float>(0.0f),
      tfp::frag<float>(0.0f), tfp::frag<float>(0.0f),
  };
#ifndef TF_SIMD_FRAGS
  threadgroup uint* m_xr = reinterpret_cast<threadgroup uint*>(tg_raw + 17408);
  threadgroup uint* m_yr = m_xr + 64;
#else
  threadgroup uint m_xr[64], m_yr[64];
#endif
  if (tid < rows) {
    const uint mv = j.count ? members[j.members + tid] : (((row0 + tid) << 16) | (row0 + tid));
    m_xr[tid] = mv >> 16;
    m_yr[tid] = mv & 0xFFFFu;
  }
  const bool vec4_ok = (((a.x_stride | j.x_col) & 3u) == 0u) && ((j.k & 131072u) == 0u);
  const device uchar* run = j.blocks ? W + bases[j.base] : W;
  uint3 next_words = (v4_pair && j.blocks)
      ? tf_exlr8_job_words<1>(reinterpret_cast<const device uint*>(run + sg * TB), lane, L)
      : uint3(0u);
  for (uint ib = 0; ib < j.blocks; ++ib) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (vec4_ok) {
      TF_UNROLL
      for (uint u = 0; u < 8u; ++u) {
        const uint idx4 = tid + 256u * u;
        const uint rr = idx4 >> 5, c4 = (idx4 & 31u) << 2;
        bfloat4 bv = bfloat4(bfloat(0.0f));
        if (rr < rows) {
          const float4 fv = *(const device float4*)(X + ulong(m_xr[rr]) * a.x_stride + j.x_col + ib * 128u + c4);
          bv = bfloat4(bfloat(fv.x), bfloat(fv.y), bfloat(fv.z), bfloat(fv.w));
        }
        *(threadgroup bfloat4*)(xs + rr * TF_PLD + c4) = bv;
      }
    } else {
      for (uint i = tid; i < uint(TF_PR64) * 128; i += 256) {
        const uint rr = i / 128;
        xs[rr * TF_PLD + i % 128] = (rr < rows)
            ? bfloat(tf_exlr8_v4_activation(j.k, X[ulong(m_xr[rr]) * a.x_stride + j.x_col + ib * 128 + i % 128]))
            : bfloat(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uchar* later = ib + 1 < j.blocks ? W + bases[j.base + ib + 1] : run;
    tfp::frag<float> part[4] = {
        tfp::frag<float>(0.0f), tfp::frag<float>(0.0f),
        tfp::frag<float>(0.0f), tfp::frag<float>(0.0f),
    };
    for (uint r = 0; r < 8; ++r) {
#ifndef TF_SIMD_FRAGS
      tfp::frag<bfloat> wt;
      if (pmul1x) {
        const uint3 now = next_words;
        next_words = tf_exlr8_job_words<1>(
            reinterpret_cast<const device uint*>((r < 7 ? run + (8 * r + 8) * TB : later) + sg * TB), lane, L);
        float wf[8];
        tf_exlr8_job_unpack<5>(now, lane, j.k, L, wf);
        wt = tf_exlr8_nax_wt(wf, home, lane, w_scale);
      } else {
        half wh[8];
        if (v4_pair) {
          const uint3 now = next_words;
          next_words = tf_exlr8_job_words<1>(
              reinterpret_cast<const device uint*>((r < 7 ? run + (8 * r + 8) * TB : later) + sg * TB), lane, L);
          tf_exlr8_job_unpack<1>(now, lane, j.k, L, wh, pmcgx_lut);
        } else {
          const device uint* tile = reinterpret_cast<const device uint*>(run + (8 * r + sg) * TB);
          switch (j.k) {
            case 2: tf_exlr8_decode<2>(tile, lane, wh); break;
            case 3: tf_exlr8_decode<3>(tile, lane, wh); break;
            default: tf_exlr8_decode<4>(tile, lane, wh); break;
          }
        }
        wt = tf_exlr8_nax_wt(wh, home, lane, w_scale);
      }
      tfp::frag<bfloat> x0, x1, x2, x3;
      tfp::frag_get_tg(x0, xs, TF_PLD, 0, 16 * r, home);
      tfp::frag_get_tg(x1, xs, TF_PLD, 16, 16 * r, home);
      tfp::frag_get_tg(x2, xs, TF_PLD, 32, 16 * r, home);
      tfp::frag_get_tg(x3, xs, TF_PLD, 48, 16 * r, home);
      tfp::mma_16x32<false, true>(part[0], part[1], wt, x0, x1);
      tfp::mma_16x32<false, true>(part[2], part[3], wt, x2, x3);
#else
      half wh[8];
      if (v4_pair) {
        const uint3 now = next_words;
        next_words = tf_exlr8_job_words<1>(
            reinterpret_cast<const device uint*>((r < 7 ? run + (8 * r + 8) * TB : later) + sg * TB), lane, L);
        if (pmul1x) tf_exlr8_job_unpack<5>(now, lane, j.k, L, wh);
        else tf_exlr8_job_unpack<1>(now, lane, j.k, L, wh, pmcgx_lut);
      } else {
        const device uint* tile = reinterpret_cast<const device uint*>(run + (8 * r + sg) * TB);
        switch (j.k) {
          case 2: tf_exlr8_decode<2>(tile, lane, wh); break;
          case 3: tf_exlr8_decode<3>(tile, lane, wh); break;
          default: tf_exlr8_decode<4>(tile, lane, wh); break;
        }
      }
      TF_UNROLL
      for (uint n = 0; n < 8; ++n) {
        const uint in = 2 * (lane % 4) + (n & 1) + 8 * ((n >> 1) & 1), out = lane / 4 + 8 * (n >> 2);
        w16[out * TF_WLD + in] = bfloat(float(wh[n]) * w_scale);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tfp::frag<bfloat> wt, x0, x1, x2, x3;
      tfp::frag_get(wt, w16, TF_WLD, 0, 0, home);
      tfp::frag_get_t(x0, xs, TF_PLD, 0, 16 * r, home);
      tfp::frag_get_t(x1, xs, TF_PLD, 16, 16 * r, home);
      tfp::frag_get_t(x2, xs, TF_PLD, 32, 16 * r, home);
      tfp::frag_get_t(x3, xs, TF_PLD, 48, 16 * r, home);
      tfp::mma_16x32<false, true>(part[0], part[1], wt, x0, x1);
      tfp::mma_16x32<false, true>(part[2], part[3], wt, x2, x3);
      simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }
    run = later;
    const float s = j.in_scale == TF_NONE ? 1.0f : float(halves[j.in_scale + ib]);
    for (uint h = 0; h < 4; ++h)
      for (short e = 0; e < 8; ++e) total[h][e] = fma(s, part[h][e], total[h][e]);
  }
  const float block = j.out_block == TF_NONE ? 1.0f : float(halves[j.out_block]);
  for (uint half_batch = 0; half_batch < 2; ++half_batch) {
    const uint base_r = 32 * half_batch;
    if (base_r >= rows) break;
    const uint sub_rows = min(32u, rows - base_r);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < 2; ++h)
      for (short e = 0; e < 8; ++e) {
        const uint out = 16 * sg + home.y + (e >> 2) * 8, row = 16 * h + home.x + TF_COL(e);
        zs[row * 128 + out] = total[2 * half_batch + h][e];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = sg; i < sub_rows; i += 8) {
      float v[4];
      for (uint q = 0; q < 4; ++q) v[q] = zs[i * 128 + lane + 32 * q];
      const ulong row = ulong(m_yr[base_r + i]) * a.y_stride + j.y_col;
      if (j.raw) {
        for (uint q = 0; q < 4; ++q) reinterpret_cast<device float*>(Y)[row + lane + 32 * q] = v[q];
        continue;
      }
      tf_exlr8_fwht(v, lane);
      for (uint q = 0; q < 4; ++q) {
        const uint c = lane + 32 * q;
        float scale = block * 0.0078125f;
        if (j.out_scale != TF_NONE) scale *= float(halves[j.out_scale + c]);
        if (j.out_sign != TF_NONE) scale *= float(signs[j.out_sign + c]);
        tf_exlr8_store(Y, row + c, v[q] * scale, a.y_f32);
      }
    }
  }
}

#ifndef TF_SIMD_FRAGS
// Paired dual-job 16-row M5 NAX kernel: computes (jobs[2*tg.x], jobs[2*tg.x+1]) in one TG, cutting X gathers & barriers in half.
kernel void tf_exlr8_prompt_nax16_pair(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                                       const device ulong* bases [[buffer(2)]], const device half* halves [[buffer(3)]],
                                       const device char* signs [[buffer(4)]], const device TfExlr8Job* jobs [[buffer(5)]],
                                       constant TfExlr8Rows& a [[buffer(6)]], device uchar* Y [[buffer(7)]],
                                       const device uint* members [[buffer(8)]], const device half2* pmcgx_lut [[buffer(9)]],
                                       const device short2* pmul1x_lut [[buffer(10)]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
                                       uint2 tg [[threadgroup_position_in_grid]]) {
  (void)pmul1x_lut;
  alignas(16) threadgroup uchar tg_raw[17408];
  threadgroup bfloat* xs = reinterpret_cast<threadgroup bfloat*>(tg_raw);
  threadgroup float* zs = reinterpret_cast<threadgroup float*>(tg_raw);
  threadgroup uint* m_xr = reinterpret_cast<threadgroup uint*>(tg_raw + 16384);
  threadgroup uint* m_yr = m_xr + 16;

  const TfExlr8Job j0 = jobs[2u * tg.x], j1 = jobs[2u * tg.x + 1u];
  const uint rows = min(j0.count ? j0.count : a.rows, uint(TF_PR16));
  if (rows == 0u || j0.blocks == 0u) return;
  if (tid < rows) {
    const uint mv = j0.count ? members[j0.members + tid] : ((tid << 16) | tid);
    m_xr[tid] = mv >> 16;
    m_yr[tid] = mv & 0xFFFFu;
  }
  const bool pmul0 = (j0.k & 0x3FF00u) == 0x10700u, pmul1 = (j1.k & 0x3FF00u) == 0x10700u;
  const TfExlr8Lane L0 = tf_exlr8_lane(j0.k, lane), L1 = tf_exlr8_lane(j1.k, lane);
  const uint TB0 = 16u * L0.h, TB1 = 16u * L1.h;
  const float ws0 = pmul0 ? tf_e8_half(0x1EEEu) : 1.0f, ws1 = pmul1 ? tf_e8_half(0x1EEEu) : 1.0f;
  const short2 home = tfp::frag_home(ushort(lane));

  tfp::frag<float> total0 = tfp::frag<float>(0.0f), total1 = tfp::frag<float>(0.0f);
  const device uchar* run0 = W + bases[j0.base];
  const device uchar* run1 = W + bases[j1.base];
  uint3 nw0 = tf_exlr8_job_words<1>(reinterpret_cast<const device uint*>(run0 + sg * TB0), lane, L0);
  uint3 nw1 = tf_exlr8_job_words<1>(reinterpret_cast<const device uint*>(run1 + sg * TB1), lane, L1);

  for (uint ib = 0; ib < j0.blocks; ++ib) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (uint u = 0; u < 2u; ++u) {
      const uint idx4 = tid + 256u * u;
      const uint rr = idx4 >> 5, c4 = (idx4 & 31u) << 2;
      bfloat4 bv = bfloat4(bfloat(0.0f));
      if (rr < rows) {
        const float4 fv = *(const device float4*)(X + ulong(m_xr[rr]) * a.x_stride + j0.x_col + ib * 128u + c4);
        bv = bfloat4(bfloat(fv.x), bfloat(fv.y), bfloat(fv.z), bfloat(fv.w));
      }
      *(threadgroup bfloat4*)(xs + rr * TF_PLD + c4) = bv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uchar* lat0 = ib + 1u < j0.blocks ? W + bases[j0.base + ib + 1u] : run0;
    const device uchar* lat1 = ib + 1u < j0.blocks ? W + bases[j1.base + ib + 1u] : run1;
    tfp::frag<float> part0 = tfp::frag<float>(0.0f), part1 = tfp::frag<float>(0.0f);
    for (uint rq = 0; rq < 4u; ++rq) {
      tfp::frag<bfloat> wt0[2], wt1[2];
      TF_UNROLL
      for (uint sub = 0; sub < 2u; ++sub) {
        const uint r = 2u * rq + sub;
        const uint3 now0 = nw0, now1 = nw1;
        nw0 = tf_exlr8_job_words<1>(reinterpret_cast<const device uint*>((r < 7u ? run0 + (8u * r + 8u) * TB0 : lat0) + sg * TB0), lane, L0);
        nw1 = tf_exlr8_job_words<1>(reinterpret_cast<const device uint*>((r < 7u ? run1 + (8u * r + 8u) * TB1 : lat1) + sg * TB1), lane, L1);
        float wf0[8], wf1[8];
        if (pmul0) tf_exlr8_job_unpack<5>(now0, lane, j0.k, L0, wf0);
        else tf_exlr8_job_unpack<1>(now0, lane, j0.k, L0, wf0, pmcgx_lut);
        if (pmul1) tf_exlr8_job_unpack<5>(now1, lane, j1.k, L1, wf1);
        else tf_exlr8_job_unpack<1>(now1, lane, j1.k, L1, wf1, pmcgx_lut);
        wt0[sub] = tf_exlr8_nax_wt(wf0, home, lane, ws0);
        wt1[sub] = tf_exlr8_nax_wt(wf1, home, lane, ws1);
      }
      tfp::frag<bfloat> x0, x1;
      tfp::frag_get_tg(x0, xs, TF_PLD, 0, int(32u * rq), home);
      tfp::frag_get_tg(x1, xs, TF_PLD, 0, int(32u * rq + 16u), home);
      tfp::mma_16x16x32<false, true>(part0, wt0[0], wt0[1], x0, x1);
      tfp::mma_16x16x32<false, true>(part1, wt1[0], wt1[1], x0, x1);
    }
    run0 = lat0;
    run1 = lat1;
    const float s0 = j0.in_scale == TF_NONE ? 1.0f : float(halves[j0.in_scale + ib]);
    const float s1 = j1.in_scale == TF_NONE ? 1.0f : float(halves[j1.in_scale + ib]);
    TF_UNROLL
    for (short e = 0; e < 8; ++e) {
      total0[e] = fma(s0, part0[e], total0[e]);
      total1[e] = fma(s1, part1[e], total1[e]);
    }
  }

  for (uint ji = 0; ji < 2u; ++ji) {
    const TfExlr8Job jb = ji ? j1 : j0;
    const tfp::frag<float> tot = ji ? total1 : total0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (short e = 0; e < 8; ++e) {
      const uint out = 16u * sg + uint(home.y) + uint(e >> 2) * 8u, row = uint(home.x) + uint(TF_COL(e));
      zs[row * 128u + out] = tot[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float block = jb.out_block == TF_NONE ? 1.0f : float(halves[jb.out_block]);
    for (uint i = sg; i < rows; i += 8u) {
      float v[4];
      for (uint q = 0; q < 4u; ++q) v[q] = zs[i * 128u + lane + 32u * q];
      const ulong row = ulong(m_yr[i]) * a.y_stride + jb.y_col;
      if (jb.raw) {
        for (uint q = 0; q < 4u; ++q) reinterpret_cast<device float*>(Y)[row + lane + 32u * q] = v[q];
        continue;
      }
      tf_exlr8_fwht(v, lane);
      for (uint q = 0; q < 4u; ++q) {
        const uint c = lane + 32u * q;
        float scale = block * 0.0078125f;
        if (jb.out_scale != TF_NONE) scale *= float(halves[jb.out_scale + c]);
        if (jb.out_sign != TF_NONE) scale *= float(signs[jb.out_sign + c]);
        tf_exlr8_store(Y, row + c, v[q] * scale, a.y_f32);
      }
    }
  }
}

// Paired dual-job 32-row M5 NAX kernel: computes (jobs[2*tg.x], jobs[2*tg.x+1]) in one TG, cutting X gathers & barriers in half.
kernel void tf_exlr8_prompt_nax_pair(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                                     const device ulong* bases [[buffer(2)]], const device half* halves [[buffer(3)]],
                                     const device char* signs [[buffer(4)]], const device TfExlr8Job* jobs [[buffer(5)]],
                                     constant TfExlr8Rows& a [[buffer(6)]], device uchar* Y [[buffer(7)]],
                                     const device uint* members [[buffer(8)]], const device half2* pmcgx_lut [[buffer(9)]],
                                     const device short2* pmul1x_lut [[buffer(10)]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
                                     uint2 tg [[threadgroup_position_in_grid]]) {
  (void)pmul1x_lut;
  alignas(16) threadgroup uchar tg_raw[18432];
  threadgroup bfloat* xs = reinterpret_cast<threadgroup bfloat*>(tg_raw);
  threadgroup float* zs = reinterpret_cast<threadgroup float*>(tg_raw);
  threadgroup uint* m_xr = reinterpret_cast<threadgroup uint*>(tg_raw + 17408);
  threadgroup uint* m_yr = m_xr + 32;

  const TfExlr8Job j0 = jobs[2u * tg.x], j1 = jobs[2u * tg.x + 1u];
  const uint rows = min(j0.count ? j0.count : a.rows, uint(TF_PR));
  if (rows == 0u || j0.blocks == 0u) return;
  if (tid < rows) {
    const uint mv = j0.count ? members[j0.members + tid] : ((tid << 16) | tid);
    m_xr[tid] = mv >> 16;
    m_yr[tid] = mv & 0xFFFFu;
  }
  const bool pmul0 = (j0.k & 0x3FF00u) == 0x10700u, pmul1 = (j1.k & 0x3FF00u) == 0x10700u;
  const TfExlr8Lane L0 = tf_exlr8_lane(j0.k, lane), L1 = tf_exlr8_lane(j1.k, lane);
  const uint TB0 = 16u * L0.h, TB1 = 16u * L1.h;
  const float ws0 = pmul0 ? tf_e8_half(0x1EEEu) : 1.0f, ws1 = pmul1 ? tf_e8_half(0x1EEEu) : 1.0f;
  const short2 home = tfp::frag_home(ushort(lane));

  tfp::frag<float> total0[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
  tfp::frag<float> total1[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
  const device uchar* run0 = W + bases[j0.base];
  const device uchar* run1 = W + bases[j1.base];
  uint3 nw0 = tf_exlr8_job_words<1>(reinterpret_cast<const device uint*>(run0 + sg * TB0), lane, L0);
  uint3 nw1 = tf_exlr8_job_words<1>(reinterpret_cast<const device uint*>(run1 + sg * TB1), lane, L1);

  for (uint ib = 0; ib < j0.blocks; ++ib) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (uint u = 0; u < 4u; ++u) {
      const uint idx4 = tid + 256u * u;
      const uint rr = idx4 >> 5, c4 = (idx4 & 31u) << 2;
      bfloat4 bv = bfloat4(bfloat(0.0f));
      if (rr < rows) {
        const float4 fv = *(const device float4*)(X + ulong(m_xr[rr]) * a.x_stride + j0.x_col + ib * 128u + c4);
        bv = bfloat4(bfloat(fv.x), bfloat(fv.y), bfloat(fv.z), bfloat(fv.w));
      }
      *(threadgroup bfloat4*)(xs + rr * TF_PLD + c4) = bv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uchar* lat0 = ib + 1u < j0.blocks ? W + bases[j0.base + ib + 1u] : run0;
    const device uchar* lat1 = ib + 1u < j0.blocks ? W + bases[j1.base + ib + 1u] : run1;
    tfp::frag<float> part0[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
    tfp::frag<float> part1[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
    for (uint r = 0; r < 8u; ++r) {
      const uint3 now0 = nw0, now1 = nw1;
      nw0 = tf_exlr8_job_words<1>(reinterpret_cast<const device uint*>((r < 7u ? run0 + (8u * r + 8u) * TB0 : lat0) + sg * TB0), lane, L0);
      nw1 = tf_exlr8_job_words<1>(reinterpret_cast<const device uint*>((r < 7u ? run1 + (8u * r + 8u) * TB1 : lat1) + sg * TB1), lane, L1);
      float wf0[8], wf1[8];
      if (pmul0) tf_exlr8_job_unpack<5>(now0, lane, j0.k, L0, wf0);
      else tf_exlr8_job_unpack<1>(now0, lane, j0.k, L0, wf0, pmcgx_lut);
      if (pmul1) tf_exlr8_job_unpack<5>(now1, lane, j1.k, L1, wf1);
      else tf_exlr8_job_unpack<1>(now1, lane, j1.k, L1, wf1, pmcgx_lut);
      const tfp::frag<bfloat> wt0 = tf_exlr8_nax_wt(wf0, home, lane, ws0);
      const tfp::frag<bfloat> wt1 = tf_exlr8_nax_wt(wf1, home, lane, ws1);
      tfp::frag<bfloat> x0, x1;
      tfp::frag_get_tg(x0, xs, TF_PLD, 0, int(16u * r), home);
      tfp::frag_get_tg(x1, xs, TF_PLD, 16, int(16u * r), home);
      tfp::mma_16x32<false, true>(part0[0], part0[1], wt0, x0, x1);
      tfp::mma_16x32<false, true>(part1[0], part1[1], wt1, x0, x1);
    }
    run0 = lat0;
    run1 = lat1;
    const float s0 = j0.in_scale == TF_NONE ? 1.0f : float(halves[j0.in_scale + ib]);
    const float s1 = j1.in_scale == TF_NONE ? 1.0f : float(halves[j1.in_scale + ib]);
    TF_UNROLL
    for (uint h = 0; h < 2u; ++h) {
      TF_UNROLL
      for (short e = 0; e < 8; ++e) {
        total0[h][e] = fma(s0, part0[h][e], total0[h][e]);
        total1[h][e] = fma(s1, part1[h][e], total1[h][e]);
      }
    }
  }

  for (uint ji = 0; ji < 2u; ++ji) {
    const TfExlr8Job jb = ji ? j1 : j0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < 2u; ++h) {
      const tfp::frag<float> th = ji ? total1[h] : total0[h];
      TF_UNROLL
      for (short e = 0; e < 8; ++e) {
        const uint out = 16u * sg + uint(home.y) + uint(e >> 2) * 8u, row = 16u * h + uint(home.x) + uint(TF_COL(e));
        zs[row * 128u + out] = th[e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float block = jb.out_block == TF_NONE ? 1.0f : float(halves[jb.out_block]);
    for (uint i = sg; i < rows; i += 8u) {
      float v[4];
      for (uint q = 0; q < 4u; ++q) v[q] = zs[i * 128u + lane + 32u * q];
      const ulong row = ulong(m_yr[i]) * a.y_stride + jb.y_col;
      if (jb.raw) {
        for (uint q = 0; q < 4u; ++q) reinterpret_cast<device float*>(Y)[row + lane + 32u * q] = v[q];
        continue;
      }
      tf_exlr8_fwht(v, lane);
      for (uint q = 0; q < 4u; ++q) {
        const uint c = lane + 32u * q;
        float scale = block * 0.0078125f;
        if (jb.out_scale != TF_NONE) scale *= float(halves[jb.out_scale + c]);
        if (jb.out_sign != TF_NONE) scale *= float(signs[jb.out_sign + c]);
        tf_exlr8_store(Y, row + c, v[q] * scale, a.y_f32);
      }
    }
  }
}
#endif
