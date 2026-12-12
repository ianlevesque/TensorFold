// dense.metal's bits for many rows on simdgroup MMA + M5 NAX Tensor Unit prefill GEMM/GLU (rows >= 32).
#include "kimi_common.h"
#if __METAL_VERSION__ >= 400
#include "../nax.h"
#endif

// ls: K slices in each weight and X row (8 for a whole row); slice0: the first slice this launch computes.
struct RowsArgs {
  uint K, N, rows, x_stride, y_stride, w_stride, ls, slice0;
  float beta, lin;
};

constant constexpr uint LD = 40;

// Lane l's two elements of an 8x8 accumulator: row fm, columns fn and fn + 1 (measured on the GPU).
inline uint2 k3_frag_at(uint lane) {
  return uint2((lane >> 4) * 4 + ((lane & 7) >> 1), ((lane >> 3) & 1) * 4 + (lane & 1) * 2);
}

// Blocks 4q..4q+3 of slice s: 64 weight rows (gate then up for a GLU) and 32 X rows, zero past the round's rows/K/N.
inline void k3_slice_stage(threadgroup bfloat* ws, threadgroup bfloat* xs, device const bfloat* W0,
                           device const bfloat* W1, device const bfloat* X, constant RowsArgs& a, uint n0, uint r0,
                           uint s, uint q, uint tid) {
  const uint ks = a.K / a.ls, blocks_s = ks / 8;
  for (uint i = tid; i < 64 * 4; i += 128) {
    const uint row = i / 4, b = i % 4, t = 4 * q + b;
    const uint wrow = (W1 == nullptr || row < 32) ? (n0 + row) : (n0 + row - 32);
    if (wrow < a.N && t < blocks_s) {
      device const bfloat* w = (W1 == nullptr || row < 32) ? (W0 + ulong(wrow) * a.w_stride)
                                                           : (W1 + ulong(wrow) * a.w_stride);
      const device uint2* src = (const device uint2*)(w + (a.ls * t + s) * 8);
      *(threadgroup uint4*)(ws + row * LD + 8 * b) = uint4(src[0], src[1]);
    } else {
      *(threadgroup uint4*)(ws + row * LD + 8 * b) = uint4(0);
    }
  }
  const uint row = tid / 4, b = tid % 4, t = 4 * q + b;
  uint4 xv = uint4(0);
  if (r0 + row < a.rows && t < blocks_s) xv = *(device const uint4*)(X + ulong(r0 + row) * a.x_stride + s * ks + 8 * t);
  *(threadgroup uint4*)(xs + row * LD + 8 * b) = xv;
}

// P[s][r][n] = slice s's chain for 64 weight rows x 32 rows (tg = slice, weight tile, row tile); 2x2 simdgroups.
kernel void k3_slice_mma(device const bfloat* X [[buffer(0)]], device const bfloat* W0 [[buffer(1)]],
                         device const bfloat* W1 [[buffer(2)]], device float* P [[buffer(3)]],
                         constant RowsArgs& a [[buffer(4)]], constant uint& glu [[buffer(5)]],
                         uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat ws[2][64 * LD], xs[2][32 * LD];
  const uint s = a.slice0 + tg.x, n0 = tg.y * (glu ? 32 : 64), r0 = tg.z * 32, sn = sg / 2, sr = sg % 2;
  device const bfloat* w1 = glu ? W1 : nullptr;
  simdgroup_float8x8 acc[4][2];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
  const uint ks = a.K / a.ls, steps = (ks + 31) / 32;
  k3_slice_stage(ws[0], xs[0], W0, w1, X, a, n0, r0, s, 0, tid);
  for (uint q = 0; q < steps; ++q) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q + 1 < steps) k3_slice_stage(ws[(q + 1) & 1], xs[(q + 1) & 1], W0, w1, X, a, n0, r0, s, q + 1, tid);
    const uint kk_end = min(4u, ks / 8 - 4 * q);
    for (uint kk = 0; kk < kk_end; ++kk) {
      simdgroup_bfloat8x8 wa[4], xb[2];
      for (int i = 0; i < 4; ++i) simdgroup_load(wa[i], ws[q & 1] + (32 * sn + 8 * i) * LD + 8 * kk, LD);
      for (int j = 0; j < 2; ++j) simdgroup_load(xb[j], xs[q & 1] + (16 * sr + 8 * j) * LD + 8 * kk, LD, ulong2(0, 0), true);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], wa[i], xb[j], acc[i][j]);
    }
  }
  const uint2 at = k3_frag_at(lane);
  const uint width = glu ? 2 * a.N : a.N;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) {
      const uint wr = 32 * sn + 8 * i + at.x, r = r0 + 16 * sr + 8 * j + at.y;
      const uint local_n = glu ? (wr < 32 ? n0 + wr : n0 + wr - 32) : (n0 + wr);
      if (local_n >= a.N) continue;
      const uint col = glu ? (wr < 32 ? local_n : a.N + local_n) : local_n;
      const auto e = acc[i][j].thread_elements();
      for (uint d = 0; d < 2; ++d)
        if (r + d < a.rows) P[(tg.x * a.rows + r + d) * width + col] = e[d];
    }
}

inline float k3_ptree(device const float* P, uint stride, uint at) {
  float c[8];
  for (uint s = 0; s < 8; ++s) c[s] = P[s * stride + at];
  return ((c[0] + c[1]) + (c[2] + c[3])) + ((c[4] + c[5]) + (c[6] + c[7]));
}

// y[r, n] = the slices' tree of P (bf16 or fp32), or for a GLU situ(bf16(gate tree), bf16(up tree)).
template <typename OutT>
kernel void k3_slice_out(device const float* P [[buffer(0)]], device OutT* Y [[buffer(1)]],
                         constant RowsArgs& a [[buffer(2)]], constant uint& glu [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const uint n = gid.x, r = gid.y;
  if (n >= a.N || r >= a.rows) return;
  const uint width = glu ? 2 * a.N : a.N, stride = a.rows * width;
  const float v = k3_ptree(P, stride, r * width + n);
  if (!glu) {
    Y[r * a.y_stride + n] = OutT(v);
    return;
  }
  const float u = k3_ptree(P, stride, r * width + a.N + n);
  Y[r * a.y_stride + n] = OutT(bfloat(k3_situ(float(bfloat(v)), float(bfloat(u)), a.beta, a.lin)));
}

template [[host_name("k3_slice_out_bf16")]] kernel void k3_slice_out<bfloat>(device const float*, device bfloat*,
    constant RowsArgs&, constant uint&, uint2);
template [[host_name("k3_slice_out_f32")]] kernel void k3_slice_out<float>(device const float*, device float*,
    constant RowsArgs&, constant uint&, uint2);

#if __METAL_VERSION__ >= 400
// M5 NAX Tensor Unit Dense BF16 GEMM (BM=64, BN=128, BK=64; K % 64 == 0) over slice-interleaved W [N, K]:
// W[n, 64t .. 64t+63] is already 128B-contiguous in DRAM; xs[64, 68] stages the 8 X slices once per 128 weight cols.
constant constexpr uint NAX_XLD = 68;

template <typename OutT>
kernel void k3_nax_rows(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                        device OutT* Y [[buffer(2)]], constant RowsArgs& a [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup uchar tg_raw[17408];
  threadgroup bfloat* xs = reinterpret_cast<threadgroup bfloat*>(tg_raw);
  const uint n0 = tg.x * 128u, r0 = tg.y * 64u;
  if (n0 >= a.N || r0 >= a.rows) return;
  const uint sg_m = sg / 4u, sg_n = sg % 4u;
  const uint col0 = n0 + 32u * sg_n, row0 = r0 + 32u * sg_m;
  const uint ks = a.K / 8u, steps_t = a.K / 64u;
  const short2 home = tfp::frag_home(ushort(lane));

  tfp::frag<float> acc[2][2] = {
      {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)},
      {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)},
  };
  const bool active_sg = (col0 < a.N) && (row0 < a.rows);
  const bool full_n = (col0 + 32u <= a.N);

  for (uint t = 0; t < steps_t; ++t) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (uint u = 0; u < 2u; ++u) {
      const uint idx = tid + 256u * u;
      const uint rm = idx >> 3, s = idx & 7u;
      *(threadgroup uint4*)(xs + rm * NAX_XLD + 8u * s) =
          (r0 + rm < a.rows) ? *(device const uint4*)(X + ulong(r0 + rm) * a.x_stride + ulong(s) * ks + 8u * t)
                             : uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active_sg) {
      const uint k_off = 64u * t;
      TF_UNROLL
      for (uint ks16 = 0; ks16 < 64u; ks16 += 16u) {
        tfp::frag<bfloat> x0, x1, w0, w1;
        tfp::frag_get_tg(x0, xs + (32u * sg_m) * NAX_XLD, int(NAX_XLD), 0, int(ks16), home);
        tfp::frag_get_tg(x1, xs + (32u * sg_m) * NAX_XLD, int(NAX_XLD), 16, int(ks16), home);
        if (full_n) {
          tfp::frag_get(w0, W + ulong(col0) * a.w_stride + k_off + ks16, int(a.w_stride), 0, 0, home);
          tfp::frag_get(w1, W + ulong(col0 + 16u) * a.w_stride + k_off + ks16, int(a.w_stride), 0, 0, home);
        } else {
          const int rem0 = int(a.N) - int(col0);
          const int rem1 = int(a.N) - int(col0 + 16u);
          tfp::frag_get_in(w0, W + ulong(col0) * a.w_stride + k_off + ks16, int(a.w_stride), 0, 0, home, rem0, 16);
          if (rem1 > 0) {
            tfp::frag_get_in(w1, W + ulong(col0 + 16u) * a.w_stride + k_off + ks16, int(a.w_stride), 0, 0, home, rem1, 16);
          } else {
            w1 = tfp::frag<bfloat>(bfloat(0.0f));
          }
        }
        tfp::mma_16x32<false, true>(acc[0][0], acc[0][1], x0, w0, w1);
        tfp::mma_16x32<false, true>(acc[1][0], acc[1][1], x1, w0, w1);
      }
    }
  }

  if (active_sg) {
    TF_UNROLL
    for (uint m = 0; m < 2u; ++m) {
      TF_UNROLL
      for (uint n = 0; n < 2u; ++n) {
        const uint rt = row0 + 16u * m, ct = col0 + 16u * n;
        if (rt < a.rows && ct < a.N) {
          device OutT* y_ptr = Y + ulong(rt) * a.y_stride + ct;
          if (rt + 16u <= a.rows && ct + 16u <= a.N) {
            tfp::frag_put(acc[m][n], y_ptr, int(a.y_stride), 0, 0, home);
          } else {
            tfp::frag_put_in(acc[m][n], y_ptr, int(a.y_stride), 0, 0, home, int(a.rows - rt), int(a.N - ct));
          }
        }
      }
    }
  }
}

template [[host_name("k3_nax_rows_bf16")]] kernel void k3_nax_rows<bfloat>(
    device const bfloat*, device const bfloat*, device bfloat*, constant RowsArgs&, uint2, uint, uint, uint);
template [[host_name("k3_nax_rows_f32")]] kernel void k3_nax_rows<float>(
    device const bfloat*, device const bfloat*, device float*, constant RowsArgs&, uint2, uint, uint, uint);

// M5 NAX Tensor Unit fused GLU + SiTU (BM=64, BN=64, BK=64; K % 64 == 0): pairs G and U in one mma_16x32 op with 0-barrier epilogue.
kernel void k3_nax_glu(device const bfloat* X [[buffer(0)]], device const bfloat* G [[buffer(1)]],
                       device const bfloat* U [[buffer(2)]], device bfloat* Y [[buffer(3)]],
                       constant RowsArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup uchar tg_raw[17408];
  threadgroup bfloat* xs = reinterpret_cast<threadgroup bfloat*>(tg_raw);
  const uint n0 = tg.x * 64u, r0 = tg.y * 64u;
  if (n0 >= a.N || r0 >= a.rows) return;
  const uint sg_m = sg / 4u, sg_n = sg % 4u;
  const uint col0 = n0 + 16u * sg_n, row0 = r0 + 32u * sg_m;
  const uint ks = a.K / 8u, steps_t = a.K / 64u;
  const short2 home = tfp::frag_home(ushort(lane));

  tfp::frag<float> acc_g[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
  tfp::frag<float> acc_u[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
  const bool active_sg = (col0 < a.N) && (row0 < a.rows);
  const bool full_n = (col0 + 16u <= a.N);

  for (uint t = 0; t < steps_t; ++t) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (uint u = 0; u < 2u; ++u) {
      const uint idx = tid + 256u * u;
      const uint rm = idx >> 3, s = idx & 7u;
      *(threadgroup uint4*)(xs + rm * NAX_XLD + 8u * s) =
          (r0 + rm < a.rows) ? *(device const uint4*)(X + ulong(r0 + rm) * a.x_stride + ulong(s) * ks + 8u * t)
                             : uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active_sg) {
      const uint k_off = 64u * t;
      TF_UNROLL
      for (uint ks16 = 0; ks16 < 64u; ks16 += 16u) {
        tfp::frag<bfloat> x0, x1, g0, u0;
        tfp::frag_get_tg(x0, xs + (32u * sg_m) * NAX_XLD, int(NAX_XLD), 0, int(ks16), home);
        tfp::frag_get_tg(x1, xs + (32u * sg_m) * NAX_XLD, int(NAX_XLD), 16, int(ks16), home);
        if (full_n) {
          tfp::frag_get(g0, G + ulong(col0) * a.w_stride + k_off + ks16, int(a.w_stride), 0, 0, home);
          tfp::frag_get(u0, U + ulong(col0) * a.w_stride + k_off + ks16, int(a.w_stride), 0, 0, home);
        } else {
          const int rem = int(a.N) - int(col0);
          tfp::frag_get_in(g0, G + ulong(col0) * a.w_stride + k_off + ks16, int(a.w_stride), 0, 0, home, rem, 16);
          tfp::frag_get_in(u0, U + ulong(col0) * a.w_stride + k_off + ks16, int(a.w_stride), 0, 0, home, rem, 16);
        }
        tfp::mma_16x32<false, true>(acc_g[0], acc_u[0], x0, g0, u0);
        tfp::mma_16x32<false, true>(acc_g[1], acc_u[1], x1, g0, u0);
      }
    }
  }

  if (active_sg) {
    TF_UNROLL
    for (uint m = 0; m < 2u; ++m) {
      TF_UNROLL
      for (short e = 0; e < 8; ++e) {
        const uint rr = row0 + 16u * m + uint(home.y) + uint(e >> 2) * 8u;
        const uint cc = col0 + uint(home.x) + uint(e & 3);
        if (rr < a.rows && cc < a.N) {
          const float gv = float(bfloat(acc_g[m][e]));
          const float uv = float(bfloat(acc_u[m][e]));
          Y[ulong(rr) * a.y_stride + cc] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
        }
      }
    }
  }
}
#endif
