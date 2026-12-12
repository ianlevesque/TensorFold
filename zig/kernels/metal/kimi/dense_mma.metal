// dense.metal's bits for many rows on simdgroup MMA: a threadgroup runs one slice's chain (8 fmas an MMA, k order).
#include "kimi_common.h"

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

// Blocks 4q..4q+3 of slice s: 64 weight rows (gate then up for a GLU) and 32 X rows, zero past the round's rows.
inline void k3_slice_stage(threadgroup bfloat* ws, threadgroup bfloat* xs, device const bfloat* W0,
                           device const bfloat* W1, device const bfloat* X, constant RowsArgs& a, uint n0, uint r0,
                           uint s, uint q, uint tid) {
  const uint ks = a.K / a.ls;
  for (uint i = tid; i < 64 * 4; i += 128) {
    const uint row = i / 4, b = i % 4, t = 4 * q + b;
    device const bfloat* w = W1 == nullptr ? W0 + (n0 + row) * a.w_stride : (row < 32 ? W0 + (n0 + row) * a.w_stride : W1 + (n0 + row - 32) * a.w_stride);
    const device uint2* src = (const device uint2*)(w + (a.ls * t + s) * 8);
    *(threadgroup uint4*)(ws + row * LD + 8 * b) = uint4(src[0], src[1]);
  }
  const uint row = tid / 4, b = tid % 4, t = 4 * q + b;
  uint4 xv = uint4(0);
  if (r0 + row < a.rows) xv = *(device const uint4*)(X + (r0 + row) * a.x_stride + s * ks + 8 * t);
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
  const uint steps = a.K / a.ls / 32;
  k3_slice_stage(ws[0], xs[0], W0, w1, X, a, n0, r0, s, 0, tid);
  for (uint q = 0; q < steps; ++q) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q + 1 < steps) k3_slice_stage(ws[(q + 1) & 1], xs[(q + 1) & 1], W0, w1, X, a, n0, r0, s, q + 1, tid);
    for (uint kk = 0; kk < 4; ++kk) {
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
      const uint col = glu ? (wr < 32 ? n0 + wr : a.N + n0 + wr - 32) : n0 + wr;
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

// Single-pass 8-simdgroup coalesced MMA (K % 64 == 0, N % 32 == 0): sg 0..7 run slices 0..7 in 128B-coalesced W loads,
// then fold the exact ((c0+c1)+(c2+c3))+((c4+c5)+(c6+c7)) tree in threadgroup SRAM with 0 B of P[8] DRAM traffic.
constant constexpr uint CLD = 24;

template <typename OutT>
kernel void k3_coalesced_rows(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                              device OutT* Y [[buffer(2)]], constant RowsArgs& a [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup uchar tg_raw[24576];
  threadgroup bfloat* ws_all = reinterpret_cast<threadgroup bfloat*>(tg_raw);
  threadgroup bfloat* xs_all = ws_all + 8 * 32 * CLD;
  threadgroup float* ps = reinterpret_cast<threadgroup float*>(tg_raw);

  const uint n0 = tg.x * 32, r0 = tg.y * 32;
  if (n0 >= a.N || r0 >= a.rows) return;
  const uint ks = a.K / 8, steps_t = ks / 8;
  const uint ld_row = tid / 8, ld_s = tid % 8;

  simdgroup_float8x8 acc[4][4];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint t0 = 0; t0 < steps_t; t0 += 2) {
    const bool has_t1 = (t0 + 1) < steps_t;
    device const bfloat* wr = W + ulong(n0 + ld_row) * a.w_stride;
    threadgroup bfloat* wd = ws_all + (ld_s * 32 + ld_row) * CLD;
    *(threadgroup uint4*)wd = *(device const uint4*)(wr + (8 * t0 + ld_s) * 8);
    if (has_t1) *(threadgroup uint4*)(wd + 8) = *(device const uint4*)(wr + (8 * (t0 + 1) + ld_s) * 8);

    threadgroup bfloat* xd = xs_all + (ld_s * 32 + ld_row) * CLD;
    if (r0 + ld_row < a.rows) {
      device const bfloat* xr = X + ulong(r0 + ld_row) * a.x_stride + ld_s * ks + 8 * t0;
      *(threadgroup uint4*)xd = *(device const uint4*)xr;
      if (has_t1) *(threadgroup uint4*)(xd + 8) = *(device const uint4*)(xr + 8);
    } else {
      *(threadgroup uint4*)xd = uint4(0);
      if (has_t1) *(threadgroup uint4*)(xd + 8) = uint4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const bfloat* ws_sg = ws_all + sg * 32 * CLD;
    threadgroup const bfloat* xs_sg = xs_all + sg * 32 * CLD;
    const uint n_kk = has_t1 ? 2u : 1u;
    for (uint kk = 0; kk < n_kk; ++kk) {
      simdgroup_bfloat8x8 wa[4], xb[4];
      for (int i = 0; i < 4; ++i) simdgroup_load(wa[i], ws_sg + (8 * i) * CLD + 8 * kk, CLD);
      for (int j = 0; j < 4; ++j) simdgroup_load(xb[j], xs_sg + (8 * j) * CLD + 8 * kk, CLD, ulong2(0, 0), true);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], wa[i], xb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint2 at = k3_frag_at(lane);
  for (int i_half = 0; i_half < 2; ++i_half) {
    if (i_half == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ii = 0; ii < 2; ++ii) {
      const int i = 2 * i_half + ii;
      for (int j = 0; j < 4; ++j) {
        const uint wr_l = uint(8 * ii) + at.x, tr_l = uint(8 * j) + at.y;
        const auto el = acc[i][j].thread_elements();
        ps[sg * 512 + (tr_l + 0) * 16 + wr_l] = el[0];
        ps[sg * 512 + (tr_l + 1) * 16 + wr_l] = el[1];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 512; idx += 256) {
      const uint tr_l = idx / 16, wr_l = idx % 16;
      if (r0 + tr_l < a.rows) {
        const float v = ((ps[0 * 512 + idx] + ps[1 * 512 + idx]) + (ps[2 * 512 + idx] + ps[3 * 512 + idx])) +
                        ((ps[4 * 512 + idx] + ps[5 * 512 + idx]) + (ps[6 * 512 + idx] + ps[7 * 512 + idx]));
        Y[ulong(r0 + tr_l) * a.y_stride + n0 + uint(16 * i_half) + wr_l] = OutT(v);
      }
    }
  }
}

template [[host_name("k3_coalesced_rows_bf16")]] kernel void k3_coalesced_rows<bfloat>(
    device const bfloat*, device const bfloat*, device bfloat*, constant RowsArgs&, uint2, uint, uint, uint);
template [[host_name("k3_coalesced_rows_f32")]] kernel void k3_coalesced_rows<float>(
    device const bfloat*, device const bfloat*, device float*, constant RowsArgs&, uint2, uint, uint, uint);

// Single-pass 8-simdgroup coalesced GLU (16 gate + 16 up cols x 32 rows per TG; K % 64 == 0, N % 16 == 0).
kernel void k3_coalesced_glu(device const bfloat* X [[buffer(0)]], device const bfloat* G [[buffer(1)]],
                             device const bfloat* U [[buffer(2)]], device bfloat* Y [[buffer(3)]],
                             constant RowsArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup uchar tg_raw[24576];
  threadgroup bfloat* ws_all = reinterpret_cast<threadgroup bfloat*>(tg_raw);
  threadgroup bfloat* xs_all = ws_all + 8 * 32 * CLD;
  threadgroup float* ps = reinterpret_cast<threadgroup float*>(tg_raw);

  const uint n0 = tg.x * 16, r0 = tg.y * 32;
  if (n0 >= a.N || r0 >= a.rows) return;
  const uint ks = a.K / 8, steps_t = ks / 8;
  const uint ld_row = tid / 8, ld_s = tid % 8;

  simdgroup_float8x8 acc[4][4];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint t0 = 0; t0 < steps_t; t0 += 2) {
    const bool has_t1 = (t0 + 1) < steps_t;
    device const bfloat* wr = ld_row < 16 ? (G + ulong(n0 + ld_row) * a.w_stride)
                                          : (U + ulong(n0 + ld_row - 16) * a.w_stride);
    threadgroup bfloat* wd = ws_all + (ld_s * 32 + ld_row) * CLD;
    *(threadgroup uint4*)wd = *(device const uint4*)(wr + (8 * t0 + ld_s) * 8);
    if (has_t1) *(threadgroup uint4*)(wd + 8) = *(device const uint4*)(wr + (8 * (t0 + 1) + ld_s) * 8);

    threadgroup bfloat* xd = xs_all + (ld_s * 32 + ld_row) * CLD;
    if (r0 + ld_row < a.rows) {
      device const bfloat* xr = X + ulong(r0 + ld_row) * a.x_stride + ld_s * ks + 8 * t0;
      *(threadgroup uint4*)xd = *(device const uint4*)xr;
      if (has_t1) *(threadgroup uint4*)(xd + 8) = *(device const uint4*)(xr + 8);
    } else {
      *(threadgroup uint4*)xd = uint4(0);
      if (has_t1) *(threadgroup uint4*)(xd + 8) = uint4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const bfloat* ws_sg = ws_all + sg * 32 * CLD;
    threadgroup const bfloat* xs_sg = xs_all + sg * 32 * CLD;
    const uint n_kk = has_t1 ? 2u : 1u;
    for (uint kk = 0; kk < n_kk; ++kk) {
      simdgroup_bfloat8x8 wa[4], xb[4];
      for (int i = 0; i < 4; ++i) simdgroup_load(wa[i], ws_sg + (8 * i) * CLD + 8 * kk, CLD);
      for (int j = 0; j < 4; ++j) simdgroup_load(xb[j], xs_sg + (8 * j) * CLD + 8 * kk, CLD, ulong2(0, 0), true);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], wa[i], xb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint2 at = k3_frag_at(lane);
  float g_hold[2] = {0.0f, 0.0f};
  for (int i_half = 0; i_half < 2; ++i_half) {
    if (i_half == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ii = 0; ii < 2; ++ii) {
      const int i = 2 * i_half + ii;
      for (int j = 0; j < 4; ++j) {
        const uint wr_l = uint(8 * ii) + at.x, tr_l = uint(8 * j) + at.y;
        const auto el = acc[i][j].thread_elements();
        ps[sg * 512 + (tr_l + 0) * 16 + wr_l] = el[0];
        ps[sg * 512 + (tr_l + 1) * 16 + wr_l] = el[1];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint sub = 0; sub < 2; ++sub) {
      const uint idx = tid + 256 * sub;
      const float v = ((ps[0 * 512 + idx] + ps[1 * 512 + idx]) + (ps[2 * 512 + idx] + ps[3 * 512 + idx])) +
                      ((ps[4 * 512 + idx] + ps[5 * 512 + idx]) + (ps[6 * 512 + idx] + ps[7 * 512 + idx]));
      if (i_half == 0) {
        g_hold[sub] = float(bfloat(v));
      } else {
        const uint tr_l = idx / 16, wr_l = idx % 16;
        if (r0 + tr_l < a.rows) {
          Y[ulong(r0 + tr_l) * a.y_stride + n0 + wr_l] = bfloat(k3_situ(g_hold[sub], float(bfloat(v)), a.beta, a.lin));
        }
      }
    }
  }
}
