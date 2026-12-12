// Kimi K3.1 Pro DSpark (5-layer Qwen3 GQA SWA-2048 + rank-512 greedy Markov head) native Metal kernels.
#include "kimi_common.h"

struct DSparkPackArgs {
  uint rows, rows_max, hidden, taps, src_row0, use_map;
};

// Gather `rows` rows from `taps` planes `[taps, rows_max, hidden]` into contiguous `[rows, taps * hidden]` bf16.
kernel void k3_dspark_pack_taps(device const uint2* planes [[buffer(0)]], device const uint* row_map [[buffer(1)]],
                                device uint2* out [[buffer(2)]], constant DSparkPackArgs& a [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
  const uint h4 = a.hidden / 4u, total4 = a.taps * h4;
  if (gid.x >= total4 || gid.y >= a.rows) return;
  const uint tap = gid.x / h4, c4 = gid.x % h4;
  const uint src_r = a.use_map != 0u ? row_map[gid.y] : (a.src_row0 + gid.y);
  out[ulong(gid.y) * total4 + gid.x] = planes[(ulong(tap) * a.rows_max + src_r) * h4 + c4];
}

struct DSparkKvArgs {
  uint rows, kv_heads, start_pos, ring;
  float eps, theta;
};

// Per-(kv_head, row) 64-dim RMSNorm + Neox half-split RoPE into circular SWA ring `[ring, kv_heads, 64]`.
kernel void k3_dspark_store_kv(device const bfloat* k_raw [[buffer(0)]], device const bfloat* v_raw [[buffer(1)]],
                               device const bfloat* k_norm [[buffer(2)]], device bfloat* k_ring [[buffer(3)]],
                               device bfloat* v_ring [[buffer(4)]], constant DSparkKvArgs& a [[buffer(5)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, r = tg.y;
  if (h >= a.kv_heads || r >= a.rows) return;
  const uint pos = a.start_pos + r;
  const ulong in_off = (ulong(r) * a.kv_heads + h) * 64ul;
  const ulong out_off = (ulong(pos % a.ring) * a.kv_heads + h) * 64ul;
  const float k0 = float(k_raw[in_off + lane]);
  const float k1 = float(k_raw[in_off + lane + 32u]);
  const float inv = precise::rsqrt(simd_sum(fma(k0, k0, k1 * k1)) * (1.0f / 64.0f) + a.eps);
  const float nk0 = float(bfloat(k0 * inv * float(k_norm[lane])));
  const float nk1 = float(bfloat(k1 * inv * float(k_norm[lane + 32u])));
  const float angle = float(pos) / precise::pow(a.theta, float(2u * lane) * (1.0f / 64.0f));
  const float c = precise::cos(angle), s = precise::sin(angle);
  k_ring[out_off + lane] = bfloat(nk0 * c - nk1 * s);
  k_ring[out_off + lane + 32u] = bfloat(nk1 * c + nk0 * s);
  v_ring[out_off + lane] = v_raw[in_off + lane];
  v_ring[out_off + lane + 32u] = v_raw[in_off + lane + 32u];
}

struct DSparkPrepArgs {
  uint rows, q_heads, kv_heads, start_pos;
  float eps, theta;
};

// Norms and Neox-RoPEs query block Q `[rows, q_heads, 64]` and K `[rows, kv_heads, 64]` in one launch.
kernel void k3_dspark_prep_qk(device const bfloat* q_raw [[buffer(0)]], device const bfloat* kq_raw [[buffer(1)]],
                              device const bfloat* q_norm [[buffer(2)]], device const bfloat* k_norm [[buffer(3)]],
                              device bfloat* q_rot [[buffer(4)]], device bfloat* kq_rot [[buffer(5)]],
                              constant DSparkPrepArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, r = tg.y;
  if (unit >= a.q_heads + a.kv_heads || r >= a.rows) return;
  const bool is_q = unit < a.q_heads;
  const uint h = is_q ? unit : (unit - a.q_heads);
  const uint heads = is_q ? a.q_heads : a.kv_heads;
  device const bfloat* src = (is_q ? q_raw : kq_raw) + (ulong(r) * heads + h) * 64ul;
  device const bfloat* nw = is_q ? q_norm : k_norm;
  device bfloat* dst = (is_q ? q_rot : kq_rot) + (ulong(r) * heads + h) * 64ul;
  const float x0 = float(src[lane]);
  const float x1 = float(src[lane + 32u]);
  const float inv = precise::rsqrt(simd_sum(fma(x0, x0, x1 * x1)) * (1.0f / 64.0f) + a.eps);
  const float nx0 = float(bfloat(x0 * inv * float(nw[lane])));
  const float nx1 = float(bfloat(x1 * inv * float(nw[lane + 32u])));
  const uint pos = a.start_pos + r;
  const float angle = float(pos) / precise::pow(a.theta, float(2u * lane) * (1.0f / 64.0f));
  const float c = precise::cos(angle), s = precise::sin(angle);
  dst[lane] = bfloat(nx0 * c - nx1 * s);
  dst[lane + 32u] = bfloat(nx1 * c + nx0 * s);
}

struct DSparkAttendArgs {
  uint rows, q_heads, kv_heads, start_pos;
  uint ctx_avail, ring, window;
  float scale;
};

// Causal SWA-2048 GQA attention over `[k_ring, kq_rot]` and `[v_ring, vq_raw]`, 8 simdgroups (256 threads) per (q_head, row).
kernel void k3_dspark_swa_attend(device const bfloat* q_rot [[buffer(0)]], device const bfloat* k_ring [[buffer(1)]],
                                 device const bfloat* v_ring [[buffer(2)]], device const bfloat* kq_rot [[buffer(3)]],
                                 device const bfloat* vq_raw [[buffer(4)]], device bfloat* out [[buffer(5)]],
                                 constant DSparkAttendArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sm[8], sl[8], sa[8][64];
  const uint qh = tg.x, r = tg.y;
  if (qh >= a.q_heads || r >= a.rows) return;
  const uint kvh = qh / (a.q_heads / a.kv_heads);
  const uint q_pos = a.start_pos + r;
  const uint ctx_lo = a.start_pos - min(a.start_pos, a.ctx_avail);
  const uint win_lo = (q_pos + 1u > a.window) ? (q_pos + 1u - a.window) : 0u;
  const uint first_pos = max(ctx_lo, win_lo);

  const ulong q_off = (ulong(r) * a.q_heads + qh) * 64ul;
  const float q0 = float(q_rot[q_off + lane]) * a.scale;
  const float q1 = float(q_rot[q_off + lane + 32u]) * a.scale;

  float m = -INFINITY, l = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
  for (uint p = first_pos + sg; p <= q_pos; p += 8u) {
    float k0, k1, v0, v1;
    if (p < a.start_pos) {
      const ulong kv_off = (ulong(p % a.ring) * a.kv_heads + kvh) * 64ul;
      k0 = float(k_ring[kv_off + lane]);
      k1 = float(k_ring[kv_off + lane + 32u]);
      v0 = float(v_ring[kv_off + lane]);
      v1 = float(v_ring[kv_off + lane + 32u]);
    } else {
      const uint qr = p - a.start_pos;
      const ulong qkv_off = (ulong(qr) * a.kv_heads + kvh) * 64ul;
      k0 = float(kq_rot[qkv_off + lane]);
      k1 = float(kq_rot[qkv_off + lane + 32u]);
      v0 = float(vq_raw[qkv_off + lane]);
      v1 = float(vq_raw[qkv_off + lane + 32u]);
    }
    const float score = simd_sum(fma(q0, k0, q1 * k1));
    const float m_new = max(m, score);
    const float alpha = (m == -INFINITY) ? 0.0f : precise::exp(m - m_new);
    const float w = precise::exp(score - m_new);
    l = fma(l, alpha, w);
    acc0 = fma(acc0, alpha, w * v0);
    acc1 = fma(acc1, alpha, w * v1);
    m = m_new;
  }

  if (lane == 0u) {
    sm[sg] = m;
    sl[sg] = l;
  }
  sa[sg][lane] = acc0;
  sa[sg][lane + 32u] = acc1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float peak = -INFINITY;
    for (uint g = 0u; g < 8u; ++g) peak = max(peak, sm[g]);
    float denom = 0.0f, sum0 = 0.0f, sum1 = 0.0f;
    for (uint g = 0u; g < 8u; ++g) {
      if (sl[g] == 0.0f) continue;
      const float c = precise::exp(sm[g] - peak);
      denom += sl[g] * c;
      sum0 = fma(sa[g][lane], c, sum0);
      sum1 = fma(sa[g][lane + 32u], c, sum1);
    }
    const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
    out[q_off + lane] = bfloat(sum0 * inv);
    out[q_off + lane + 32u] = bfloat(sum1 * inv);
  }
}

// Standard Qwen3 SwiGLU: bf16(silu(gate) * up) over 4 elements per thread.
kernel void k3_dspark_swiglu(device const uint2* gate [[buffer(0)]], device const uint2* up [[buffer(1)]],
                             device uint2* out [[buffer(2)]], constant uint& count4 [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
  if (gid >= count4) return;
  const float4 g = k3_bf16x4(gate[gid]);
  const float4 u = k3_bf16x4(up[gid]);
  const bfloat s0 = bfloat((g.x * k3_sigmoid(g.x)) * u.x);
  const bfloat s1 = bfloat((g.y * k3_sigmoid(g.y)) * u.y);
  const bfloat s2 = bfloat((g.z * k3_sigmoid(g.z)) * u.z);
  const bfloat s3 = bfloat((g.w * k3_sigmoid(g.w)) * u.w);
  out[gid] = uint2(as_type<uint>(bfloat2(s0, s1)), as_type<uint>(bfloat2(s2, s3)));
}

struct DSparkMarkovArgs {
  uint vocab, rank, step, groups;
};

// Coalesced low-rank Markov step: 8 simdgroups x 8 vocab rows = 64 vocab rows per threadgroup, 256-byte burst reads on W2.
kernel void k3_dspark_markov_step(device const bfloat* base_logits [[buffer(0)]], device const bfloat* W1 [[buffer(1)]],
                                  device const bfloat* W2 [[buffer(2)]], device const uint* seq [[buffer(3)]],
                                  device float* group_best [[buffer(4)]], device uint* group_id [[buffer(5)]],
                                  constant DSparkMarkovArgs& a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float e[512];
  threadgroup float sg_val[8];
  threadgroup uint sg_id[8];

  const uint prev = seq[a.step];
  for (uint i = tid; i < a.rank; i += 256u) {
    e[i] = float(W1[ulong(prev) * a.rank + i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint base_v = tg * 64u + sg * 8u;
  const uint vecs = a.rank / 4u;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint c = lane; c < vecs; c += 32u) {
    const float4 e4 = *(threadgroup const float4*)(e + c * 4u);
#pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) {
      const uint v = base_v + u;
      if (v < a.vocab) {
        const float4 w4 = k3_bf16x4(((device const uint2*)(W2 + ulong(v) * a.rank))[c]);
        acc[u] = fma(w4.x, e4.x, fma(w4.y, e4.y, fma(w4.z, e4.z, fma(w4.w, e4.w, acc[u]))));
      }
    }
  }

  float b_val = -INFINITY;
  uint b_id = 0xFFFFFFFFu;
#pragma clang loop unroll(full)
  for (uint u = 0u; u < 8u; ++u) {
    const float sum_u = simd_sum(acc[u]);
    const uint v = base_v + u;
    if (lane == 0u && v < a.vocab) {
      const float score = float(base_logits[ulong(a.step) * a.vocab + v]) + float(bfloat(sum_u));
      if (score > b_val) {
        b_val = score;
        b_id = v;
      }
    }
  }
  if (lane == 0u) {
    sg_val[sg] = b_val;
    sg_id[sg] = b_id;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float best = sg_val[0];
    uint bi = sg_id[0];
    for (uint g = 1u; g < 8u; ++g) {
      if (sg_val[g] > best || (sg_val[g] == best && sg_id[g] < bi)) {
        best = sg_val[g];
        bi = sg_id[g];
      }
    }
    group_best[tg] = best;
    group_id[tg] = bi;
  }
}

// Final greedy reduction across threadgroup candidates into `seq[step + 1]` (lower token id wins ties).
kernel void k3_dspark_markov_pick(device const float* group_best [[buffer(0)]], device const uint* group_id [[buffer(1)]],
                                  device uint* seq [[buffer(2)]], constant DSparkMarkovArgs& a [[buffer(3)]],
                                  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float vals[32];
  threadgroup uint ids[32];
  float b = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  for (uint i = tid; i < a.groups; i += 1024u) {
    const float v = group_best[i];
    const uint id = group_id[i];
    if (v > b || (v == b && id < bi)) {
      b = v;
      bi = id;
    }
  }
  for (ushort d = 16; d > 0; d >>= 1) {
    const float o = simd_shuffle_xor(b, d);
    const uint oi = simd_shuffle_xor(bi, d);
    if (o > b || (o == b && oi < bi)) {
      b = o;
      bi = oi;
    }
  }
  if (lane == 0u) {
    vals[sg] = b;
    ids[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  b = vals[lane];
  bi = ids[lane];
  for (ushort d = 16; d > 0; d >>= 1) {
    const float o = simd_shuffle_xor(b, d);
    const uint oi = simd_shuffle_xor(bi, d);
    if (o > b || (o == b && oi < bi)) {
      b = o;
      bi = oi;
    }
  }
  if (lane == 0u) seq[a.step + 1u] = bi;
}
