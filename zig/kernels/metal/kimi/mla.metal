// MLA in absorbed form (NoPE): latent cache rows, q into latent space, split-key attention, merge, W_uv and gate.
#include "kimi_common.h"

constant constexpr uint LAT = 512, ROPE = 64, KEY = LAT + ROPE, NOPE = 128, VD = 128, QD = NOPE + ROPE;
constant constexpr uint SPLITS = 16, TILE = 16;

// Where each row of the round lives: its stream's cache slot and its position there.
struct MlaRow {
  uint slot, pos;
};

struct MlaArgs {
  device bfloat* cache;
  uint slot_keys, heads, head0, rows, q_stride, kv_stride, gate_stride, out_stride;
  float eps, scale;
};

inline device bfloat* k3_keys(constant MlaArgs& a, MlaRow r) {
  return a.cache + ulong(r.slot) * a.slot_keys * KEY;
}

// The row's latent into its cache: KimiRMSNorm of kv_a's first 512, then its 64 rope values as they are.
kernel void k3_mla_cache(device const bfloat* kv [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                         device const MlaRow* rows [[buffer(2)]], constant MlaArgs& a [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  device const bfloat* x = kv + row * a.kv_stride;
  device bfloat* dst = k3_keys(a, rows[row]) + rows[row].pos * KEY;
  float ss = 0.0f;
  for (uint i = t; i < LAT; i += 256) ss = fma(float(x[i]), float(x[i]), ss);
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint g = 0; g < 8; ++g) var += part[g];
  const float r = precise::rsqrt(var / float(LAT) + a.eps);
  for (uint i = t; i < LAT; i += 256) dst[i] = bfloat(float(w[i]) * float(bfloat(float(x[i]) * r)));
  if (t < ROPE) dst[LAT + t] = x[LAT + t];
}

// qlat[r, h, c] = sum over d of q_nope[r, h, d] kv_b[h, d, c]: a thread a latent column, rows in passes of 16.
kernel void k3_mla_qlat(device const bfloat* q [[buffer(0)]], device const bfloat* kvb [[buffer(1)]],
                        device float* qlat [[buffer(2)]], constant MlaArgs& a [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint hl = tg.y, c = tg.x * 256 + t;
  device const bfloat* wk = kvb + (a.head0 + hl) * (NOPE + VD) * LAT + c;
  for (uint r0 = 0; r0 < a.rows; r0 += 16) {
    float acc[16];
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    for (uint d = 0; d < NOPE; ++d) {
      const float wv = float(wk[d * LAT]);
      for (int r = 0; r < 16; ++r)
        if (r0 + r < a.rows) acc[r] = fma(float(q[(r0 + r) * a.q_stride + hl * QD + d]), wv, acc[r]);
    }
    for (int r = 0; r < 16; ++r)
      if (r0 + r < a.rows) qlat[((r0 + r) * a.heads + hl) * LAT + c] = acc[r];
  }
}

// Key range of split s for a row with n keys: splits of 512 keys, widened by 512 until 16 cover the row.
inline uint2 k3_split(uint n, uint s) {
  const uint span = 512 * ((n + 512 * SPLITS - 1) / (512 * SPLITS));
  return uint2(min(s * span, n), min((s + 1) * span, n));
}

// One (row, head) a simdgroup over one key split: online softmax, partial (m, l, o[512]) out.
kernel void k3_mla_attend(device const bfloat* q [[buffer(0)]], device const float* qlat [[buffer(1)]],
                          device const MlaRow* rows [[buffer(2)]], device float* partial [[buffer(3)]],
                          constant MlaArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tile[TILE * KEY];
  const uint r = tg.z, s = tg.y, hl = tg.x * nsg + sg;
  const uint n = rows[r].pos + 1;
  const uint2 span = k3_split(n, s);
  if (span.x >= span.y) return;
  device const bfloat* keys = k3_keys(a, rows[r]);
  const bool live = hl < a.heads;
  float qv[16], qr[2], o[16], m = -INFINITY, l = 0.0f;
  for (int i = 0; i < 16; ++i) qv[i] = live ? qlat[(r * a.heads + hl) * LAT + 16 * lane + i] : 0.0f, o[i] = 0.0f;
  for (int i = 0; i < 2; ++i) qr[i] = live ? float(q[r * a.q_stride + hl * QD + NOPE + 2 * lane + i]) : 0.0f;
  for (uint k0 = span.x; k0 < span.y; k0 += TILE) {
    const uint kn = min(TILE, span.y - k0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < kn * KEY / 4; i += nsg * 32)
      ((threadgroup uint2*)tile)[i] = ((device const uint2*)(keys + k0 * KEY))[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < kn; ++j) {
      threadgroup const bfloat* key = tile + j * KEY;
      float p = 0.0f;
      for (int i = 0; i < 16; ++i) p = fma(qv[i], float(key[16 * lane + i]), p);
      for (int i = 0; i < 2; ++i) p = fma(qr[i], float(key[LAT + 2 * lane + i]), p);
      const float sc = simd_sum(p) * a.scale;
      const float mn = max(m, sc), corr = precise::exp(m - mn), e = precise::exp(sc - mn);
      l = fma(l, corr, e);
      for (int i = 0; i < 16; ++i) o[i] = fma(e, float(key[16 * lane + i]), o[i] * corr);
      m = mn;
    }
  }
  if (!live) return;
  device float* out = partial + ((r * a.heads + hl) * SPLITS + s) * (LAT + 2);
  if (lane == 0) out[0] = m, out[1] = l;
  for (int i = 0; i < 16; ++i) out[2 + 16 * lane + i] = o[i];
}

// Merge a (row, head)'s splits in order: o = sum o_s exp(m_s - M) / sum l_s exp(m_s - M), fp32 latent.
kernel void k3_mla_merge(device const float* partial [[buffer(0)]], device const MlaRow* rows [[buffer(1)]],
                         device float* olat [[buffer(2)]], constant MlaArgs& a [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint r = tg.y, hl = tg.x, n = rows[r].pos + 1;
  device const float* p = partial + (r * a.heads + hl) * SPLITS * (LAT + 2);
  float M = -INFINITY;
  for (uint s = 0; s < SPLITS && k3_split(n, s).x < k3_split(n, s).y; ++s) M = max(M, p[s * (LAT + 2)]);
  float L = 0.0f, acc[2] = {0.0f, 0.0f};
  for (uint s = 0; s < SPLITS && k3_split(n, s).x < k3_split(n, s).y; ++s) {
    const float f = precise::exp(p[s * (LAT + 2)] - M);
    L = fma(p[s * (LAT + 2) + 1], f, L);
    for (int i = 0; i < 2; ++i) acc[i] = fma(p[s * (LAT + 2) + 2 + 2 * t + i], f, acc[i]);
  }
  for (int i = 0; i < 2; ++i) olat[(r * a.heads + hl) * LAT + 2 * t + i] = acc[i] / L;
}

// attn[r, h, v] = bf16(kv_b's W_uv rows . olat) times bf16(sigmoid(gate)), rounded to bf16: o_proj's input.
template <int RB>
kernel void k3_mla_uv(device const float* olat [[buffer(0)]], device const bfloat* kvb [[buffer(1)]],
                      device const bfloat* gate [[buffer(2)]], device bfloat* y [[buffer(3)]],
                      constant MlaArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const uint hl = tg.y, v = tg.x * nsg + sg;
  device const bfloat* wv = kvb + ((a.head0 + hl) * (NOPE + VD) + NOPE + v) * LAT;
  for (uint r0 = 0; r0 < a.rows; r0 += RB) {
    float acc[RB];
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (uint c = lane * 4; c < LAT; c += 128) {
      const float4 w4 = k3_bf16x4(*(device const uint2*)(wv + c));
      for (int r = 0; r < RB; ++r) {
        if (r0 + r >= a.rows) break;
        const float4 x4 = *(device const float4*)(olat + ((r0 + r) * a.heads + hl) * LAT + c);
        for (int j = 0; j < 4; ++j) acc[r] = fma(x4[j], w4[j], acc[r]);
      }
    }
    for (int r = 0; r < RB; ++r) {
      const float sv = simd_sum(acc[r]);
      if (lane == 0 && r0 + r < a.rows) {
        const uint row = r0 + r, col = hl * VD + v;
        const float g = float(bfloat(k3_sigmoid(float(gate[row * a.gate_stride + col]))));
        y[row * a.out_stride + col] = bfloat(float(bfloat(sv)) * g);
      }
    }
  }
}

template [[host_name("k3_mla_uv")]] kernel void k3_mla_uv<16>(device const float*, device const bfloat*,
    device const bfloat*, device bfloat*, constant MlaArgs&, uint2, uint, uint, uint);

// Kimi K3.1 Pro DSA Indexer (32 heads, 128 dim, NoPE, fp32 LayerNorm on wk -> bf16 key cache, top-k sparse MLA).
constant constexpr uint DSA_H = 32, DSA_D = 128, DSA_THREADS = 128, DSA_BLOCK = 2;

struct DsaArgs {
  device bfloat* cache;
  uint rows, slot_keys, topk, score_stride;
  float eps, key_scale, head_scale, pad0;
};

// One row per simdgroup (32 threads): LayerNorm_fp32(dk, w, b, eps) -> bf16 dsa_cache[slot, pos, 0..128].
kernel void k3_dsa_key(device const bfloat* dk [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                       device const bfloat* b [[buffer(2)]], device const MlaRow* rows [[buffer(3)]],
                       constant DsaArgs& a [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  device const bfloat* x = dk + ulong(row) * DSA_D;
  float v[4], s = 0.0f;
  for (uint q = 0; q < 4; ++q) {
    v[q] = float(x[lane + 32 * q]);
    s += v[q];
  }
  const float mean = simd_sum(s) / float(DSA_D);
  float d = 0.0f;
  for (uint q = 0; q < 4; ++q) d = fma(v[q] - mean, v[q] - mean, d);
  const float rstd = precise::rsqrt(simd_sum(d) / float(DSA_D) + a.eps);
  const MlaRow r = rows[row];
  device bfloat* dst = a.cache + (ulong(r.slot) * a.slot_keys + r.pos) * DSA_D;
  for (uint q = 0; q < 4; ++q) {
    const uint i = lane + 32 * q;
    dst[i] = bfloat(fma((v[q] - mean) * rstd, float(w[i]), float(b[i])));
  }
}

// Score visible keys 0..rows[r].pos: score = sum_{h=0..31} (w_h * head_scale) * max((q_h . k_s) * key_scale, 0).
kernel void k3_dsa_scores(device const bfloat* dq [[buffer(0)]], device const bfloat* dw [[buffer(1)]],
                          device const MlaRow* rows [[buffer(2)]], device float* score [[buffer(3)]],
                          constant DsaArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]]) {
  threadgroup float qs[DSA_H * DSA_D];
  threadgroup float ws[DSA_H];
  const uint r = tg.y;
  const MlaRow row = rows[r];
  device const bfloat* qr = dq + ulong(r) * (DSA_H * DSA_D);
  for (uint i = t; i < DSA_H * DSA_D; i += DSA_THREADS) qs[i] = float(qr[i]);
  if (t < DSA_H) ws[t] = float(dw[ulong(r) * DSA_H + t]) * a.head_scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint kbase = tg.x * (DSA_THREADS * DSA_BLOCK) + t;
  float acc[DSA_BLOCK][DSA_H];
  for (uint b = 0; b < DSA_BLOCK; ++b)
    for (uint h = 0; h < DSA_H; ++h) acc[b][h] = 0.0f;
  float kv[DSA_BLOCK];
  device const bfloat* kb[DSA_BLOCK];
  uint kk[DSA_BLOCK];
  for (uint b = 0; b < DSA_BLOCK; ++b) {
    kk[b] = kbase + b * DSA_THREADS;
    kb[b] = a.cache + (ulong(row.slot) * a.slot_keys + kk[b]) * DSA_D;
  }
  for (uint i = 0; i < DSA_D; ++i) {
    for (uint b = 0; b < DSA_BLOCK; ++b) kv[b] = kk[b] <= row.pos ? float(kb[b][i]) : 0.0f;
    for (uint h = 0; h < DSA_H; ++h) {
      const float qv = qs[h * DSA_D + i];
      for (uint b = 0; b < DSA_BLOCK; ++b) acc[b][h] = fma(qv, kv[b], acc[b][h]);
    }
  }
  for (uint b = 0; b < DSA_BLOCK; ++b) {
    const uint k = kk[b];
    if (k > row.pos) continue;
    float s = 0.0f;
    for (uint h = 0; h < DSA_H; ++h) s = fma(ws[h], max(acc[b][h] * a.key_scale, 0.0f), s);
    score[ulong(r) * a.score_stride + k] = s;
  }
}

inline uint k3_dsa_order(float f) {
  const uint u = as_type<uint>(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// 4-pass 256-bin radix top-k (1024 threads/row): selects top a.topk keys (ties to lower position), sorted by position.
kernel void k3_dsa_topk(device const float* score [[buffer(0)]], device const MlaRow* rows [[buffer(1)]],
                        device uint* list [[buffer(2)]], device uint* nkeys [[buffer(3)]],
                        constant DsaArgs& a [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[256];
  threadgroup uint found[2];
  threadgroup uint sums[2][32];
  const uint n = rows[r].pos + 1;
  device uint* out = list + ulong(r) * a.topk;
  device const float* sc = score + ulong(r) * a.score_stride;
  if (n <= a.topk) {
    for (uint i = t; i < n; i += 1024) out[i] = i;
    if (t == 0) nkeys[r] = n;
    return;
  }
  uint prefix = 0, mask = 0, need = a.topk;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (t < 256) atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < n; i += 1024) {
      const uint k = k3_dsa_order(sc[i]);
      if ((k & mask) == prefix) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      uint above = 0, b = 255;
      for (;; --b) {
        const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (above + c >= need || b == 0) break;
        above += c;
      }
      found[0] = b;
      found[1] = need - above;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= found[0] << shift;
    mask |= 255u << shift;
    need = found[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint gt_seen = 0, eq_seen = 0;
  for (uint base = 0; base < n; base += 1024) {
    const uint i = base + t;
    const uint k = i < n ? k3_dsa_order(sc[i]) : 0u;
    const uint gt = (i < n && k > prefix) ? 1u : 0u, eq = (i < n && k == prefix) ? 1u : 0u;
    const uint gx = simd_prefix_exclusive_sum(gt), ex = simd_prefix_exclusive_sum(eq);
    if (lane == 31) sums[0][sg] = gx + gt, sums[1][sg] = ex + eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gb = 0, eb = 0, gall = 0, eall = 0;
    for (uint g = 0; g < 32; ++g) {
      if (g < sg) gb += sums[0][g], eb += sums[1][g];
      gall += sums[0][g], eall += sums[1][g];
    }
    const uint eq_before = eq_seen + eb + ex;
    const uint take = gt | ((eq && eq_before < need) ? 1u : 0u);
    if (take) out[gt_seen + gb + gx + min(eq_before, need)] = i;
    gt_seen += gall;
    eq_seen += eall;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0) nkeys[r] = a.topk;
}

inline uint2 k3_sparse_split(uint n, uint s) {
  const uint span = TILE * ((n + TILE * SPLITS - 1) / (TILE * SPLITS));
  return uint2(min(s * span, n), min((s + 1) * span, n));
}

// Sparse absorbed MLA over the top-k gathered key positions in `list + r * topk`.
kernel void k3_mla_attend_sparse(device const bfloat* q [[buffer(0)]], device const float* qlat [[buffer(1)]],
                                 device const MlaRow* rows [[buffer(2)]], device const uint* list [[buffer(3)]],
                                 device const uint* nkeys [[buffer(4)]], device float* partial [[buffer(5)]],
                                 constant MlaArgs& a [[buffer(6)]], constant uint& topk [[buffer(7)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tile[TILE * KEY];
  const uint r = tg.z, s = tg.y, hl = tg.x * nsg + sg;
  const uint n = nkeys[r];
  const uint2 span = k3_sparse_split(n, s);
  if (span.x >= span.y) return;
  device const bfloat* keys = k3_keys(a, rows[r]);
  device const uint* rlist = list + ulong(r) * topk;
  const bool live = hl < a.heads;
  float qv[16], qr[2], o[16], m = -INFINITY, l = 0.0f;
  for (int i = 0; i < 16; ++i) qv[i] = live ? qlat[(r * a.heads + hl) * LAT + 16 * lane + i] : 0.0f, o[i] = 0.0f;
  for (int i = 0; i < 2; ++i) qr[i] = live ? float(q[r * a.q_stride + hl * QD + NOPE + 2 * lane + i]) : 0.0f;
  for (uint k0 = span.x; k0 < span.y; k0 += TILE) {
    const uint kn = min(TILE, span.y - k0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < kn * (KEY / 4); i += nsg * 32) {
      const uint j = i / (KEY / 4), col4 = i % (KEY / 4);
      const uint pos = rlist[k0 + j];
      ((threadgroup uint2*)tile)[i] = ((device const uint2*)(keys + ulong(pos) * KEY))[col4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < kn; ++j) {
      threadgroup const bfloat* key = tile + j * KEY;
      float p = 0.0f;
      for (int i = 0; i < 16; ++i) p = fma(qv[i], float(key[16 * lane + i]), p);
      for (int i = 0; i < 2; ++i) p = fma(qr[i], float(key[LAT + 2 * lane + i]), p);
      const float sc = simd_sum(p) * a.scale;
      const float mn = max(m, sc), corr = precise::exp(m - mn), e = precise::exp(sc - mn);
      l = fma(l, corr, e);
      for (int i = 0; i < 16; ++i) o[i] = fma(e, float(key[16 * lane + i]), o[i] * corr);
      m = mn;
    }
  }
  if (!live) return;
  device float* out = partial + ((r * a.heads + hl) * SPLITS + s) * (LAT + 2);
  if (lane == 0) out[0] = m, out[1] = l;
  for (int i = 0; i < 16; ++i) out[2 + 16 * lane + i] = o[i];
}

kernel void k3_mla_merge_sparse(device const float* partial [[buffer(0)]], device const uint* nkeys [[buffer(1)]],
                                device float* olat [[buffer(2)]], constant MlaArgs& a [[buffer(3)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint r = tg.y, hl = tg.x, n = nkeys[r];
  device const float* p = partial + (r * a.heads + hl) * SPLITS * (LAT + 2);
  float M = -INFINITY;
  for (uint s = 0; s < SPLITS && k3_sparse_split(n, s).x < k3_sparse_split(n, s).y; ++s) M = max(M, p[s * (LAT + 2)]);
  float L = 0.0f, acc[2] = {0.0f, 0.0f};
  for (uint s = 0; s < SPLITS && k3_sparse_split(n, s).x < k3_sparse_split(n, s).y; ++s) {
    const float f = precise::exp(p[s * (LAT + 2)] - M);
    L = fma(p[s * (LAT + 2) + 1], f, L);
    for (int i = 0; i < 2; ++i) acc[i] = fma(p[s * (LAT + 2) + 2 + 2 * t + i], f, acc[i]);
  }
  for (int i = 0; i < 2; ++i) olat[(r * a.heads + hl) * LAT + 2 * t + i] = acc[i] / L;
}
