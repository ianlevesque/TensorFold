// Routed MXFP4 experts: a plan grouping a round's (row, rank) pairs by expert, then each expert's weights read once.
#include "kimi_common.h"

// An expert's six checkpoint tensors by GPU address (zero-copy shard buffers or our stacks).
struct ExpertPtrs {
  device const uchar* w1p;
  device const uchar* w1s;
  device const uchar* w3p;
  device const uchar* w3s;
  device const uchar* w2p;
  device const uchar* w2s;
};

struct PlanArgs {
  uint pairs, experts, first, last;
};

constant constexpr uint NOWHERE = 0xFFFFFFFFu;

// Local pairs (first <= expert < last) a slot per active expert in expert order; order inside a slot is storage only.
kernel void k3_route_plan(device const uint* ids [[buffer(0)]], device uint* slots [[buffer(1)]],
                          device uint* nslots [[buffer(2)]], device uint* pairs [[buffer(3)]],
                          device uint* where [[buffer(4)]], constant PlanArgs& a [[buffer(5)]],
                          uint t [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint count[1024], cursor[1024];
  threadgroup uint start[1024], part_n[32], part_s[32];
  for (uint e = t; e < 1024; e += nt) {
    atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = t; p < a.pairs; p += nt) {
    const uint e = ids[p];
    if (e >= a.first && e < a.last) atomic_fetch_add_explicit(&count[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = t < a.experts ? atomic_load_explicit(&count[t], memory_order_relaxed) : 0u;
  const uint before_n = simd_prefix_exclusive_sum(n);
  const uint before_s = simd_prefix_exclusive_sum(n > 0 ? 1u : 0u);
  if (lane == 31) part_n[sg] = before_n + n, part_s[sg] = before_s + (n > 0 ? 1u : 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base_n = 0, base_s = 0;
  for (uint g = 0; g < sg; ++g) base_n += part_n[g], base_s += part_s[g];
  if (t < a.experts) start[t] = base_n + before_n;
  if (t < a.experts && n > 0) {
    slots[3 * (base_s + before_s)] = t;
    slots[3 * (base_s + before_s) + 1] = base_n + before_n;
    slots[3 * (base_s + before_s) + 2] = n;
  }
  if (t == nt - 1) {
    uint total = 0;
    for (uint g = 0; g < nt / 32; ++g) total += part_s[g];
    nslots[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = t; p < a.pairs; p += nt) {
    const uint e = ids[p];
    uint pos = NOWHERE;
    if (e >= a.first && e < a.last) {
      pos = start[e] + atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
      pairs[pos] = p;
    }
    where[p] = pos;
  }
}

struct XpArgs {
  uint K, N, topk, rows_max;
  float beta, lin;
};

// The slot's activation rows (pairs' rows) staged in threadgroup memory, RP rows at a time.
template <int RP>
inline uint k3_stage(threadgroup bfloat* xs, device const bfloat* X, device const uint* pairs, uint first,
                     uint count, uint r0, uint K, uint topk, bool by_row, uint t, uint nt) {
  const uint rn = min(uint(RP), count - r0);
  for (uint r = 0; r < rn; ++r) {
    const uint p = pairs[first + r0 + r];
    device const bfloat* src = X + (by_row ? p / topk : first + r0 + r) * K;
    for (uint i = t; i < K / 4; i += nt) ((threadgroup uint2*)(xs + r * K))[i] = ((device const uint2*)src)[i];
  }
  return rn;
}

// Lane 8o+c runs chain c (groups c, c+8, ...) of output o: per group 32 codes in order from zero, fma by its scale.
template <int RP, int NW>
inline void k3_xp_chains(thread float (&acc)[NW][RP], threadgroup const bfloat* xs, uint K, uint rn,
                         device const uchar* const thread (&wp)[NW], device const uchar* const thread (&ws)[NW],
                         uint c) {
  for (int v = 0; v < NW; ++v)
    for (int r = 0; r < RP; ++r) acc[v][r] = 0.0f;
  for (uint g = c; g < K / 32; g += 8) {
    float p[NW][RP];
    for (int v = 0; v < NW; ++v)
      for (int r = 0; r < RP; ++r) p[v][r] = 0.0f;
    for (int h = 0; h < 2; ++h) {
      float w[NW][16];
      for (int v = 0; v < NW; ++v) {
        const uint2 q = *(device const uint2*)(wp[v] + 16 * g + 8 * h);
        for (int b = 0; b < 8; ++b) {
          const float2 f = k3_fp4_pair(((b < 4 ? q.x : q.y) >> (8 * (b & 3))) & 0xFFu);
          w[v][2 * b] = f.x;
          w[v][2 * b + 1] = f.y;
        }
      }
      for (int r = 0; r < RP; ++r) {
        if (uint(r) >= rn) break;
        threadgroup const bfloat* x = xs + r * K + 32 * g + 16 * h;
        for (int j = 0; j < 16; j += 2) {
          const float2 x2 = float2(*(threadgroup const bfloat2*)(x + j));
          for (int v = 0; v < NW; ++v) {
            p[v][r] = fma(x2.x, w[v][j], p[v][r]);
            p[v][r] = fma(x2.y, w[v][j + 1], p[v][r]);
          }
        }
      }
    }
    for (int v = 0; v < NW; ++v) {
      const float sc = k3_e8m0(ws[v][g]);
      for (int r = 0; r < RP; ++r) acc[v][r] = fma(p[v][r], sc, acc[v][r]);
    }
  }
}

inline float k3_xtree8(float v) {
  v += simd_shuffle_xor(v, 1);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 4);
  return v;
}

// Gate and up (w1, w3) for every pair of the slot's expert, SiTU, bf16 activations by pair position.
template <int RP>
kernel void k3_xp_up(device const bfloat* X [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
                     device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
                     device const uint* pairs [[buffer(4)]], device bfloat* act [[buffer(5)]],
                     constant XpArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[RP * 3584];
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1], count = slots[3 * tg.y + 2];
  const ExpertPtrs w = table[e];
  const uint n = (tg.x * nsg + sg) * 4 + (lane >> 3), c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp[2] = {w.w1p + n * rowb, w.w3p + n * rowb};
  device const uchar* const ws[2] = {w.w1s + n * groups, w.w3s + n * groups};
  for (uint r0 = 0; r0 < count; r0 += RP) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rn = k3_stage<RP>(xs, X, pairs, first, count, r0, a.K, a.topk, true, t, nsg * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[2][RP];
    k3_xp_chains<RP, 2>(acc, xs, a.K, rn, wp, ws, c);
    for (int r = 0; r < RP; ++r) {
      const float gv = float(bfloat(k3_xtree8(acc[0][r]))), uv = float(bfloat(k3_xtree8(acc[1][r])));
      if (c == 0 && uint(r) < rn) act[(first + r0 + r) * a.N + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
    }
  }
}

// Down (w2) for every pair of the slot's expert: bf16 outputs by pair position.
template <int RP>
kernel void k3_xp_down(device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
                       device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
                       device const uint* pairs [[buffer(4)]], device bfloat* out [[buffer(5)]],
                       constant XpArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[RP * 3072];
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1], count = slots[3 * tg.y + 2];
  const ExpertPtrs w = table[e];
  const uint n = (tg.x * nsg + sg) * 4 + (lane >> 3), c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp[1] = {w.w2p + n * rowb};
  device const uchar* const ws[1] = {w.w2s + n * groups};
  for (uint r0 = 0; r0 < count; r0 += RP) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rn = k3_stage<RP>(xs, act, pairs, first, count, r0, a.K, a.topk, false, t, nsg * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[1][RP];
    k3_xp_chains<RP, 1>(acc, xs, a.K, rn, wp, ws, c);
    for (int r = 0; r < RP; ++r) {
      const float v = k3_xtree8(acc[0][r]);
      if (c == 0 && uint(r) < rn) out[(first + r0 + r) * a.N + n] = bfloat(v);
    }
  }
}

// The routed sum in the cluster's order: per expert group fmas from zero, then the tree over groups [g.y, g.y + g.z).
template <typename OutT>
kernel void k3_xp_combine(device const bfloat* out [[buffer(0)]], device const uint* where [[buffer(1)]],
                          device const float* weights [[buffer(2)]], device OutT* y [[buffer(3)]],
                          device const uint* ids [[buffer(4)]], constant XpArgs& a [[buffer(5)]],
                          constant uint3& g [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.N) return;
  float part[8];
  for (uint i = 0; i < 8; ++i) part[i] = 0.0f;
  for (uint k = 0; k < a.topk; ++k) {
    const uint p = where[gid.y * a.topk + k];
    if (p == NOWHERE) continue;
    const uint grp = ids[gid.y * a.topk + k] / g.x - g.y;
    part[grp] = fma(weights[gid.y * a.topk + k], float(out[p * a.N + gid.x]), part[grp]);
  }
  for (uint w = g.z; w > 1; w /= 2)
    for (uint i = 0; i < w / 2; ++i) part[i] = part[2 * i] + part[2 * i + 1];
  y[gid.y * a.N + gid.x] = OutT(part[0]);
}

template [[host_name("k3_xp_combine")]] kernel void k3_xp_combine<bfloat>(device const bfloat*, device const uint*,
    device const float*, device bfloat*, device const uint*, constant XpArgs&, constant uint3&, uint2);
template [[host_name("k3_xp_combine_f32")]] kernel void k3_xp_combine<float>(device const bfloat*, device const uint*,
    device const float*, device float*, device const uint*, constant XpArgs&, constant uint3&, uint2);

#define K3_XP(KIND, RP) \
  template [[host_name("k3_xp_" #KIND "_r" #RP)]] kernel void k3_xp_##KIND<RP>(device const bfloat*, \
      device const ExpertPtrs*, device const uint*, device const uint*, device const uint*, device bfloat*, \
      constant XpArgs&, uint2, uint, uint, uint, uint);
K3_XP(up, 1)
K3_XP(up, 4)
K3_XP(down, 1)
K3_XP(down, 4)

// EXLR8 routed k1p5 job builder + Kimi SiTU(4.0, 25.0) activation for routed and shared EXLR8 experts.
constant constexpr uint K3_EXLR8_MAXH = 24, K3_EXLR8_MAXR = 16;

struct K3Exlr8Job {
  uint k, blocks, base, in_scale;
  uint out_scale, out_sign, out_block, x_col;
  uint y_col, raw, members, count;
};

struct K3Exlr8ExpertDesc {
  uint gate_k[K3_EXLR8_MAXH], gate_base[K3_EXLR8_MAXH], gate_chan[K3_EXLR8_MAXH], gate_block[K3_EXLR8_MAXH];
  uint up_k[K3_EXLR8_MAXH], up_base[K3_EXLR8_MAXH], up_chan[K3_EXLR8_MAXH], up_block[K3_EXLR8_MAXH];
  uint down_k, down_base, down_suh, down_block;
};

struct K3Exlr8JobsArgs {
  uint rows, halves, latent_blocks, topk;
  uint first_e, last_e, gu_cap;
  float routed_scale;
};

kernel void k3_exlr8_moe_jobs(device const uint* slots [[buffer(0)]], device const uint* nslots [[buffer(1)]],
                              device const uint* pairs [[buffer(2)]], device const uint* tids [[buffer(3)]],
                              device const float* tw [[buffer(4)]], device const K3Exlr8ExpertDesc* ex [[buffer(5)]],
                              constant K3Exlr8JobsArgs& a [[buffer(6)]], device K3Exlr8Job* jobs [[buffer(7)]],
                              device uint* members [[buffer(8)]], device float* wts16 [[buffer(9)]],
                              device uint* sv16 [[buffer(10)]], device uint* suh16 [[buffer(11)]],
                              device uint* dispatch [[buffer(12)]], uint t [[thread_index_in_threadgroup]]) {
  const uint n = nslots[0], loc = 128 * a.halves;
  for (uint p = t; p < a.rows * a.topk; p += 256) {
    const uint e = tids[p];
    if (e >= a.first_e && e < a.last_e) {
      const uint le = e - a.first_e;
      wts16[p] = tw[p] * a.routed_scale;
      sv16[p] = ex[le].down_block;
      suh16[p] = ex[le].down_suh;
    } else {
      wts16[p] = 0.0f;
      sv16[p] = 0u;
      suh16[p] = 0u;
    }
  }
  for (uint i = t; i < n; i += 256) {
    const uint e = slots[3 * i], first = slots[3 * i + 1], cnt = slots[3 * i + 2];
    device const K3Exlr8ExpertDesc& d = ex[e - a.first_e];
    const uint gm = i * 2 * K3_EXLR8_MAXR, dm = gm + K3_EXLR8_MAXR;
    for (uint j = 0; j < cnt; ++j) {
      const uint p = pairs[first + j];
      const uint r = p / a.topk;
      members[gm + j] = (r << 16) | p;
      members[dm + j] = (p << 16) | p;
    }
    for (uint h = 0; h < a.halves; ++h) {
      const uint c = 128 * h;
      jobs[i * 2 * a.halves + 2 * h] = K3Exlr8Job{d.gate_k[h], a.latent_blocks, d.gate_base[h], d.gate_block[h], d.gate_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, c, 0, gm, cnt};
      jobs[i * 2 * a.halves + 2 * h + 1] = K3Exlr8Job{d.up_k[h], a.latent_blocks, d.up_base[h], d.up_block[h], d.up_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, loc + c, 0, gm, cnt};
    }
    for (uint ob = 0; ob < a.latent_blocks; ++ob) {
      jobs[a.gu_cap + i * a.latent_blocks + ob] = K3Exlr8Job{d.down_k, a.halves, d.down_base + ob * a.halves, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0, 128 * ob, 1, dm, cnt};
    }
  }
  if (t == 0) {
    dispatch[0] = n * 2 * a.halves, dispatch[1] = 1, dispatch[2] = 1;
    dispatch[4] = n * a.latent_blocks, dispatch[5] = 1, dispatch[6] = 1;
  }
}

struct K3Exlr8PromptJobsArgs {
  uint rows, halves, latent_blocks, topk;
  uint first_e, last_e, one_gu_cap, one_down_cap;
  uint small_gu_cap, small_down_cap, nax_gu_cap, nax_m_base;
  float routed_scale;
  uint small_m_base, nax_down_cap, wide_m_base;
};

// Full-window EXLR8 routed job builder (up to 1024 rows x topk 16): O(total_picks) parallel atomic histogram + 4 buckets:
// Bucket 0 (1 row -> tf_exlr8_project_1), Bucket 1 (2..16 rows -> tf_exlr8_prompt_nax16),
// Bucket 2 (17..32 rows -> tf_exlr8_prompt_nax), Bucket 3 (33+ rows -> tf_exlr8_prompt_nax64).
kernel void k3_exlr8_moe_jobs_prompt(device const uint* tids [[buffer(0)]], device const float* tw [[buffer(1)]],
                                     device const K3Exlr8ExpertDesc* ex [[buffer(2)]],
                                     constant K3Exlr8PromptJobsArgs& a [[buffer(3)]], device uint* where [[buffer(4)]],
                                     device K3Exlr8Job* jobs [[buffer(5)]], device uint* members [[buffer(6)]],
                                     device float* wts [[buffer(7)]], device uint* sv [[buffer(8)]],
                                     device uint* suh [[buffer(9)]], device uint* dispatch [[buffer(10)]],
                                     uint t [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint e_cnt[1024];
  threadgroup atomic_uint e_cur[1024];
  threadgroup ushort one_off[1025];
  threadgroup ushort small_off[1025];
  threadgroup ushort nax_off[1025];
  threadgroup ushort wide_off[1025];
  const uint total_picks = a.rows * a.topk;
  const uint local_n = a.last_e - a.first_e;
  const uint loc = 128u * a.halves;

  if (t < local_n) {
    atomic_store_explicit(&e_cnt[t], 0u, memory_order_relaxed);
    atomic_store_explicit(&e_cur[t], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint p = t; p < total_picks; p += 1024u) {
    const uint e = tids[p];
    if (e >= a.first_e && e < a.last_e) {
      const uint le = e - a.first_e;
      atomic_fetch_add_explicit(&e_cnt[le], 1u, memory_order_relaxed);
      where[p] = p;
      wts[p] = tw[p] * a.routed_scale;
      sv[p] = ex[le].down_block;
      suh[p] = ex[le].down_suh;
    } else {
      where[p] = NOWHERE;
      wts[p] = 0.0f;
      sv[p] = 0u;
      suh[p] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t < local_n) {
    const uint n = atomic_load_explicit(&e_cnt[t], memory_order_relaxed);
    one_off[t + 1] = ushort((n >= 1u && n <= 2u) ? 1u : 0u);
    small_off[t + 1] = ushort((n >= 3u && n <= 16u) ? 1u : 0u);
    nax_off[t + 1] = ushort((n >= 17u && n <= 32u) ? 1u : 0u);
    wide_off[t + 1] = ushort(n >= 33u ? (n + 63u) / 64u : 0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    one_off[0] = 0;
    small_off[0] = 0;
    nax_off[0] = 0;
    wide_off[0] = 0;
    for (uint le = 0; le < local_n; ++le) {
      one_off[le + 1] = ushort(uint(one_off[le + 1]) + uint(one_off[le]));
      small_off[le + 1] = ushort(uint(small_off[le + 1]) + uint(small_off[le]));
      nax_off[le + 1] = ushort(uint(nax_off[le + 1]) + uint(nax_off[le]));
      wide_off[le + 1] = ushort(uint(wide_off[le + 1]) + uint(wide_off[le]));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint p = t; p < total_picks; p += 1024u) {
    const uint e = tids[p];
    if (e < a.first_e || e >= a.last_e) continue;
    const uint le = e - a.first_e;
    const uint n = atomic_load_explicit(&e_cnt[le], memory_order_relaxed);
    const uint idx = atomic_fetch_add_explicit(&e_cur[le], 1u, memory_order_relaxed);
    const uint r = p / a.topk;
    if (n <= 2u) {
      const uint gm = uint(one_off[le]) * 4u;
      members[gm + idx] = (r << 16) | p;
      members[gm + 2u + idx] = (p << 16) | p;
    } else if (n <= 16u) {
      const uint gm = a.small_m_base + uint(small_off[le]) * 32u;
      members[gm + idx] = (r << 16) | p;
      members[gm + 16u + idx] = (p << 16) | p;
    } else if (n <= 32u) {
      const uint gm = a.nax_m_base + uint(nax_off[le]) * 64u;
      members[gm + idx] = (r << 16) | p;
      members[gm + 32u + idx] = (p << 16) | p;
    } else {
      const uint w0 = uint(wide_off[le]);
      const uint m = a.wide_m_base + (w0 + idx / 64u) * 128u + (idx % 64u);
      members[m] = (r << 16) | p;
      members[m + 64u] = (p << 16) | p;
    }
  }

  const uint small_gu_base = a.one_gu_cap + a.one_down_cap;
  const uint small_down_base = small_gu_base + a.small_gu_cap;
  const uint nax_gu_base = small_down_base + a.small_down_cap;
  const uint nax_down_base = nax_gu_base + a.nax_gu_cap;
  const uint wide_gu_base = nax_down_base + a.nax_down_cap;
  const uint wide_down_base = wide_gu_base + a.nax_gu_cap;

  if (t < local_n) {
    const uint n = atomic_load_explicit(&e_cnt[t], memory_order_relaxed);
    device const K3Exlr8ExpertDesc& d = ex[t];
    if (n >= 1u && n <= 2u) {
      const uint o0 = uint(one_off[t]);
      const uint gm = o0 * 4u, dm = gm + 2u;
      for (uint h = 0; h < a.halves; ++h) {
        const uint c = 128u * h;
        jobs[o0 * 2u * a.halves + 2u * h] = K3Exlr8Job{d.gate_k[h], a.latent_blocks, d.gate_base[h], d.gate_block[h], d.gate_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, c, 0, gm, n};
        jobs[o0 * 2u * a.halves + 2u * h + 1u] = K3Exlr8Job{d.up_k[h], a.latent_blocks, d.up_base[h], d.up_block[h], d.up_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, loc + c, 0, gm, n};
      }
      for (uint ob = 0; ob < a.latent_blocks; ++ob) {
        jobs[a.one_gu_cap + o0 * a.latent_blocks + ob] = K3Exlr8Job{d.down_k, a.halves, d.down_base + ob * a.halves, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0, 128u * ob, 1, dm, n};
      }
    } else if (n >= 3u && n <= 16u) {
      const uint s0 = uint(small_off[t]);
      const uint gm = a.small_m_base + s0 * 32u, dm = gm + 16u;
      for (uint h = 0; h < a.halves; ++h) {
        const uint c = 128u * h;
        jobs[small_gu_base + s0 * 2u * a.halves + 2u * h] = K3Exlr8Job{d.gate_k[h], a.latent_blocks, d.gate_base[h], d.gate_block[h], d.gate_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, c, 0, gm, n};
        jobs[small_gu_base + s0 * 2u * a.halves + 2u * h + 1u] = K3Exlr8Job{d.up_k[h], a.latent_blocks, d.up_base[h], d.up_block[h], d.up_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, loc + c, 0, gm, n};
      }
      for (uint ob = 0; ob < a.latent_blocks; ++ob) {
        jobs[small_down_base + s0 * a.latent_blocks + ob] = K3Exlr8Job{d.down_k, a.halves, d.down_base + ob * a.halves, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0, 128u * ob, 1, dm, n};
      }
    } else if (n >= 17u && n <= 32u) {
      const uint n0 = uint(nax_off[t]);
      const uint gm = a.nax_m_base + n0 * 64u, dm = gm + 32u;
      for (uint h = 0; h < a.halves; ++h) {
        const uint c = 128u * h;
        jobs[nax_gu_base + n0 * 2u * a.halves + 2u * h] = K3Exlr8Job{d.gate_k[h], a.latent_blocks, d.gate_base[h], d.gate_block[h], d.gate_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, c, 0, gm, n};
        jobs[nax_gu_base + n0 * 2u * a.halves + 2u * h + 1u] = K3Exlr8Job{d.up_k[h], a.latent_blocks, d.up_base[h], d.up_block[h], d.up_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, loc + c, 0, gm, n};
      }
      for (uint ob = 0; ob < a.latent_blocks; ++ob) {
        jobs[nax_down_base + n0 * a.latent_blocks + ob] = K3Exlr8Job{d.down_k, a.halves, d.down_base + ob * a.halves, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0, 128u * ob, 1, dm, n};
      }
    } else if (n >= 33u) {
      const uint w0 = uint(wide_off[t]), w1 = uint(wide_off[t + 1]);
      const uint tiles = w1 - w0;
      for (uint i = 0; i < tiles; ++i) {
        const uint tile = w0 + i, tc = min(64u, n - 64u * i);
        const uint gm = a.wide_m_base + tile * 128u, dm = gm + 64u;
        for (uint h = 0; h < a.halves; ++h) {
          const uint c = 128u * h;
          jobs[wide_gu_base + tile * 2u * a.halves + 2u * h] = K3Exlr8Job{d.gate_k[h], a.latent_blocks, d.gate_base[h], d.gate_block[h], d.gate_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, c, 0, gm, tc};
          jobs[wide_gu_base + tile * 2u * a.halves + 2u * h + 1u] = K3Exlr8Job{d.up_k[h], a.latent_blocks, d.up_base[h], d.up_block[h], d.up_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, loc + c, 0, gm, tc};
        }
        for (uint ob = 0; ob < a.latent_blocks; ++ob) {
          jobs[wide_down_base + tile * a.latent_blocks + ob] = K3Exlr8Job{d.down_k, a.halves, d.down_base + ob * a.halves, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0, 128u * ob, 1, dm, tc};
        }
      }
    }
  }

  if (t == 0) {
    const uint one_total = uint(one_off[local_n]);
    const uint small_total = uint(small_off[local_n]);
    const uint nax_total = uint(nax_off[local_n]);
    const uint wide_total = uint(wide_off[local_n]);
    const uint pair_small = (a.rows > 16u) ? 2u : 1u;
    dispatch[0] = one_total * 2u * a.halves, dispatch[1] = 1u, dispatch[2] = 1u, dispatch[3] = 0u;
    dispatch[4] = one_total * a.latent_blocks, dispatch[5] = 1u, dispatch[6] = 1u, dispatch[7] = 0u;
    dispatch[8] = small_total * (2u * a.halves / pair_small), dispatch[9] = 1u, dispatch[10] = 1u, dispatch[11] = 0u;
    dispatch[12] = small_total * (a.latent_blocks / pair_small), dispatch[13] = 1u, dispatch[14] = 1u, dispatch[15] = 0u;
    dispatch[16] = nax_total * a.halves, dispatch[17] = 1u, dispatch[18] = 1u, dispatch[19] = 0u;
    dispatch[20] = nax_total * (a.latent_blocks / 2u), dispatch[21] = 1u, dispatch[22] = 1u, dispatch[23] = 0u;
    dispatch[24] = wide_total * 2u * a.halves, dispatch[25] = 1u, dispatch[26] = 1u, dispatch[27] = 0u;
    dispatch[28] = wide_total * a.latent_blocks, dispatch[29] = 1u, dispatch[30] = 1u, dispatch[31] = 0u;
  }
}

struct SituArgs {
  uint rows, N, check_where, z_cols;
  float beta, lin;
};

// Kimi's SiTU(beta=4.0, lin=25.0) on bf16 gate|up [rows, 2*N] -> bf16 act [rows, N]; zeros z [rows, z_cols] when where[r]==NOWHERE.
kernel void k3_situ_mul(device const bfloat* gu [[buffer(0)]], device bfloat* act [[buffer(1)]],
                        device const uint* where [[buffer(2)]], device float* z [[buffer(3)]],
                        constant SituArgs& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x, r = gid.y;
  if (r >= a.rows) return;
  const bool inactive = a.check_where != 0 && where[r] == NOWHERE;
  if (col < a.N) {
    if (inactive) {
      act[ulong(r) * a.N + col] = bfloat(0.0f);
    } else {
      const float g = float(gu[ulong(r) * (2 * a.N) + col]);
      const float u = float(gu[ulong(r) * (2 * a.N) + a.N + col]);
      act[ulong(r) * a.N + col] = bfloat(k3_situ(g, u, a.beta, a.lin));
    }
  }
  if (inactive && col < a.z_cols) {
    z[ulong(r) * a.z_cols + col] = 0.0f;
  }
}

struct SituRotateArgs {
  uint rows, halves, check_where, z_blocks;
  uint fixed_scale, per_row_scale, split_gu;
  float beta, lin;
};

// Exact unnormalized 128-wide Sylvester FWHT matching tf_exlr8_fwht bit-for-bit.
inline void k3_fwht(thread float (&v)[4], uint lane) {
  for (ushort d = 1; d < 32; d <<= 1) {
    for (uint q = 0; q < 4; ++q) {
      const float other = simd_shuffle_xor(v[q], d);
      v[q] = (lane & d) ? other - v[q] : v[q] + other;
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
}

// Fused SiTU(beta, lin) + bf16 round + per-channel fp16 suh scale + 128-wide register FWHT into rot_act [rows, halves*128].
// Skips remote pairs (where[p] == NOWHERE) on TP=2 while zeroing z [p, z_blocks*128], eliminating act_buf/sh_act round-trips.
kernel void k3_situ_rotate(device const bfloat* gu [[buffer(0)]], const device half* halves [[buffer(1)]],
                           const device uint* suh [[buffer(2)]], const device uint* where [[buffer(3)]],
                           device float* rot_act [[buffer(4)]], device float* z [[buffer(5)]],
                           constant SituRotateArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint block = tg.x * 8u + sg, p = tg.y;
  if (p >= a.rows) return;
  const bool inactive = (a.check_where != 0u) && (where[p] == NOWHERE);
  if (inactive) {
    if (block < a.z_blocks) {
      const ulong z_base = ulong(p) * (ulong(a.z_blocks) * 128ul) + ulong(block) * 128ul;
      for (uint q = 0; q < 4u; ++q) z[z_base + lane + 32u * q] = 0.0f;
    }
    return;
  }
  if (block >= a.halves) return;
  const uint N = a.halves * 128u;
  const uint scale_off = a.per_row_scale != 0u ? suh[p] : a.fixed_scale;
  const uint base = block * 128u;
  float v[4];
  if (a.split_gu >= 2u) {
    device const float* gu_f = reinterpret_cast<device const float*>(gu);
    const ulong stride_s = 2ul * ulong(N);
    const ulong gu_row_s = ulong(p) * ulong(a.split_gu) * stride_s;
    for (uint q = 0; q < 4u; ++q) {
      const uint c = base + lane + 32u * q;
      float gs = 0.0f, us = 0.0f;
      for (uint sp = 0u; sp < a.split_gu; ++sp) {
        gs += gu_f[gu_row_s + ulong(sp) * stride_s + c];
        us += gu_f[gu_row_s + ulong(sp) * stride_s + N + c];
      }
      float x = float(bfloat(k3_situ(float(bfloat(gs)), float(bfloat(us)), a.beta, a.lin)));
      if (scale_off != 0xFFFFFFFFu) x *= float(halves[scale_off + c]);
      v[q] = x;
    }
  } else {
    const ulong gu_row = ulong(p) * (2ul * ulong(N));
    for (uint q = 0; q < 4u; ++q) {
      const uint c = base + lane + 32u * q;
      const float g = float(gu[gu_row + c]);
      const float u = float(gu[gu_row + N + c]);
      float x = float(bfloat(k3_situ(g, u, a.beta, a.lin)));
      if (scale_off != 0xFFFFFFFFu) x *= float(halves[scale_off + c]);
      v[q] = x;
    }
  }
  k3_fwht(v, lane);
  const ulong r_base = ulong(p) * ulong(N) + base;
  for (uint q = 0; q < 4u; ++q) rot_act[r_base + lane + 32u * q] = v[q];
}
