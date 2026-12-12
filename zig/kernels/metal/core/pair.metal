// Two Macs' tensor-parallel exchanges inside a command buffer: post, wait for the peer's half, add in rank order.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint POSTED = 0, GAVE_UP = 16;
constant constexpr uint FAST_POSTED_LO = 32, FAST_POSTED_HI = 33;
constant constexpr uint FAST_LANDED_LO = 64, FAST_LANDED_HI = 65;

// Single-threadgroup in-encoder atomic fast-sync seam (flanked by MTLBarrierScopeBuffers):
// publishes 64-bit seam x to the host MCDMA relay thread and waits for the peer's RDMA signal without closing the encoder.
kernel void pair_fast_seam(device atomic_uint* sync [[buffer(0)]], constant uint2& x64 [[buffer(1)]],
                           uint t [[thread_index_in_threadgroup]]) {
  if (t != 0u) return;
  if (atomic_load_explicit(&sync[GAVE_UP], memory_order_relaxed) != 0u) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  atomic_store_explicit(&sync[FAST_POSTED_LO], x64.x, memory_order_relaxed);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  atomic_store_explicit(&sync[FAST_POSTED_HI], x64.y, memory_order_relaxed);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  uint polls = 0u;
  while (true) {
    if (atomic_load_explicit(&sync[GAVE_UP], memory_order_relaxed) != 0u) break;
    const uint hi = atomic_load_explicit(&sync[FAST_LANDED_HI], memory_order_relaxed);
    const uint lo = atomic_load_explicit(&sync[FAST_LANDED_LO], memory_order_relaxed);
    if (hi > x64.y || (hi == x64.y && lo >= x64.x)) break;
    if (++polls > 2000000000u) {
      atomic_fetch_add_explicit(&sync[GAVE_UP], 1u, memory_order_relaxed);
      break;
    }
  }
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

// Thread 0 posts exchange x (the host then sends this rank's part) and polls until the peer's part has landed.
inline void pair_post_wait(device atomic_uint* sync, device atomic_uint* flag, uint x, uint t) {
  if (t != 0) return;
  atomic_store_explicit(&sync[POSTED], x, memory_order_relaxed);
  uint polls = 0;
  while (int(atomic_load_explicit(flag, memory_order_relaxed) - x) < 0) {
    if (++polls > 400000000u) {
      atomic_fetch_add_explicit(&sync[GAVE_UP], 1u, memory_order_relaxed);
      return;
    }
  }
}

inline float pair_lanes(float v) {
  for (ushort d = 16; d > 0; d >>= 1) v += simd_shuffle_xor(v, d);
  return v;
}

struct PairRows {
  uint width, stride, rank, x;
  float eps, pad0, pad1, pad2;
};

// Row r: h += (rank 0's part + rank 1's part), then y = w * (h / rms(h)); the peer's words read as atomics.
kernel void pair_add_rms(device atomic_uint* sync [[buffer(0)]], device atomic_uint* flag [[buffer(1)]],
                         constant PairRows& a [[buffer(2)]], const device float* mine [[buffer(3)]],
                         device atomic_uint* peer [[buffer(4)]], device float* h [[buffer(5)]],
                         const device bfloat* w [[buffer(6)]], device float* y [[buffer(7)]],
                         uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  pair_post_wait(sync, flag, a.x, t);
  threadgroup_barrier(mem_flags::mem_device);
  device float* x = h + ulong(r) * a.stride;
  float s = 0.0f;
  for (uint i = t; i < a.width; i += 256) {
    const ulong at = ulong(r) * a.width + i;
    const float other = as_type<float>(atomic_load_explicit(&peer[at], memory_order_relaxed));
    const float sum = a.rank == 0 ? mine[at] + other : other + mine[at];
    const float v = x[i] + sum;
    x[i] = v;
    s = fma(v, v, s);
  }
  s = pair_lanes(s);
  if (lane == 0) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint g = 0; g < 8; ++g) var += part[g];
  const float rs = precise::rsqrt(var / float(a.width) + a.eps);
  for (uint i = t; i < a.width; i += 256) y[ulong(r) * a.stride + i] = float(w[i]) * (x[i] * rs);
}

// Row r's argmax over this rank's logits (n of them, from vocabulary id lo): (value, id), the lower id on a tie.
kernel void pair_argmax(const device float* logits [[buffer(0)]], constant uint4& dims [[buffer(1)]],
                        device uint* out [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const device float* x = logits + ulong(r) * dims.x;
  float best = -INFINITY;
  uint at = 0xFFFFFFFFu;
  for (uint i = t; i < dims.z; i += 1024) {
    const float v = x[i];
    if (v > best) best = v, at = dims.y + i;
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o);
    const uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) best = ob, at = oa;
  }
  threadgroup float vb[32];
  threadgroup uint va[32];
  if (lane == 0) vb[sg] = best, va[sg] = at;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  best = vb[lane];
  at = va[lane];
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o);
    const uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) best = ob, at = oa;
  }
  if (lane == 0) out[2 * r] = as_type<uint>(best), out[2 * r + 1] = at;
}

// Post, wait for the peer's halves, then each row's pick: the larger value, the lower id on a tie (one Mac's argmax).
kernel void pair_pick(device atomic_uint* sync [[buffer(0)]], device atomic_uint* flag [[buffer(1)]],
                      constant uint2& rx [[buffer(2)]], const device uint* mine [[buffer(3)]],
                      device atomic_uint* peer [[buffer(4)]], device uint* picks [[buffer(5)]],
                      uint t [[thread_index_in_threadgroup]]) {
  pair_post_wait(sync, flag, rx.y, t);
  if (t != 0) return;
  for (uint r = 0; r < rx.x; ++r) {
    const float vm = as_type<float>(mine[2 * r]);
    const uint am = mine[2 * r + 1];
    const float vp = as_type<float>(atomic_load_explicit(&peer[2 * r], memory_order_relaxed));
    const uint ap = atomic_load_explicit(&peer[2 * r + 1], memory_order_relaxed);
    picks[r] = (vp > vm || (vp == vm && ap < am)) ? ap : am;
  }
}

// One Mac (no link): h += the staged part, y = w * h/rms(h); pair_add_rms without the wait or peer half.
kernel void pair_solo_add_rms(constant PairRows& a [[buffer(0)]], const device float* mine [[buffer(1)]],
                              device float* h [[buffer(2)]], const device bfloat* w [[buffer(3)]], device float* y [[buffer(4)]],
                              uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  device float* x = h + ulong(r) * a.stride;
  float s = 0.0f;
  for (uint i = t; i < a.width; i += 256) {
    const float v = x[i] + mine[ulong(r) * a.width + i];
    x[i] = v;
    s = fma(v, v, s);
  }
  s = pair_lanes(s);
  if (lane == 0) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint g = 0; g < 8; ++g) var += part[g];
  const float rs = precise::rsqrt(var / float(a.width) + a.eps);
  for (uint i = t; i < a.width; i += 256) y[ulong(r) * a.stride + i] = float(w[i]) * (x[i] * rs);
}

// One Mac (no link): each row's argmax over the whole vocabulary (n logits from id lo), the lower id on a tie.
kernel void pair_solo_argmax(const device float* logits [[buffer(0)]], constant uint4& dims [[buffer(1)]],
                             device uint* picks [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const device float* x = logits + ulong(r) * dims.x;
  float best = -INFINITY;
  uint at = 0xFFFFFFFFu;
  for (uint i = t; i < dims.z; i += 1024) {
    const float v = x[i];
    if (v > best) best = v, at = dims.y + i;
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o);
    const uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) best = ob, at = oa;
  }
  threadgroup float vb[32];
  threadgroup uint va[32];
  if (lane == 0) vb[sg] = best, va[sg] = at;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  best = vb[lane];
  at = va[lane];
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o);
    const uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) best = ob, at = oa;
  }
  if (lane == 0) picks[r] = at;
}

// Row r: out = bf16(rank 0's fp32 part + rank 1's fp32 part) after the SharedEvent seam has landed both parts.
kernel void pair_sum_bf16(device atomic_uint* sync [[buffer(0)]], constant PairRows& a [[buffer(1)]],
                          const device float* mine [[buffer(2)]], device atomic_uint* peer [[buffer(3)]],
                          device bfloat* out [[buffer(4)]],
                          uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  if (atomic_load_explicit(&sync[GAVE_UP], memory_order_relaxed) != 0u) {
    device ushort* out_bits = reinterpret_cast<device ushort*>(out);
    for (uint i = t; i < a.width; i += 256) out_bits[ulong(r) * a.stride + i] = 0x7FC0u;
    return;
  }
  for (uint i = t; i < a.width; i += 256) {
    const ulong at = ulong(r) * a.width + i;
    const float other = as_type<float>(atomic_load_explicit(&peer[at], memory_order_relaxed));
    const float sum = a.rank == 0 ? mine[at] + other : other + mine[at];
    out[ulong(r) * a.stride + i] = bfloat(sum);
  }
}

kernel void pair_solo_sum_bf16(constant PairRows& a [[buffer(0)]], const device float* mine [[buffer(1)]],
                               device bfloat* out [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]]) {
  for (uint i = t; i < a.width; i += 256) {
    out[ulong(r) * a.stride + i] = bfloat(mine[ulong(r) * a.width + i]);
  }
}

inline float pair_bf16_lo(uint word) { return as_type<float>(word << 16); }
inline float pair_bf16_hi(uint word) { return as_type<float>(word & 0xFFFF0000u); }

// Row r: out = bf16(rank 0's bf16 part + rank 1's bf16 part) over 2 B/elem wire payloads (a.width even).
kernel void pair_sum_bf16_wire(device atomic_uint* sync [[buffer(0)]], constant PairRows& a [[buffer(1)]],
                               const device uint* mine [[buffer(2)]], device atomic_uint* peer [[buffer(3)]],
                               device uint* out [[buffer(4)]],
                               uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint hw = a.width / 2u, ow = a.stride / 2u;
  if (atomic_load_explicit(&sync[GAVE_UP], memory_order_relaxed) != 0u) {
    for (uint i = t; i < hw; i += 256u) out[ulong(r) * ow + i] = 0x7FC07FC0u;
    return;
  }
  for (uint i = t; i < hw; i += 256u) {
    const ulong at = ulong(r) * hw + i;
    const uint mw = mine[at];
    const uint pw = atomic_load_explicit(&peer[at], memory_order_relaxed);
    const uint r0 = a.rank == 0u ? mw : pw;
    const uint r1 = a.rank == 0u ? pw : mw;
    const bfloat s0 = bfloat(pair_bf16_lo(r0) + pair_bf16_lo(r1));
    const bfloat s1 = bfloat(pair_bf16_hi(r0) + pair_bf16_hi(r1));
    out[ulong(r) * ow + i] = as_type<uint>(bfloat2(s0, s1));
  }
}

kernel void pair_solo_sum_bf16_wire(constant PairRows& a [[buffer(0)]], const device uint* mine [[buffer(1)]],
                                    device uint* out [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                                    uint t [[thread_index_in_threadgroup]]) {
  const uint hw = a.width / 2u, ow = a.stride / 2u;
  for (uint i = t; i < hw; i += 256u) {
    out[ulong(r) * ow + i] = mine[ulong(r) * hw + i];
  }
}

// Row r: gather rank 0's and rank 1's bf16 halves (a.width bf16 values = a.width/2 u32 words each) into out [rows, 2*a.width].
kernel void pair_gather_bf16(device atomic_uint* sync [[buffer(0)]], constant PairRows& a [[buffer(1)]],
                             const device uint* mine [[buffer(2)]], device atomic_uint* peer [[buffer(3)]],
                             device uint* out [[buffer(4)]],
                             uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint hw = a.width / 2, ow = a.stride / 2;
  const uint m0 = a.rank == 0 ? 0u : hw;
  const uint p0 = a.rank == 0 ? hw : 0u;
  if (atomic_load_explicit(&sync[GAVE_UP], memory_order_relaxed) != 0u) {
    for (uint i = t; i < hw; i += 256) {
      out[ulong(r) * ow + m0 + i] = 0x7FC07FC0u;
      out[ulong(r) * ow + p0 + i] = 0x7FC07FC0u;
    }
    return;
  }
  for (uint i = t; i < hw; i += 256) {
    const ulong at = ulong(r) * hw + i;
    out[ulong(r) * ow + m0 + i] = mine[at];
    out[ulong(r) * ow + p0 + i] = atomic_load_explicit(&peer[at], memory_order_relaxed);
  }
}

kernel void pair_solo_gather_bf16(constant PairRows& a [[buffer(0)]], const device uint* mine [[buffer(1)]],
                                  device uint* out [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                                  uint t [[thread_index_in_threadgroup]]) {
  const uint hw = a.width / 2, ow = a.stride / 2;
  for (uint i = t; i < hw; i += 256) {
    out[ulong(r) * ow + i] = mine[ulong(r) * hw + i];
  }
}
