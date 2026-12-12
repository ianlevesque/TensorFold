//! Kimi K3 / K3.1 EXLR8 v4 checkpoint loader and LatentMoE (`k1p5` routed + `shared.k2` shared) Metal dispatch.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const ex = core.exlr8;
const op = core.exlr8_projection;
const pp = core.exlr8_prompt;
const Pair = core.pair.Pair;
const st = ex.safetensors;
const config = @import("config.zig");
const kernels = @import("kernels.zig");
const weights = @import("weights.zig");
const store = @import("store.zig");
const prepare = @import("prepare.zig");
const parallel = @import("parallel.zig");
const Scratch = @import("round.zig").Scratch;
const Config = config.Config;
const Tensor = store.Tensor;
const Proj = ex.experts.Proj;

pub const max_sub_rows: u32 = 1;
pub const one_max_experts: u32 = 1024;
pub const small_max_experts: u32 = 1024;
pub const nax_max_tiles: u32 = 2048;
pub const wide_max_tiles: u32 = 2048;
pub const one_gu_cap: u32 = one_max_experts * 48; // 24 gate + 24 up jobs per 1-row expert
pub const one_down_cap: u32 = one_max_experts * 28; // 28 output-block jobs per 1-row expert
pub const small_gu_cap: u32 = small_max_experts * 48; // 24 gate + 24 up jobs per 2..16-row NAX16 expert
pub const small_down_cap: u32 = small_max_experts * 28; // 28 output-block jobs per 2..16-row NAX16 expert
pub const nax_gu_cap: u32 = nax_max_tiles * 48; // 24 gate + 24 up jobs per 17..32-row NAX32 tile
pub const nax_down_cap: u32 = nax_max_tiles * 28; // 28 output-block jobs per 17..32-row NAX32 tile
pub const wide_gu_cap: u32 = wide_max_tiles * 48; // 24 gate + 24 up jobs per 33..64-row NAX64 tile
pub const wide_down_cap: u32 = wide_max_tiles * 28; // 28 output-block jobs per 33..64-row NAX64 tile
pub const small_m_base: u32 = one_max_experts * 4;
pub const nax_m_base: u32 = small_m_base + small_max_experts * 32;
pub const wide_m_base: u32 = nax_m_base + nax_max_tiles * 64;
pub const gu_job_cap: u32 = one_gu_cap;
pub const down_job_cap: u32 = one_down_cap;

pub fn isExlr8Dir(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) bool {
    const p = std.fs.path.join(gpa, &.{ dir, "dense", "exlr8-vocab.safetensors" }) catch return false;
    defer gpa.free(p);
    _ = std.Io.Dir.cwd().statFile(io, p, .{}) catch return false;
    return true;
}

pub fn exlr8WeightBytes(c: Config, tp: u32) struct { dense_prepared: u64, experts_mapped: u64 } {
    const H: u64 = c.hidden;
    const kh: u64 = (c.kda_heads + tp - 1) / tp;
    const kw: u64 = kh * c.kda_dim;
    const mh: u64 = (c.mla_heads + tp - 1) / tp;
    const dc: u64 = (c.dense_inter / 32 + tp - 1) / tp * 32;
    const voc: u64 = (c.vocab + tp - 1) / tp;
    var dense_b: u64 = (c.vocab * H + voc * H + 3 * H) * 2; // embed (replicated) + sliced lm_head + norms
    for (0..c.layers) |li| {
        const i: u32 = @intCast(li);
        dense_b += 6 * H * 2;
        if (c.kind(i) == .kda) {
            dense_b += (4 * kw * H + kw * H + c.kda_dim * H + kw * c.kda_dim + kh * H) * 2;
            dense_b += (3 * c.kdaWidth() * c.conv + c.kda_heads + c.kdaWidth() + c.kda_dim) * 4;
        } else {
            dense_b += (c.q_lora * H + c.q_lora + mh * c.qHead() * c.q_lora + (c.kv_lora + c.rope) * H + c.kv_lora + mh * (c.nope + c.v_dim) * c.kv_lora + mh * c.v_dim * H + H * mh * c.v_dim) * 2;
            if (c.dsa) |d| dense_b += (d.heads * d.dim * c.q_lora + d.dim * H + 2 * d.dim + d.heads * H) * 2;
        }
        if (!c.isMoe(i)) {
            dense_b += 3 * dc * H * 2;
        } else {
            dense_b += (c.experts * H + c.latent * H + c.latent + H * c.latent) * 2 + c.experts * 4;
        }
    }
    const local_e: u64 = (c.experts + tp - 1) / tp;
    const routed_per_layer: u64 = local_e * 3 * (c.moe_inter / 128) * (c.latent * 24); // k1p5: 3 halves * 8 * 3584 = 86016 B/unit
    const shared_per_layer: u64 = 3 * (c.shared_inter / 128) * (H * 32); // k2: 4 halves * 8 * 7168 = 229376 B/unit (full file mapped)
    const moe_layers: u64 = c.layers - c.dense_layers;
    return .{
        .dense_prepared = dense_b,
        .experts_mapped = moe_layers * (routed_per_layer + shared_per_layer + (16 << 20)),
    };
}

pub const Exlr8MoeLayer = struct {
    routed_file: st.File,
    shared_file: ?st.File = null,
    routed_weights: mtl.Buffer,
    shared_weights: mtl.Buffer,
    routed_bases: mtl.Buffer,
    routed_halves: mtl.Buffer,
    routed_signs: mtl.Buffer,
    routed_desc: mtl.Buffer,
    shared_bases: mtl.Buffer,
    shared_halves: mtl.Buffer,
    shared_signs: mtl.Buffer,
    shared_gu_jobs: mtl.Buffer,
    shared_gu_split2_jobs: mtl.Buffer,
    shared_down_jobs: mtl.Buffer,
    shared_down_split2_jobs: mtl.Buffer,
    shared_sv_buf: mtl.Buffer,
    shared_down_suh: u32,
    shared_down_block: u32,
    local_sh_halves: u32,
    first_e: u32,
    last_e: u32,

    pub fn buffers(l: *const Exlr8MoeLayer, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        try out.appendSlice(gpa, &.{
            l.routed_weights,        l.routed_bases,           l.routed_halves,  l.routed_signs, l.routed_desc,
            l.shared_bases,          l.shared_halves,          l.shared_signs,   l.shared_gu_jobs,
            l.shared_gu_split2_jobs, l.shared_down_jobs,       l.shared_down_split2_jobs,
            l.shared_sv_buf,
        });
        if (l.shared_file != null) try out.append(gpa, l.shared_weights);
    }

    pub fn deinit(l: *Exlr8MoeLayer, io: std.Io) void {
        l.routed_weights.deinit();
        if (l.shared_file != null) l.shared_weights.deinit();
        l.routed_bases.deinit();
        l.routed_halves.deinit();
        l.routed_signs.deinit();
        l.routed_desc.deinit();
        l.shared_bases.deinit();
        l.shared_halves.deinit();
        l.shared_signs.deinit();
        l.shared_gu_jobs.deinit();
        l.shared_gu_split2_jobs.deinit();
        l.shared_down_jobs.deinit();
        l.shared_down_split2_jobs.deinit();
        l.shared_sv_buf.deinit();
        if (l.shared_file) |*sf| sf.close(io);
        l.routed_file.close(io);
    }
};

pub const Exlr8Runtime = struct {
    pipes: op.Pipelines,
    prompt_pipes: pp.Pipelines,
    jobs: mtl.Buffer,
    members: mtl.Buffer,
    wts16: mtl.Buffer,
    sv16: mtl.Buffer,
    suh16: mtl.Buffer,
    dispatch: mtl.Buffer,
    rot_lat: mtl.Buffer,
    gu_buf: mtl.Buffer,
    rot_act: mtl.Buffer,
    z_buf: mtl.Buffer,
    sh_rot_in: mtl.Buffer,
    sh_gu: mtl.Buffer,
    sh_rot_act: mtl.Buffer,
    sh_z: mtl.Buffer,
    sh_ones: mtl.Buffer,
    dummy_where: mtl.Buffer,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, c: *const Config, rows_max: u32) !Exlr8Runtime {
        const R: usize = (rows_max + 31) / 32 * 32;
        const max_window_pairs: usize = R * c.topk;
        var pipes = try op.Pipelines.load(device);
        errdefer pipes.deinit();
        var prompt_pipes = try pp.Pipelines.load(gpa, device);
        errdefer prompt_pipes.deinit();
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        var rt: Exlr8Runtime = undefined;
        rt.pipes = pipes;
        rt.prompt_pipes = prompt_pipes;
        const total_jobs: usize = one_gu_cap + one_down_cap + small_gu_cap + small_down_cap + nax_gu_cap + nax_down_cap + wide_gu_cap + wide_down_cap;
        const total_members: usize = wide_m_base + @as(usize, wide_max_tiles) * 128;
        const sizes = .{
            .{ "jobs", total_jobs * @sizeOf(op.Job) },
            .{ "members", total_members * 4 },
            .{ "wts16", max_window_pairs * 4 },
            .{ "sv16", max_window_pairs * 4 },
            .{ "suh16", max_window_pairs * 4 },
            .{ "dispatch", 32 * 4 },
            .{ "rot_lat", R * @as(usize, c.latent) * 4 },
            .{ "gu_buf", max_window_pairs * 2 * @as(usize, c.moe_inter) * 2 },
            .{ "rot_act", max_window_pairs * @as(usize, c.moe_inter) * 4 },
            .{ "z_buf", max_window_pairs * @as(usize, c.latent) * 4 },
            .{ "sh_rot_in", R * @as(usize, c.hidden) * 4 },
            .{ "sh_gu", R * 2 * @as(usize, c.shared_inter) * 2 },
            .{ "sh_rot_act", R * @as(usize, c.shared_inter) * 4 },
            .{ "sh_z", R * @as(usize, c.hidden) * 4 },
            .{ "sh_ones", 4 * R * 4 },
            .{ "dummy_where", 16 },
        };
        var made: usize = 0;
        errdefer {
            inline for (sizes, 0..) |b, idx| if (idx < made) @field(rt, b[0]).deinit();
        }
        inline for (sizes) |b| {
            @field(rt, b[0]) = try device.buffer(@max(b[1], 16), opts);
            made += 1;
        }
        @memset(rt.sh_ones.slice(f32, 4 * R), 1.0);
        @memset(rt.z_buf.slice(f32, max_window_pairs * c.latent), 0.0);
        return rt;
    }

    pub fn buffers(rt: *const Exlr8Runtime, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        const info = @typeInfo(Exlr8Runtime).@"struct";
        inline for (info.field_names, info.field_types) |f, T| if (T == mtl.Buffer) try out.append(gpa, @field(rt, f));
        try out.append(gpa, rt.pipes.pmcgx_lut);
        try out.append(gpa, rt.pipes.pmul1x_lut);
        try out.append(gpa, rt.prompt_pipes.pmcgx_lut);
        try out.append(gpa, rt.prompt_pipes.pmul1x_lut);
    }

    pub fn deinit(rt: *Exlr8Runtime) void {
        const info = @typeInfo(Exlr8Runtime).@"struct";
        inline for (info.field_names, info.field_types) |f, T| if (T == mtl.Buffer) @field(rt, f).deinit();
        rt.prompt_pipes.deinit();
        rt.pipes.deinit();
    }
};

fn wrapMapped(device: mtl.Device, file: *const st.File) !mtl.Buffer {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    if (file.snapshot != null) {
        const b = try device.buffer(@max(file.map.memory.len, 16), opts);
        @memcpy(b.slice(u8, file.map.memory.len), file.map.memory);
        return b;
    }
    var touch_acc: u8 = 0;
    var off: usize = 0;
    while (off < file.map.memory.len) : (off += 16384) {
        touch_acc +%= @as(*const volatile u8, @ptrCast(file.map.memory.ptr + off)).*;
    }
    std.mem.doNotOptimizeAway(touch_acc);
    const aligned = std.mem.alignForward(usize, file.map.memory.len, 16384);
    return device.bufferNoCopy(@constCast(file.map.memory.ptr), aligned, opts);
}

fn bufFromSlice(device: mtl.Device, comptime T: type, items: []const T) !mtl.Buffer {
    const bytes = std.mem.sliceAsBytes(items);
    const b = try device.buffer(@max(bytes.len, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    if (bytes.len > 0) @memcpy(b.slice(u8, bytes.len), bytes);
    return b;
}

fn findProfileName(gpa: std.mem.Allocator, io: std.Io, root: []const u8) ![]u8 {
    const preferred = try std.fs.path.join(gpa, &.{ root, "manifests", "exlr8-manifest-k1p5.json" });
    defer gpa.free(preferred);
    if (std.Io.Dir.cwd().statFile(io, preferred, .{})) |_| return gpa.dupe(u8, "k1p5") else |_| {}
    const mdir_path = try std.fs.path.join(gpa, &.{ root, "manifests" });
    defer gpa.free(mdir_path);
    var mdir = try std.Io.Dir.cwd().openDir(io, mdir_path, .{ .iterate = true });
    defer mdir.close(io);
    var it = mdir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (std.mem.startsWith(u8, entry.name, "exlr8-manifest-") and std.mem.endsWith(u8, entry.name, ".json")) {
            return gpa.dupe(u8, entry.name["exlr8-manifest-".len .. entry.name.len - ".json".len]);
        }
    }
    return error.MissingExlr8Manifest;
}

const Loader = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    owned: *prepare.Owned,
    stage: mtl.Buffer,

    fn raw(ld: *Loader, v: ex.metadata.View, name: []const u8, dtype: store.DType, shape: []const u32) !Tensor {
        const t = v.get(name) orelse {
            std.log.err("EXLR8 missing raw tensor {s}", .{name});
            return error.MissingExlr8Tensor;
        };
        const want_st: st.DType = switch (dtype) {
            .bf16 => .bf16,
            .f32 => .f32,
            .u8 => .u8,
        };
        if (t.dtype != want_st) return error.TensorShape;
        var sh: [3]u32 = .{ 1, 1, 1 };
        if (shape.len > 0) {
            if (t.rank != shape.len) return error.TensorShape;
            for (shape, 0..) |d, idx| {
                if (t.shape[idx] != d) return error.TensorShape;
                sh[idx] = d;
            }
        } else {
            sh[0] = @intCast(t.shape[0]);
        }
        const buf = try ld.device.buffer(@max(t.bytes.len, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer buf.deinit();
        @memcpy(buf.slice(u8, t.bytes.len), t.bytes);
        try ld.owned.bufs.append(ld.gpa, buf);
        ld.owned.bytes += t.bytes.len;
        return .{ .ref = .{ .buf = buf }, .dtype = dtype, .shape = sh, .rank = if (shape.len == 0) 1 else @intCast(shape.len) };
    }

    fn matrix(ld: *Loader, v: ex.metadata.View, arena: std.mem.Allocator, name: []const u8, out_range: [2]u32, in_range: [2]u32, interleave: bool) !Tensor {
        const m = try ex.dense.Matrix.fromView(v, arena, name);
        if (!try m.verify()) return error.Exlr8ChecksumMismatch;
        if (m.record.format != .bf16) return error.UnsupportedExlr8DenseFormat;
        const r_out: u32 = @intCast(m.record.out);
        const r_in: u32 = @intCast(m.record.in);
        if (out_range[1] > r_out or in_range[1] > r_in or out_range[0] >= out_range[1] or in_range[0] >= in_range[1])
            return error.BadExlr8Slice;
        const outs = out_range[1] - out_range[0];
        const ins = in_range[1] - in_range[0];
        const total_bytes = @as(usize, outs) * ins * 2;
        const dst = try ld.device.buffer(@max(total_bytes, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer dst.deinit();
        const src_bytes = m.data[0].bytes;
        const target_buf = if (interleave) ld.stage else dst;
        const dest_slice = target_buf.slice(u8, total_bytes);
        if (in_range[0] == 0 and ins == r_in) {
            const off = @as(usize, out_range[0]) * r_in * 2;
            @memcpy(dest_slice, src_bytes[off..][0..total_bytes]);
        } else {
            const row_b = @as(usize, ins) * 2;
            for (0..outs) |ro| {
                const src_off = (@as(usize, out_range[0] + @as(u32, @intCast(ro))) * r_in + in_range[0]) * 2;
                @memcpy(dest_slice[ro * row_b ..][0..row_b], src_bytes[src_off..][0..row_b]);
            }
        }
        if (interleave) {
            if (ins % 64 != 0) return error.NotAProjection;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = ld.queue.commandBuffer();
            const enc = cb.compute(.serial);
            ld.k.interleaved(enc, .{ .buf = ld.stage }, .{ .buf = dst }, outs, ins);
            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("EXLR8 interleave failed on {s}: {s}", .{ name, msg });
                return error.GpuFailed;
            }
        }
        try ld.owned.bufs.append(ld.gpa, dst);
        ld.owned.bytes += total_bytes;
        return .{ .ref = .{ .buf = dst }, .dtype = .bf16, .shape = .{ outs, ins, 1 }, .rank = 2 };
    }
};

fn slotForStore(store_val: ex.metadata.Store) !usize {
    return switch (store_val) {
        .trellis => |h| if (h > 0 and h <= 12) h else error.UnsupportedExlr8Width,
        .mxfp4 => 13,
        .fp8b32 => 14,
    };
}

fn loadExlr8MoeLayer(
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    c: *const Config,
    plan: parallel.Plan,
    root: []const u8,
    doc: ex.profiles.Document,
    layer_num: u16,
) !Exlr8MoeLayer {
    const ep = plan.experts(c);
    const sh_cols = plan.sharedCols(c);
    const sh_h0: usize = sh_cols.lo / 128;
    const sh_hn: usize = (sh_cols.hi - sh_cols.lo) / 128;
    const routed_units: usize = c.moe_inter / 128;
    if (routed_units != 24) return error.UnsupportedKimiNativeGeometry;

    const routed_store = try doc.selected(layer_num, ep.lo, .gate, 0);
    const shared_store = try doc.selected(layer_num, null, .gate, sh_h0);
    const r_slot = try slotForStore(routed_store);
    const s_slot = try slotForStore(shared_store);
    var wanted: [15]bool = @splat(false);
    wanted[r_slot] = true;
    wanted[s_slot] = true;

    var xl = try ex.experts.Layer.openSelected(gpa, io, root, layer_num, wanted);
    errdefer xl.close(io);

    const r_file_ptr = &(xl.files[r_slot] orelse return error.WidthFileMissing);
    const s_file_ptr = &(xl.files[s_slot] orelse return error.WidthFileMissing);
    const r_base_ptr = @intFromPtr(r_file_ptr.map.memory.ptr);
    const s_base_ptr = @intFromPtr(s_file_ptr.map.memory.ptr);

    var r_bases: std.ArrayList(u64) = .empty;
    defer r_bases.deinit(gpa);
    var r_halves: std.ArrayList(f16) = .empty;
    defer r_halves.deinit(gpa);
    var r_signs: std.ArrayList(i8) = .empty;
    defer r_signs.deinit(gpa);
    try r_signs.appendSlice(gpa, xl.signs_in);
    try r_signs.appendSlice(gpa, xl.signs_out);

    const local_e = ep.hi - ep.lo;
    const descs = try gpa.alloc(kernels.Exlr8ExpertDesc, local_e);
    defer gpa.free(descs);
    const latent_blocks: usize = c.latent / 128; // 28

    for (0..local_e) |le| {
        const eid: usize = ep.lo + @as(u32, @intCast(le));
        var d: kernels.Exlr8ExpertDesc = undefined;
        var down_at: [24]u64 = undefined;
        var down_chan: [24]u32 = undefined;
        var down_tag: u32 = 0;
        var down_blk: u32 = 0;

        for ([_]Proj{ .gate, .up, .down }) |proj| {
            for (0..routed_units) |h| {
                const unit = try xl.selected(doc, eid, proj, h);
                if (unit != .trellis) return error.UnsupportedExlr8Store;
                const half = unit.trellis;
                const tag = (try half.spec()).gpuTag();
                const tb = 64 * ex.codec.tileBytes(tag);
                const at: u64 = @intFromPtr(half.trellis.ptr) - r_base_ptr;
                const chan: u32 = @intCast(r_halves.items.len);
                for (half.chan) |cv| try r_halves.append(gpa, cv);
                const blk: u32 = if (h == 0) blk_at: {
                    const b0: u32 = @intCast(r_halves.items.len);
                    for (half.block) |bv| try r_halves.append(gpa, bv);
                    break :blk_at b0;
                } else switch (proj) {
                    .gate => d.gate_block[0],
                    .up => d.up_block[0],
                    .down => down_blk,
                };
                switch (proj) {
                    .gate => {
                        d.gate_k[h] = tag;
                        d.gate_chan[h] = chan;
                        d.gate_block[h] = blk;
                        d.gate_base[h] = @intCast(r_bases.items.len);
                        for (0..latent_blocks) |b| try r_bases.append(gpa, at + b * tb);
                    },
                    .up => {
                        d.up_k[h] = tag;
                        d.up_chan[h] = chan;
                        d.up_block[h] = blk;
                        d.up_base[h] = @intCast(r_bases.items.len);
                        for (0..latent_blocks) |b| try r_bases.append(gpa, at + b * tb);
                    },
                    .down => {
                        down_at[h] = at;
                        down_chan[h] = chan;
                        down_tag = tag;
                        if (h == 0) down_blk = blk;
                    },
                }
            }
        }
        d.down_suh = @intCast(r_halves.items.len);
        for (0..routed_units) |h| {
            var ch_copy: [128]f16 = undefined;
            @memcpy(&ch_copy, r_halves.items[down_chan[h]..][0..128]);
            try r_halves.appendSlice(gpa, &ch_copy);
        }
        d.down_k = down_tag;
        d.down_block = down_blk;
        d.down_base = @intCast(r_bases.items.len);
        const dtb = 64 * ex.codec.tileBytes(down_tag);
        for (0..latent_blocks) |ob| {
            for (0..routed_units) |h| try r_bases.append(gpa, down_at[h] + ob * dtb);
        }
        descs[le] = d;
    }

    // Shared expert (expert == c.experts, hidden = 7168 = 56 blocks, local halves sh_h0 ..< sh_h0 + sh_hn)
    var s_bases: std.ArrayList(u64) = .empty;
    defer s_bases.deinit(gpa);
    var s_halves: std.ArrayList(f16) = .empty;
    defer s_halves.deinit(gpa);
    var s_signs: std.ArrayList(i8) = .empty;
    defer s_signs.deinit(gpa);
    try s_signs.appendSlice(gpa, xl.shared_signs_in);
    try s_signs.appendSlice(gpa, xl.shared_signs_out);

    var s_gu_jobs: std.ArrayList(op.Job) = .empty;
    defer s_gu_jobs.deinit(gpa);
    var s_gu_split2_jobs: std.ArrayList(op.Job) = .empty;
    defer s_gu_split2_jobs.deinit(gpa);
    var s_down_jobs: std.ArrayList(op.Job) = .empty;
    defer s_down_jobs.deinit(gpa);
    var s_down_split2_jobs: std.ArrayList(op.Job) = .empty;
    defer s_down_split2_jobs.deinit(gpa);

    const hidden_blocks: usize = c.hidden / 128; // 56
    const sh_eid: usize = c.experts;
    const sh_down_at = try gpa.alloc(u64, sh_hn);
    defer gpa.free(sh_down_at);
    const sh_down_chan = try gpa.alloc(u32, sh_hn);
    defer gpa.free(sh_down_chan);
    var sh_down_tag: u32 = 0;
    var sh_down_blk: u32 = 0;
    var sh_gate_blk: u32 = 0;
    var sh_up_blk: u32 = 0;

    for (0..sh_hn) |hl| {
        const h = sh_h0 + hl;
        // gate
        {
            const half = (try xl.selected(doc, sh_eid, .gate, h)).trellis;
            const tag = (try half.spec()).gpuTag();
            const tb = 64 * ex.codec.tileBytes(tag);
            const at: u64 = @intFromPtr(half.trellis.ptr) - s_base_ptr;
            const chan: u32 = @intCast(s_halves.items.len);
            for (half.chan) |cv| try s_halves.append(gpa, cv);
            if (hl == 0) {
                sh_gate_blk = @intCast(s_halves.items.len);
                for (half.block) |bv| try s_halves.append(gpa, bv);
            }
            const base: u32 = @intCast(s_bases.items.len);
            for (0..hidden_blocks) |b| try s_bases.append(gpa, at + b * tb);
            try s_gu_jobs.append(gpa, .{
                .k = tag,
                .blocks = @intCast(hidden_blocks),
                .base = base,
                .in_scale = sh_gate_blk,
                .out_scale = chan,
                .y_col = @intCast(128 * hl),
            });
        }
        // up
        {
            const half = (try xl.selected(doc, sh_eid, .up, h)).trellis;
            const tag = (try half.spec()).gpuTag();
            const tb = 64 * ex.codec.tileBytes(tag);
            const at: u64 = @intFromPtr(half.trellis.ptr) - s_base_ptr;
            const chan: u32 = @intCast(s_halves.items.len);
            for (half.chan) |cv| try s_halves.append(gpa, cv);
            if (hl == 0) {
                sh_up_blk = @intCast(s_halves.items.len);
                for (half.block) |bv| try s_halves.append(gpa, bv);
            }
            const base: u32 = @intCast(s_bases.items.len);
            for (0..hidden_blocks) |b| try s_bases.append(gpa, at + b * tb);
            try s_gu_jobs.append(gpa, .{
                .k = tag,
                .blocks = @intCast(hidden_blocks),
                .base = base,
                .in_scale = sh_up_blk,
                .out_scale = chan,
                .y_col = @intCast(128 * (sh_hn + hl)),
            });
        }
        // down
        {
            const half = (try xl.selected(doc, sh_eid, .down, h)).trellis;
            const tag = (try half.spec()).gpuTag();
            sh_down_at[hl] = @intFromPtr(half.trellis.ptr) - s_base_ptr;
            sh_down_chan[hl] = @intCast(s_halves.items.len);
            for (half.chan) |cv| try s_halves.append(gpa, cv);
            if (hl == 0) {
                sh_down_blk = @intCast(s_halves.items.len);
                for (half.block) |bv| try s_halves.append(gpa, bv);
            }
            sh_down_tag = tag;
        }
    }
    const sh_down_suh: u32 = @intCast(s_halves.items.len);
    for (0..sh_hn) |hl| {
        var ch_copy: [128]f16 = undefined;
        @memcpy(&ch_copy, s_halves.items[sh_down_chan[hl]..][0..128]);
        try s_halves.appendSlice(gpa, &ch_copy);
    }
    const sh_dtb = 64 * ex.codec.tileBytes(sh_down_tag);
    for (0..hidden_blocks) |ob| {
        const base: u32 = @intCast(s_bases.items.len);
        for (0..sh_hn) |hl| try s_bases.append(gpa, sh_down_at[hl] + ob * sh_dtb);
        try s_down_jobs.append(gpa, .{
            .k = sh_down_tag,
            .blocks = @intCast(sh_hn),
            .base = base,
            .y_col = @intCast(128 * ob),
            .raw = 1,
        });
    }
    const sh_2inter: u32 = @intCast(2 * sh_hn * 128);
    {
        var b_cur: u32 = 0;
        for (0..5) |sp_i| {
            const rem_b: u32 = @as(u32, @intCast(hidden_blocks)) - b_cur;
            const rem_s: u32 = @intCast(5 - sp_i);
            const bn: u32 = (rem_b + rem_s - 1) / rem_s;
            for (s_gu_jobs.items) |gj| {
                var sj = gj;
                sj.blocks = bn;
                sj.base = gj.base + b_cur;
                sj.in_scale = gj.in_scale + b_cur;
                sj.x_col = 128 * b_cur;
                sj.y_col = @as(u32, @intCast(sp_i)) * sh_2inter + gj.y_col;
                try s_gu_split2_jobs.append(gpa, sj);
            }
            b_cur += bn;
        }
    }
    {
        var h_cur: u32 = 0;
        for (0..4) |sp_i| {
            const rem_h: u32 = @as(u32, @intCast(sh_hn)) - h_cur;
            const rem_s: u32 = @intCast(4 - sp_i);
            const hn: u32 = (rem_h + rem_s - 1) / rem_s;
            for (s_down_jobs.items) |dj| {
                var sj = dj;
                sj.blocks = hn;
                sj.base = dj.base + h_cur;
                sj.x_col = 128 * h_cur;
                sj.y_col = @as(u32, @intCast(sp_i)) * c.hidden + dj.y_col;
                try s_down_split2_jobs.append(gpa, sj);
            }
            h_cur += hn;
        }
    }

    const r_file = xl.files[r_slot].?;
    xl.files[r_slot] = null;
    var s_file: ?st.File = null;
    if (s_slot != r_slot) {
        s_file = xl.files[s_slot].?;
        xl.files[s_slot] = null;
    }
    xl.close(io);

    var out: Exlr8MoeLayer = undefined;
    out.routed_file = r_file;
    out.shared_file = s_file;
    errdefer {
        if (out.shared_file) |*sf| sf.close(io);
        out.routed_file.close(io);
    }
    out.routed_weights = try wrapMapped(device, &out.routed_file);
    errdefer out.routed_weights.deinit();
    out.shared_weights = if (out.shared_file) |*sf| try wrapMapped(device, sf) else out.routed_weights;
    errdefer if (out.shared_file != null) out.shared_weights.deinit();

    out.routed_bases = try bufFromSlice(device, u64, r_bases.items);
    errdefer out.routed_bases.deinit();
    out.routed_halves = try bufFromSlice(device, f16, r_halves.items);
    errdefer out.routed_halves.deinit();
    out.routed_signs = try bufFromSlice(device, i8, r_signs.items);
    errdefer out.routed_signs.deinit();
    out.routed_desc = try bufFromSlice(device, kernels.Exlr8ExpertDesc, descs);
    errdefer out.routed_desc.deinit();

    out.shared_bases = try bufFromSlice(device, u64, s_bases.items);
    errdefer out.shared_bases.deinit();
    out.shared_halves = try bufFromSlice(device, f16, s_halves.items);
    errdefer out.shared_halves.deinit();
    out.shared_signs = try bufFromSlice(device, i8, s_signs.items);
    errdefer out.shared_signs.deinit();
    out.shared_gu_jobs = try bufFromSlice(device, op.Job, s_gu_jobs.items);
    errdefer out.shared_gu_jobs.deinit();
    out.shared_gu_split2_jobs = try bufFromSlice(device, op.Job, s_gu_split2_jobs.items);
    errdefer out.shared_gu_split2_jobs.deinit();
    out.shared_down_jobs = try bufFromSlice(device, op.Job, s_down_jobs.items);
    errdefer out.shared_down_jobs.deinit();
    out.shared_down_split2_jobs = try bufFromSlice(device, op.Job, s_down_split2_jobs.items);
    errdefer out.shared_down_split2_jobs.deinit();
    const sv_arr = [4]u32{ sh_down_blk, sh_down_blk, sh_down_blk, sh_down_blk };
    out.shared_sv_buf = try bufFromSlice(device, u32, &sv_arr);
    out.shared_down_suh = sh_down_suh;
    out.shared_down_block = sh_down_blk;
    out.local_sh_halves = @intCast(sh_hn);
    out.first_e = ep.lo;
    out.last_e = ep.hi;
    return out;
}

pub fn loadHeadAndLayers(
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    c: *const Config,
    plan: parallel.Plan,
    dir: []const u8,
    layers_out: []weights.Layer,
    ready: *usize,
    head_out: *weights.Head,
    owned: *prepare.Owned,
    moe_out: *std.ArrayList(Exlr8MoeLayer),
) !void {
    const profile_name = try findProfileName(gpa, io, dir);
    defer gpa.free(profile_name);
    var prof = try ex.profile_file.File.open(gpa, io, dir, profile_name);
    defer prof.deinit(io);

    // Reusable staging buffer sized for the largest single dense matrix slice (embed_tokens or lm_head slice)
    const max_stage = @as(usize, c.vocab) * c.hidden * 2;
    const stage = try device.buffer(max_stage, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    defer stage.deinit();
    var ld = Loader{ .gpa = gpa, .io = io, .device = device, .queue = queue, .k = k, .owned = owned, .stage = stage };

    const H = c.hidden;
    const kh = plan.kdaHeads(c);
    const kw_lo = kh.lo * c.kda_dim;
    const kw_hi = kh.hi * c.kda_dim;
    const mh = plan.mlaHeads(c);
    const dc = plan.denseCols(c);
    const vp = plan.vocab(c);

    for (layers_out, 0..) |*l, li| {
        const i: u32 = @intCast(li);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const dpath = try std.fmt.allocPrint(a, "{s}/dense/exlr8-dense-{d:0>3}.safetensors", .{ dir, i });
        var df = try st.File.open(gpa, io, dpath);
        const dv = try ex.metadata.View.parse(a, df.map.memory);

        l.in_norm = try ld.raw(dv, "input_layernorm.weight", .bf16, &.{H});
        l.post_norm = try ld.raw(dv, "post_attention_layernorm.weight", .bf16, &.{H});
        l.sa_res_norm = try ld.raw(dv, "self_attention_res_norm.weight", .bf16, &.{H});
        l.sa_res_proj = try ld.matrix(dv, a, "self_attention_res_proj", .{ 0, 1 }, .{ 0, H }, false);
        l.mlp_res_norm = try ld.raw(dv, "mlp_res_norm.weight", .bf16, &.{H});
        l.mlp_res_proj = try ld.matrix(dv, a, "mlp_res_proj", .{ 0, 1 }, .{ 0, H }, false);

        if (c.kind(i) == .kda) {
            const W_full = c.kdaWidth();
            var kda: weights.Kda = undefined;
            kda.q = try ld.matrix(dv, a, "self_attn.q_proj", .{ kw_lo, kw_hi }, .{ 0, H }, true);
            kda.k = try ld.matrix(dv, a, "self_attn.k_proj", .{ kw_lo, kw_hi }, .{ 0, H }, true);
            kda.v = try ld.matrix(dv, a, "self_attn.v_proj", .{ kw_lo, kw_hi }, .{ 0, H }, true);
            kda.g = try ld.matrix(dv, a, "self_attn.g_proj", .{ kw_lo, kw_hi }, .{ 0, H }, true);
            kda.o = try ld.matrix(dv, a, "self_attn.o_proj", .{ 0, H }, .{ kw_lo, kw_hi }, true);
            kda.fa = try ld.matrix(dv, a, "self_attn.f_a_proj", .{ 0, c.kda_dim }, .{ 0, H }, true);
            kda.fb = try ld.matrix(dv, a, "self_attn.f_b_proj", .{ kw_lo, kw_hi }, .{ 0, c.kda_dim }, true);
            kda.b = try ld.matrix(dv, a, "self_attn.b_proj", .{ kh.lo, kh.hi }, .{ 0, H }, true);
            kda.conv_q = try ld.raw(dv, "self_attn.q_conv1d.weight", .f32, &.{ W_full, 1, c.conv });
            kda.conv_k = try ld.raw(dv, "self_attn.k_conv1d.weight", .f32, &.{ W_full, 1, c.conv });
            kda.conv_v = try ld.raw(dv, "self_attn.v_conv1d.weight", .f32, &.{ W_full, 1, c.conv });
            kda.A_log = try ld.raw(dv, "self_attn.A_log", .f32, &.{});
            if (kda.A_log.count() < c.kda_heads) return error.TensorShape;
            kda.dt_bias = try ld.raw(dv, "self_attn.dt_bias", .f32, &.{W_full});
            kda.o_norm = try ld.raw(dv, "self_attn.o_norm.weight", .f32, &.{c.kda_dim});
            l.attn = .{ .kda = kda };
        } else {
            var mla: weights.Mla = undefined;
            mla.qa = try ld.matrix(dv, a, "self_attn.q_a_proj", .{ 0, c.q_lora }, .{ 0, H }, true);
            mla.qa_norm = try ld.raw(dv, "self_attn.q_a_layernorm.weight", .bf16, &.{c.q_lora});
            mla.qb = try ld.matrix(dv, a, "self_attn.q_b_proj", .{ mh.lo * c.qHead(), mh.hi * c.qHead() }, .{ 0, c.q_lora }, true);
            mla.kva = try ld.matrix(dv, a, "self_attn.kv_a_proj_with_mqa", .{ 0, c.kv_lora + c.rope }, .{ 0, H }, true);
            mla.kva_norm = try ld.raw(dv, "self_attn.kv_a_layernorm.weight", .bf16, &.{c.kv_lora});
            mla.kvb = try ld.matrix(dv, a, "self_attn.kv_b_proj", .{ mh.lo * (c.nope + c.v_dim), mh.hi * (c.nope + c.v_dim) }, .{ 0, c.kv_lora }, false);
            mla.g = try ld.matrix(dv, a, "self_attn.g_proj", .{ mh.lo * c.v_dim, mh.hi * c.v_dim }, .{ 0, H }, true);
            mla.o = try ld.matrix(dv, a, "self_attn.o_proj", .{ 0, H }, .{ mh.lo * c.v_dim, mh.hi * c.v_dim }, true);
            mla.indexer = null;
            if (c.dsa) |d| mla.indexer = .{
                .q = try ld.matrix(dv, a, "self_attn.indexer.wq_b", .{ 0, d.heads * d.dim }, .{ 0, c.q_lora }, true),
                .k = try ld.matrix(dv, a, "self_attn.indexer.wk", .{ 0, d.dim }, .{ 0, H }, true),
                .norm = try ld.raw(dv, "self_attn.indexer.k_norm.weight", .bf16, &.{d.dim}),
                .bias = try ld.raw(dv, "self_attn.indexer.k_norm.bias", .bf16, &.{d.dim}),
                .weights = try ld.matrix(dv, a, "self_attn.indexer.weights_proj", .{ 0, d.heads }, .{ 0, H }, true),
            };
            l.attn = .{ .mla = mla };
        }

        if (!c.isMoe(i)) {
            l.mlp = .{ .dense = .{
                .gate = try ld.matrix(dv, a, "mlp.gate_proj", .{ dc.lo, dc.hi }, .{ 0, H }, true),
                .up = try ld.matrix(dv, a, "mlp.up_proj", .{ dc.lo, dc.hi }, .{ 0, H }, true),
                .down = try ld.matrix(dv, a, "mlp.down_proj", .{ 0, H }, .{ dc.lo, dc.hi }, true),
            } };
            df.closeCopied(io);
        } else {
            var m: weights.Moe = undefined;
            m.router = try ld.matrix(dv, a, "block_sparse_moe.gate", .{ 0, c.experts }, .{ 0, H }, true);
            m.bias = try ld.raw(dv, "block_sparse_moe.gate.e_score_correction_bias", .f32, &.{c.experts});
            m.down = try ld.matrix(dv, a, "block_sparse_moe.routed_expert_down_proj", .{ 0, c.latent }, .{ 0, H }, true);
            m.norm = try ld.raw(dv, "block_sparse_moe.routed_expert_norm.weight", .bf16, &.{c.latent});
            m.up = try ld.matrix(dv, a, "block_sparse_moe.routed_expert_up_proj", .{ 0, H }, .{ 0, c.latent }, true);
            m.sh_gate = undefined;
            m.sh_up = undefined;
            m.sh_down = undefined;
            m.table = undefined;
            // Close dense mmap BEFORE opening the layer's EXLR8 expert files
            df.closeCopied(io);
            const ex_layer = try loadExlr8MoeLayer(gpa, io, device, c, plan, dir, prof.document, @intCast(i));
            errdefer {
                var clean = ex_layer;
                clean.deinit(io);
            }
            const ex_idx: u32 = @intCast(moe_out.items.len);
            try moe_out.append(gpa, ex_layer);
            m.exlr8_layer = ex_idx;
            l.mlp = .{ .moe = m };
        }
        ready.* += 1;
        if ((i + 1) % 16 == 0 or i + 1 == c.layers) {
            std.log.info("Kimi K3.1 EXLR8 rank {d}/{d}: loaded layer {d}/{d}", .{ plan.rank, plan.tp, i + 1, c.layers });
        }
    }

    // Load vocab & output head, then close exlr8-vocab.safetensors immediately
    {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const vpath = try std.fmt.allocPrint(a, "{s}/dense/exlr8-vocab.safetensors", .{dir});
        var vf = try st.File.open(gpa, io, vpath);
        defer vf.closeCopied(io);
        const vv = try ex.metadata.View.parse(a, vf.map.memory);
        head_out.embed = try ld.matrix(vv, a, "embed_tokens", .{ 0, c.vocab }, .{ 0, H }, false);
        head_out.lm_head = try ld.matrix(vv, a, "lm_head", .{ vp.lo, vp.hi }, .{ 0, H }, true);
        head_out.norm = try ld.raw(vv, "norm.weight", .bf16, &.{H});
        head_out.res_norm = try ld.raw(vv, "output_attn_res_norm.weight", .bf16, &.{H});
        head_out.res_proj = try ld.matrix(vv, a, "output_attn_res_proj", .{ 0, 1 }, .{ 0, H }, false);
    }
}

fn encodeRoutedLocal(
    rt: *Exlr8Runtime,
    lx: *const Exlr8MoeLayer,
    k: *const kernels.Kernels,
    c: *const Config,
    e: mtl.ComputeEncoder,
    sc: *Scratch,
    y_out: op.Ref,
    y_f32: bool,
) !void {
    const halves: u32 = c.moe_inter / 128; // 24
    const latent_blocks: u32 = c.latent / 128; // 28
    const rn = sc.rows;
    const pairs_n = rn * c.topk;

    if (rn <= max_sub_rows) {
        k.plan(e, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), .{
            .pairs = pairs_n,
            .experts = c.experts,
            .first = lx.first_e,
            .last = lx.last_e,
        });
        k.exlr8MoeJobs(
            e,
            sc.ref("slots"),
            sc.ref("nslots"),
            sc.ref("pairs"),
            sc.ref("tids"),
            sc.ref("tw"),
            .{ .buf = lx.routed_desc },
            .{
                .rows = rn,
                .halves = halves,
                .latent_blocks = latent_blocks,
                .topk = c.topk,
                .first_e = lx.first_e,
                .last_e = lx.last_e,
                .gu_cap = gu_job_cap,
                .routed_scale = c.routed_scale,
            },
            .{ .buf = rt.jobs },
            .{ .buf = rt.members },
            .{ .buf = rt.wts16 },
            .{ .buf = rt.sv16 },
            .{ .buf = rt.suh16 },
            .{ .buf = rt.dispatch },
        );
        try op.encodeRotate(
            &rt.pipes,
            e,
            .{ .buf = sc.lat },
            lx.routed_signs,
            lx.routed_halves,
            .{ .buf = rt.rot_lat },
            .{ .rows = rn, .x_stride = c.latent, .r_stride = c.latent, .sign = 0 },
            latent_blocks,
            1,
            null,
        );
        try op.encodeProjectIndirect(
            &rt.pipes,
            e,
            .{ .buf = rt.rot_lat },
            .{
                .weights = lx.routed_weights,
                .bases = lx.routed_bases,
                .halves = lx.routed_halves,
                .signs = lx.routed_signs,
                .jobs = rt.jobs,
                .count = gu_job_cap,
                .blocks = latent_blocks,
                .sets = 0,
            },
            .{ .buf = rt.gu_buf },
            rn,
            c.latent,
            2 * c.moe_inter,
            false,
            .{ .buf = rt.members },
            .{ .buf = rt.dispatch, .off = 0 },
        );
        k.situRotate(
            e,
            .{ .buf = rt.gu_buf },
            .{ .buf = lx.routed_halves },
            .{ .buf = rt.suh16 },
            sc.ref("where"),
            .{ .buf = rt.rot_act },
            .{ .buf = rt.z_buf },
            .{
                .rows = pairs_n,
                .halves = halves,
                .check_where = 1,
                .z_blocks = latent_blocks,
                .per_row_scale = 1,
                .beta = c.situ_beta,
                .lin = c.situ_linear,
            },
        );
        try op.encodeProjectIndirect(
            &rt.pipes,
            e,
            .{ .buf = rt.rot_act },
            .{
                .weights = lx.routed_weights,
                .bases = lx.routed_bases,
                .halves = lx.routed_halves,
                .signs = lx.routed_signs,
                .jobs = rt.jobs,
                .jobs_off = @as(usize, gu_job_cap) * @sizeOf(op.Job),
                .count = down_job_cap,
                .blocks = halves,
                .sets = 0,
            },
            .{ .buf = rt.z_buf },
            rn,
            c.moe_inter,
            c.latent,
            true,
            .{ .buf = rt.members },
            .{ .buf = rt.dispatch, .off = 16 },
        );
    } else {
        k.exlr8MoeJobsPrompt(
            e,
            sc.ref("tids"),
            sc.ref("tw"),
            .{ .buf = lx.routed_desc },
            .{
                .rows = rn,
                .halves = halves,
                .latent_blocks = latent_blocks,
                .topk = c.topk,
                .first_e = lx.first_e,
                .last_e = lx.last_e,
                .one_gu_cap = one_gu_cap,
                .one_down_cap = one_down_cap,
                .small_gu_cap = small_gu_cap,
                .small_down_cap = small_down_cap,
                .nax_gu_cap = nax_gu_cap,
                .nax_m_base = nax_m_base,
                .routed_scale = c.routed_scale,
                .small_m_base = small_m_base,
                .nax_down_cap = nax_down_cap,
                .wide_m_base = wide_m_base,
            },
            sc.ref("where"),
            .{ .buf = rt.jobs },
            .{ .buf = rt.members },
            .{ .buf = rt.wts16 },
            .{ .buf = rt.sv16 },
            .{ .buf = rt.suh16 },
            .{ .buf = rt.dispatch },
        );
        try op.encodeRotate(
            &rt.pipes,
            e,
            .{ .buf = sc.lat },
            lx.routed_signs,
            lx.routed_halves,
            .{ .buf = rt.rot_lat },
            .{ .rows = rn, .x_stride = c.latent, .r_stride = c.latent, .sign = 0 },
            latent_blocks,
            1,
            null,
        );
        const small_gu_off: usize = @as(usize, one_gu_cap + one_down_cap) * @sizeOf(op.Job);
        const small_down_off: usize = @as(usize, one_gu_cap + one_down_cap + small_gu_cap) * @sizeOf(op.Job);
        const nax_gu_off: usize = @as(usize, one_gu_cap + one_down_cap + small_gu_cap + small_down_cap) * @sizeOf(op.Job);
        const nax_down_off: usize = @as(usize, one_gu_cap + one_down_cap + small_gu_cap + small_down_cap + nax_gu_cap) * @sizeOf(op.Job);
        const wide_gu_off: usize = @as(usize, one_gu_cap + one_down_cap + small_gu_cap + small_down_cap + nax_gu_cap + nax_down_cap) * @sizeOf(op.Job);
        const wide_down_off: usize = @as(usize, one_gu_cap + one_down_cap + small_gu_cap + small_down_cap + nax_gu_cap + nax_down_cap + wide_gu_cap) * @sizeOf(op.Job);
        try op.encodeProjectIndirect(
            &rt.pipes,
            e,
            .{ .buf = rt.rot_lat },
            .{
                .weights = lx.routed_weights,
                .bases = lx.routed_bases,
                .halves = lx.routed_halves,
                .signs = lx.routed_signs,
                .jobs = rt.jobs,
                .count = one_gu_cap,
                .blocks = latent_blocks,
                .sets = 1,
            },
            .{ .buf = rt.gu_buf },
            2,
            c.latent,
            2 * c.moe_inter,
            false,
            .{ .buf = rt.members },
            .{ .buf = rt.dispatch, .off = 0 },
        );
        const small_gu_tables: op.Tables = .{
            .weights = lx.routed_weights,
            .bases = lx.routed_bases,
            .halves = lx.routed_halves,
            .signs = lx.routed_signs,
            .jobs = rt.jobs,
            .jobs_off = small_gu_off,
            .count = small_gu_cap,
            .blocks = latent_blocks,
        };
        if (rn > 16) {
            pp.encodeNax16PairIndirect(&rt.prompt_pipes, e, .{ .buf = rt.rot_lat }, small_gu_tables, .{ .buf = rt.gu_buf }, c.latent, 2 * c.moe_inter, false, .{ .buf = rt.members }, .{ .buf = rt.dispatch, .off = 32 });
        } else {
            pp.encodeNax16Indirect(&rt.prompt_pipes, e, .{ .buf = rt.rot_lat }, small_gu_tables, .{ .buf = rt.gu_buf }, c.latent, 2 * c.moe_inter, false, .{ .buf = rt.members }, .{ .buf = rt.dispatch, .off = 32 });
        }
        if (rn >= 17) {
            pp.encodeNaxPairIndirect(
                &rt.prompt_pipes,
                e,
                .{ .buf = rt.rot_lat },
                .{
                    .weights = lx.routed_weights,
                    .bases = lx.routed_bases,
                    .halves = lx.routed_halves,
                    .signs = lx.routed_signs,
                    .jobs = rt.jobs,
                    .jobs_off = nax_gu_off,
                    .count = nax_gu_cap,
                    .blocks = latent_blocks,
                },
                .{ .buf = rt.gu_buf },
                c.latent,
                2 * c.moe_inter,
                false,
                .{ .buf = rt.members },
                .{ .buf = rt.dispatch, .off = 64 },
            );
        }
        if (rn >= 33) {
            pp.encodeNax64Indirect(
                &rt.prompt_pipes,
                e,
                .{ .buf = rt.rot_lat },
                .{
                    .weights = lx.routed_weights,
                    .bases = lx.routed_bases,
                    .halves = lx.routed_halves,
                    .signs = lx.routed_signs,
                    .jobs = rt.jobs,
                    .jobs_off = wide_gu_off,
                    .count = wide_gu_cap,
                    .blocks = latent_blocks,
                },
                .{ .buf = rt.gu_buf },
                c.latent,
                2 * c.moe_inter,
                false,
                .{ .buf = rt.members },
                .{ .buf = rt.dispatch, .off = 96 },
            );
        }
        k.situRotate(
            e,
            .{ .buf = rt.gu_buf },
            .{ .buf = lx.routed_halves },
            .{ .buf = rt.suh16 },
            sc.ref("where"),
            .{ .buf = rt.rot_act },
            .{ .buf = rt.z_buf },
            .{
                .rows = pairs_n,
                .halves = halves,
                .check_where = 1,
                .z_blocks = latent_blocks,
                .per_row_scale = 1,
                .beta = c.situ_beta,
                .lin = c.situ_linear,
            },
        );
        try op.encodeProjectIndirect(
            &rt.pipes,
            e,
            .{ .buf = rt.rot_act },
            .{
                .weights = lx.routed_weights,
                .bases = lx.routed_bases,
                .halves = lx.routed_halves,
                .signs = lx.routed_signs,
                .jobs = rt.jobs,
                .jobs_off = @as(usize, one_gu_cap) * @sizeOf(op.Job),
                .count = one_down_cap,
                .blocks = halves,
                .sets = 1,
            },
            .{ .buf = rt.z_buf },
            2,
            c.moe_inter,
            c.latent,
            true,
            .{ .buf = rt.members },
            .{ .buf = rt.dispatch, .off = 16 },
        );
        const small_down_tables: op.Tables = .{
            .weights = lx.routed_weights,
            .bases = lx.routed_bases,
            .halves = lx.routed_halves,
            .signs = lx.routed_signs,
            .jobs = rt.jobs,
            .jobs_off = small_down_off,
            .count = small_down_cap,
            .blocks = halves,
        };
        if (rn > 16) {
            pp.encodeNax16PairIndirect(&rt.prompt_pipes, e, .{ .buf = rt.rot_act }, small_down_tables, .{ .buf = rt.z_buf }, c.moe_inter, c.latent, true, .{ .buf = rt.members }, .{ .buf = rt.dispatch, .off = 48 });
        } else {
            pp.encodeNax16Indirect(&rt.prompt_pipes, e, .{ .buf = rt.rot_act }, small_down_tables, .{ .buf = rt.z_buf }, c.moe_inter, c.latent, true, .{ .buf = rt.members }, .{ .buf = rt.dispatch, .off = 48 });
        }
        if (rn >= 17) {
            pp.encodeNaxPairIndirect(
                &rt.prompt_pipes,
                e,
                .{ .buf = rt.rot_act },
                .{
                    .weights = lx.routed_weights,
                    .bases = lx.routed_bases,
                    .halves = lx.routed_halves,
                    .signs = lx.routed_signs,
                    .jobs = rt.jobs,
                    .jobs_off = nax_down_off,
                    .count = nax_down_cap,
                    .blocks = halves,
                },
                .{ .buf = rt.z_buf },
                c.moe_inter,
                c.latent,
                true,
                .{ .buf = rt.members },
                .{ .buf = rt.dispatch, .off = 80 },
            );
        }
        if (rn >= 33) {
            pp.encodeNax64Indirect(
                &rt.prompt_pipes,
                e,
                .{ .buf = rt.rot_act },
                .{
                    .weights = lx.routed_weights,
                    .bases = lx.routed_bases,
                    .halves = lx.routed_halves,
                    .signs = lx.routed_signs,
                    .jobs = rt.jobs,
                    .jobs_off = wide_down_off,
                    .count = wide_down_cap,
                    .blocks = halves,
                },
                .{ .buf = rt.z_buf },
                c.moe_inter,
                c.latent,
                true,
                .{ .buf = rt.members },
                .{ .buf = rt.dispatch, .off = 112 },
            );
        }
    }

    try op.encodeCombine(
        &rt.pipes,
        e,
        .{ .buf = rt.z_buf },
        .{ .buf = rt.wts16 },
        .{ .buf = rt.sv16 },
        lx.routed_halves,
        lx.routed_signs,
        y_out,
        .{
            .rows = rn,
            .slots = c.topk,
            .z_stride = c.topk * c.latent,
            .y_stride = c.latent,
            .y_f32 = @intFromBool(y_f32),
            .sign = c.latent,
            .z_slot = c.latent,
            .per_row = 1,
        },
        latent_blocks,
    );
}

pub fn runRouted(
    rt: *Exlr8Runtime,
    lx: *const Exlr8MoeLayer,
    k: *const kernels.Kernels,
    c: *const Config,
    pair: ?*Pair,
    e: *mtl.ComputeEncoder,
    sc: *Scratch,
) !void {
    const solo = pair == null or pair.?.solo;
    const y_out: op.Ref = if (solo) .{ .buf = sc.ysum } else pair.?.part();
    try encodeRoutedLocal(rt, lx, k, c, e.*, sc, y_out, false);
    if (!solo) pair.?.sumBf16Wire(e, .{ .buf = sc.ysum }, sc.rows, c.latent, c.latent);
}

fn encodeSharedLocal(
    rt: *Exlr8Runtime,
    lx: *const Exlr8MoeLayer,
    k: *const kernels.Kernels,
    c: *const Config,
    e: mtl.ComputeEncoder,
    sc: *Scratch,
    y_out: op.Ref,
    y_f32: bool,
) !void {
    const sh_inter: u32 = lx.local_sh_halves * 128;
    const hidden_blocks: usize = c.hidden / 128; // 56
    try op.encodeRotate(
        &rt.pipes,
        e,
        .{ .buf = sc.xin },
        lx.shared_signs,
        lx.shared_halves,
        .{ .buf = rt.sh_rot_in },
        .{ .rows = sc.rows, .x_stride = c.hidden, .r_stride = c.hidden, .sign = 0 },
        hidden_blocks,
        1,
        null,
    );
    const split_fast = sc.rows <= 16 and hidden_blocks >= 5 and lx.local_sh_halves >= 4;
    if (split_fast) {
        const gu_s5: op.Tables = .{
            .weights = lx.shared_weights,
            .bases = lx.shared_bases,
            .halves = lx.shared_halves,
            .signs = lx.shared_signs,
            .jobs = lx.shared_gu_split2_jobs,
            .count = 10 * lx.local_sh_halves,
            .blocks = (hidden_blocks + 4) / 5,
            .sets = 1,
        };
        if (sc.rows >= 2) {
            try pp.encodeNax(&rt.prompt_pipes, e, .{ .buf = rt.sh_rot_in }, gu_s5, .{ .buf = rt.sh_gu }, sc.rows, c.hidden, 10 * sh_inter, true, null);
        } else {
            try op.encodeProject(&rt.pipes, e, .{ .buf = rt.sh_rot_in }, gu_s5, .{ .buf = rt.sh_gu }, 1, c.hidden, 10 * sh_inter, true, null);
        }
        k.situRotate(
            e,
            .{ .buf = rt.sh_gu },
            .{ .buf = lx.shared_halves },
            .{ .buf = rt.dummy_where },
            .{ .buf = rt.dummy_where },
            .{ .buf = rt.sh_rot_act },
            .{ .buf = rt.sh_z },
            .{
                .rows = sc.rows,
                .halves = lx.local_sh_halves,
                .check_where = 0,
                .z_blocks = 0,
                .fixed_scale = lx.shared_down_suh,
                .per_row_scale = 0,
                .split_gu = 5,
                .beta = c.situ_beta,
                .lin = c.situ_linear,
            },
        );
        const down_s4: op.Tables = .{
            .weights = lx.shared_weights,
            .bases = lx.shared_bases,
            .halves = lx.shared_halves,
            .signs = lx.shared_signs,
            .jobs = lx.shared_down_split2_jobs,
            .count = 4 * hidden_blocks,
            .blocks = (lx.local_sh_halves + 3) / 4,
            .sets = 1,
        };
        if (sc.rows >= 2) {
            try pp.encodeNax(&rt.prompt_pipes, e, .{ .buf = rt.sh_rot_act }, down_s4, .{ .buf = rt.sh_z }, sc.rows, sh_inter, 4 * c.hidden, true, null);
        } else {
            try op.encodeProject(&rt.pipes, e, .{ .buf = rt.sh_rot_act }, down_s4, .{ .buf = rt.sh_z }, 1, sh_inter, 4 * c.hidden, true, null);
        }
        try op.encodeCombine(
            &rt.pipes,
            e,
            .{ .buf = rt.sh_z },
            .{ .buf = rt.sh_ones },
            .{ .buf = lx.shared_sv_buf },
            lx.shared_halves,
            lx.shared_signs,
            y_out,
            .{
                .rows = sc.rows,
                .slots = 4,
                .z_stride = 4 * c.hidden,
                .z_slot = c.hidden,
                .y_stride = c.hidden,
                .y_f32 = @intFromBool(y_f32),
                .sign = c.hidden,
                .per_row = 0,
            },
            hidden_blocks,
        );
        return;
    }
    const gu_tables: op.Tables = .{
        .weights = lx.shared_weights,
        .bases = lx.shared_bases,
        .halves = lx.shared_halves,
        .signs = lx.shared_signs,
        .jobs = lx.shared_gu_jobs,
        .count = 2 * lx.local_sh_halves,
        .blocks = hidden_blocks,
    };
    if (sc.rows >= 2) {
        try pp.encodeNax(&rt.prompt_pipes, e, .{ .buf = rt.sh_rot_in }, gu_tables, .{ .buf = rt.sh_gu }, sc.rows, c.hidden, 2 * sh_inter, false, null);
    } else {
        try op.encodeProject(&rt.pipes, e, .{ .buf = rt.sh_rot_in }, gu_tables, .{ .buf = rt.sh_gu }, sc.rows, c.hidden, 2 * sh_inter, false, null);
    }
    k.situRotate(
        e,
        .{ .buf = rt.sh_gu },
        .{ .buf = lx.shared_halves },
        .{ .buf = rt.dummy_where },
        .{ .buf = rt.dummy_where },
        .{ .buf = rt.sh_rot_act },
        .{ .buf = rt.sh_z },
        .{
            .rows = sc.rows,
            .halves = lx.local_sh_halves,
            .check_where = 0,
            .z_blocks = 0,
            .fixed_scale = lx.shared_down_suh,
            .per_row_scale = 0,
            .beta = c.situ_beta,
            .lin = c.situ_linear,
        },
    );
    const down_tables: op.Tables = .{
        .weights = lx.shared_weights,
        .bases = lx.shared_bases,
        .halves = lx.shared_halves,
        .signs = lx.shared_signs,
        .jobs = lx.shared_down_jobs,
        .count = hidden_blocks,
        .blocks = lx.local_sh_halves,
    };
    if (sc.rows >= 2) {
        try pp.encodeNax(&rt.prompt_pipes, e, .{ .buf = rt.sh_rot_act }, down_tables, .{ .buf = rt.sh_z }, sc.rows, sh_inter, c.hidden, true, null);
    } else {
        try op.encodeProject(&rt.pipes, e, .{ .buf = rt.sh_rot_act }, down_tables, .{ .buf = rt.sh_z }, sc.rows, sh_inter, c.hidden, true, null);
    }
    try op.encodeCombine(
        &rt.pipes,
        e,
        .{ .buf = rt.sh_z },
        .{ .buf = rt.sh_ones },
        .{ .buf = lx.shared_sv_buf },
        lx.shared_halves,
        lx.shared_signs,
        y_out,
        .{
            .rows = sc.rows,
            .slots = 1,
            .z_stride = c.hidden,
            .y_stride = c.hidden,
            .y_f32 = @intFromBool(y_f32),
            .sign = c.hidden,
            .z_slot = c.hidden,
            .per_row = 0,
        },
        hidden_blocks,
    );
}

pub fn runShared(
    rt: *Exlr8Runtime,
    lx: *const Exlr8MoeLayer,
    k: *const kernels.Kernels,
    c: *const Config,
    pair: ?*Pair,
    e: *mtl.ComputeEncoder,
    sc: *Scratch,
) !void {
    const solo = pair == null or pair.?.solo;
    const y_out: op.Ref = if (solo) .{ .buf = sc.sh } else pair.?.part();
    try encodeSharedLocal(rt, lx, k, c, e.*, sc, y_out, false);
    if (!solo) pair.?.sumBf16Wire(e, .{ .buf = sc.sh }, sc.rows, c.hidden, c.hidden);
}

/// Fused routed + shared EXLR8 MoE sublayer: exchanges both `ysum` (`rows x latent`) and `sh` (`rows x hidden`)
/// across one TP=2 Pair seam in BF16 (2 B/elem) instead of two FP32 seams, then applies LatentMoE RMSNorm + up-projection + residual sum.
pub fn runMoe(
    rt: *Exlr8Runtime,
    lx: *const Exlr8MoeLayer,
    k: *const kernels.Kernels,
    c: *const Config,
    pair: ?*Pair,
    e: *mtl.ComputeEncoder,
    sc: *Scratch,
    w: *const weights.Moe,
) !void {
    const solo = pair == null or pair.?.solo;
    if (solo) {
        try encodeRoutedLocal(rt, lx, k, c, e.*, sc, .{ .buf = sc.ysum }, false);
        try encodeSharedLocal(rt, lx, k, c, e.*, sc, .{ .buf = sc.sh }, false);
    } else {
        const p = pair.?;
        const part_ref = p.part();
        const routed_bytes = @as(usize, sc.rows) * c.latent * 2;
        try encodeRoutedLocal(rt, lx, k, c, e.*, sc, part_ref, false);
        try encodeSharedLocal(rt, lx, k, c, e.*, sc, .{ .buf = part_ref.buf, .off = part_ref.off + routed_bytes }, false);
        p.sumBf16WireTwo(e, .{ .buf = sc.ysum }, c.latent, c.latent, .{ .buf = sc.sh }, c.hidden, c.hidden, sc.rows);
    }
    k.rmsNorm(e.*, sc.ref("ysum"), w.norm.ref, sc.ref("ynorm"), sc.rows, .{ .D = c.latent, .x_stride = c.latent, .y_stride = c.latent, .eps = c.eps });
    const up_a: kernels.RowsArgs = .{ .K = c.latent, .N = c.hidden, .rows = sc.rows, .x_stride = c.latent, .y_stride = c.hidden };
    if (sc.rows >= 32) {
        k.rowsNax(e.*, sc.ref("ynorm"), w.up.ref, sc.ref("up"), sc.ref("part"), false, up_a);
    } else {
        k.rows(e.*, sc.ref("ynorm"), w.up.ref, sc.ref("up"), sc.ref("part"), false, up_a);
    }
    k.add(e.*, sc.ref("up"), sc.ref("sh"), sc.ref("delta"), sc.rows * c.hidden);
}
