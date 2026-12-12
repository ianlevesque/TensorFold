//! Native Metal Inferact/Kimi-K3.1-Pro-DSpark (`k=7` greedy block + rank-512 Markov head) speculative drafter.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const ex = core.exlr8;
const st = ex.safetensors;
const Config = @import("config.zig").Config;
const Graph = @import("graph.zig").Graph;
const kernels = @import("kernels.zig");
const prepare = @import("prepare.zig");
const exlr8_model = @import("exlr8_model.zig");
const forward = @import("forward.zig");
const Kernels = kernels.Kernels;
const Ref = kernels.Ref;

pub const max_taps: usize = 8;
pub const max_layers: usize = 8;
pub const max_block: u32 = 8;
pub const absorb_chunk: u32 = 256;

pub const DSparkConfig = struct {
    hidden: u32 = 7168,
    inter: u32 = 14336,
    layers: u32 = 5,
    q_heads: u32 = 96,
    kv_heads: u32 = 16,
    head_dim: u32 = 64,
    eps: f32 = 1e-5,
    rope_theta: f32 = 10000.0,
    sliding_window: u32 = 2048,
    vocab: u32 = 163840,
    markov_rank: u32 = 512,
    block_size: u32 = 7,
    mask_token_id: u32 = 163839,
    num_taps: u32 = 5,
    aux_layers: [max_taps]u32 = .{ 75, 79, 83, 87, 91, 0, 0, 0 },

    pub fn qDim(c: DSparkConfig) u32 {
        return c.q_heads * c.head_dim;
    }
    pub fn kvDim(c: DSparkConfig) u32 {
        return c.kv_heads * c.head_dim;
    }
    pub fn fcIn(c: DSparkConfig) u32 {
        return c.hidden * c.num_taps;
    }

    pub fn parse(gpa: std.mem.Allocator, text: []const u8) !DSparkConfig {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const root = (try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{})).object;
        var out: DSparkConfig = .{};
        if (root.get("block_size")) |v| out.block_size = @intCast(v.integer);
        if (root.get("mask_token_id")) |v| out.mask_token_id = @intCast(v.integer);
        if (root.get("markov_rank")) |v| out.markov_rank = @intCast(v.integer);
        if (root.get("draft_vocab_size")) |v| if (v == .integer) {
            out.vocab = @intCast(v.integer);
        };
        if (root.get("aux_hidden_state_layer_ids")) |v| {
            const arr = v.array.items;
            if (arr.len == 0 or arr.len > max_taps) return error.UnsupportedDSparkConfig;
            out.num_taps = @intCast(arr.len);
            for (arr, 0..) |item, i| {
                const one_based: u32 = @intCast(item.integer);
                if (one_based == 0) return error.UnsupportedDSparkConfig;
                out.aux_layers[i] = one_based - 1;
            }
        }
        if (root.get("transformer_layer_config")) |tlc_val| {
            const tlc = tlc_val.object;
            if (tlc.get("hidden_size")) |v| out.hidden = @intCast(v.integer);
            if (tlc.get("intermediate_size")) |v| out.inter = @intCast(v.integer);
            if (tlc.get("num_hidden_layers")) |v| out.layers = @intCast(v.integer);
            if (tlc.get("num_attention_heads")) |v| out.q_heads = @intCast(v.integer);
            if (tlc.get("num_key_value_heads")) |v| out.kv_heads = @intCast(v.integer);
            if (tlc.get("head_dim")) |v| out.head_dim = @intCast(v.integer);
            if (tlc.get("sliding_window")) |v| out.sliding_window = @intCast(v.integer);
            if (tlc.get("vocab_size")) |v| out.vocab = @intCast(v.integer);
            if (tlc.get("rms_norm_eps")) |v| out.eps = switch (v) {
                .float => |f| @floatCast(f),
                .integer => |n| @floatFromInt(n),
                else => out.eps,
            };
            if (tlc.get("rope_parameters")) |rp| {
                if (rp.object.get("rope_theta")) |rt| out.rope_theta = switch (rt) {
                    .float => |f| @floatCast(f),
                    .integer => |n| @floatFromInt(n),
                    else => out.rope_theta,
                };
            } else if (tlc.get("rope_theta")) |rt| {
                out.rope_theta = switch (rt) {
                    .float => |f| @floatCast(f),
                    .integer => |n| @floatFromInt(n),
                    else => out.rope_theta,
                };
            }
        }
        try out.validate();
        return out;
    }

    pub fn validate(c: DSparkConfig) !void {
        if (c.layers == 0 or c.layers > max_layers) return error.UnsupportedDSparkConfig;
        if (c.num_taps == 0 or c.num_taps > max_taps) return error.UnsupportedDSparkConfig;
        if (c.head_dim != 64 or c.q_heads == 0 or c.kv_heads == 0 or c.q_heads % c.kv_heads != 0)
            return error.UnsupportedDSparkConfig;
        if (c.hidden == 0 or c.hidden % 64 != 0 or c.inter == 0 or c.inter % 64 != 0)
            return error.UnsupportedDSparkConfig;
        if (c.markov_rank == 0 or c.markov_rank > 512 or c.markov_rank % 4 != 0)
            return error.UnsupportedDSparkConfig;
        if (c.block_size == 0 or c.block_size >= max_block or c.sliding_window == 0)
            return error.UnsupportedDSparkConfig;
    }
};

pub const LayerWeights = struct {
    in_norm: mtl.Buffer,
    post_norm: mtl.Buffer,
    q_proj: mtl.Buffer,
    k_proj: mtl.Buffer,
    v_proj: mtl.Buffer,
    o_proj: mtl.Buffer,
    q_norm: mtl.Buffer,
    k_norm: mtl.Buffer,
    gate_proj: mtl.Buffer,
    up_proj: mtl.Buffer,
    down_proj: mtl.Buffer,
};

pub const SlotState = struct {
    pos: u32 = 0,
    avail: u32 = 0,
};

pub const PartSlice = struct {
    buffer: mtl.Buffer,
    offset: usize,
    len: usize,
};

pub const Drafter = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const Kernels,
    cfg: DSparkConfig,
    graph: *const Graph,
    rows_max: u32,
    streams: u32,

    owned: prepare.Owned,
    fc: mtl.Buffer,
    hidden_norm: mtl.Buffer,
    layers: [max_layers]LayerWeights = undefined,
    norm: mtl.Buffer,
    markov_w1: mtl.Buffer,
    markov_w2: mtl.Buffer,
    lm_head_hi: ?mtl.Buffer = null,

    taps_buf: mtl.Buffer,
    row_map: mtl.Buffer,
    aux_concat: mtl.Buffer,
    fc_out: mtl.Buffer,
    normed_ctx: mtl.Buffer,
    k_raw: mtl.Buffer,
    v_raw: mtl.Buffer,

    k_rings: mtl.Buffer,
    v_rings: mtl.Buffer,
    slots: []SlotState,

    q_ids: mtl.Buffer,
    h_buf: mtl.Buffer,
    x_norm: mtl.Buffer,
    q_raw: mtl.Buffer,
    q_rot: mtl.Buffer,
    kq_raw: mtl.Buffer,
    kq_rot: mtl.Buffer,
    vq_raw: mtl.Buffer,
    attn_out: mtl.Buffer,
    o_out: mtl.Buffer,
    gate_buf: mtl.Buffer,
    up_buf: mtl.Buffer,
    mlp_act: mtl.Buffer,
    base_logits: mtl.Buffer,
    seq_buf: mtl.Buffer,
    group_best: mtl.Buffer,
    group_id: mtl.Buffer,

    pub fn estimateBytes(c: *const Config, streams: u32, tp: u32) u64 {
        const dspark_weights: u64 = 4_950_000_000;
        const lm_hi: u64 = if (tp > 1) (@as(u64, c.vocab) / 2) * c.hidden * 2 else 0;
        const rings: u64 = @as(u64, streams) * 5 * 2 * 2048 * 1024 * 2;
        const scratch: u64 = 128 << 20;
        return dspark_weights + lm_hi + rings + scratch;
    }

    fn allocRuntimeBuffers(d: *Drafter) !void {
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const c = d.cfg;
        const qd = c.qDim();
        const kvd = c.kvDim();
        const ring_per_layer = @as(usize, c.sliding_window) * kvd * 2;
        const total_ring = @as(usize, d.streams) * c.layers * ring_per_layer;
        const groups = (c.vocab + 63) / 64;

        const specs = .{
            .{ "taps_buf", @as(usize, c.num_taps) * d.rows_max * c.hidden * 2 },
            .{ "row_map", @as(usize, absorb_chunk) * 4 },
            .{ "aux_concat", @as(usize, absorb_chunk) * c.fcIn() * 2 },
            .{ "fc_out", @as(usize, absorb_chunk) * c.hidden * 2 },
            .{ "normed_ctx", @as(usize, absorb_chunk) * c.hidden * 2 },
            .{ "k_raw", @as(usize, absorb_chunk) * kvd * 2 },
            .{ "v_raw", @as(usize, absorb_chunk) * kvd * 2 },
            .{ "k_rings", total_ring },
            .{ "v_rings", total_ring },
            .{ "q_ids", @as(usize, max_block) * 4 },
            .{ "h_buf", @as(usize, max_block) * c.hidden * 2 },
            .{ "x_norm", @as(usize, max_block) * c.hidden * 2 },
            .{ "q_raw", @as(usize, max_block) * qd * 2 },
            .{ "q_rot", @as(usize, max_block) * qd * 2 },
            .{ "kq_raw", @as(usize, max_block) * kvd * 2 },
            .{ "kq_rot", @as(usize, max_block) * kvd * 2 },
            .{ "vq_raw", @as(usize, max_block) * kvd * 2 },
            .{ "attn_out", @as(usize, max_block) * qd * 2 },
            .{ "o_out", @as(usize, max_block) * c.hidden * 2 },
            .{ "gate_buf", @as(usize, max_block) * c.inter * 2 },
            .{ "up_buf", @as(usize, max_block) * c.inter * 2 },
            .{ "mlp_act", @as(usize, max_block) * c.inter * 2 },
            .{ "base_logits", @as(usize, max_block) * c.vocab * 2 },
            .{ "seq_buf", 16 * 4 },
            .{ "group_best", @as(usize, groups) * 4 },
            .{ "group_id", @as(usize, groups) * 4 },
        };
        inline for (specs) |sp| {
            const buf = try d.device.buffer(@max(sp[1], 16), opts);
            errdefer buf.deinit();
            try d.owned.bufs.append(d.a, buf);
            d.owned.bytes += sp[1];
            @field(d, sp[0]) = buf;
        }
        @memset(d.k_rings.slice(u8, total_ring), 0);
        @memset(d.v_rings.slice(u8, total_ring), 0);
    }

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const Kernels,
        graph: *const Graph,
        target_dir: []const u8,
        drafter_dir: []const u8,
        streams: u32,
        rows_max: u32,
    ) !*Drafter {
        const cfg_path = try std.fs.path.join(gpa, &.{ drafter_dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(4 << 20));
        defer gpa.free(cfg_bytes);
        const cfg = try DSparkConfig.parse(gpa, cfg_bytes);
        if (cfg.hidden != graph.c.hidden or cfg.vocab != graph.c.vocab) return error.DSparkTargetMismatch;
        for (cfg.aux_layers[0..cfg.num_taps]) |li| {
            if (li >= graph.c.layers) return error.DSparkTargetMismatch;
        }

        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        const slots = try gpa.alloc(SlotState, streams);
        errdefer gpa.free(slots);
        @memset(slots, .{});

        d.* = .{
            .a = gpa,
            .device = device,
            .queue = queue,
            .k = k,
            .cfg = cfg,
            .graph = graph,
            .rows_max = rows_max,
            .streams = streams,
            .owned = .{ .gpa = gpa },
            .fc = undefined,
            .hidden_norm = undefined,
            .norm = undefined,
            .markov_w1 = undefined,
            .markov_w2 = undefined,
            .taps_buf = undefined,
            .row_map = undefined,
            .aux_concat = undefined,
            .fc_out = undefined,
            .normed_ctx = undefined,
            .k_raw = undefined,
            .v_raw = undefined,
            .k_rings = undefined,
            .v_rings = undefined,
            .slots = slots,
            .q_ids = undefined,
            .h_buf = undefined,
            .x_norm = undefined,
            .q_raw = undefined,
            .q_rot = undefined,
            .kq_raw = undefined,
            .kq_rot = undefined,
            .vq_raw = undefined,
            .attn_out = undefined,
            .o_out = undefined,
            .gate_buf = undefined,
            .up_buf = undefined,
            .mlp_act = undefined,
            .base_logits = undefined,
            .seq_buf = undefined,
            .group_best = undefined,
            .group_id = undefined,
        };
        errdefer d.owned.deinit();

        const st_path = try std.fs.path.join(gpa, &.{ drafter_dir, "model.safetensors" });
        defer gpa.free(st_path);
        var sf = try st.File.open(gpa, io, st_path);
        defer sf.closeCopied(io);

        const vp = graph.plan.vocab(&graph.c);
        const need_lm_hi = vp.hi < graph.c.vocab;
        const max_stage = @max(
            @as(usize, cfg.hidden) * cfg.fcIn() * 2,
            @max(@as(usize, cfg.inter) * cfg.hidden * 2, if (need_lm_hi) @as(usize, graph.c.vocab - vp.hi) * cfg.hidden * 2 else 16),
        );
        const stage = try device.buffer(max_stage, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        defer stage.deinit();

        const Helper = struct {
            d: *Drafter,
            sf: *const st.File,
            stage: mtl.Buffer,

            fn load1D(hlp: *@This(), name: []const u8, len: u32) !mtl.Buffer {
                const t = hlp.sf.get(name) orelse {
                    std.log.err("DSpark missing tensor {s}", .{name});
                    return error.MissingDSparkTensor;
                };
                if (t.dtype != .bf16 or t.rank != 1 or t.shape[0] != len) return error.TensorShape;
                const buf = try hlp.d.device.buffer(@max(t.bytes.len, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
                errdefer buf.deinit();
                @memcpy(buf.slice(u8, t.bytes.len), t.bytes);
                try hlp.d.owned.bufs.append(hlp.d.a, buf);
                hlp.d.owned.bytes += t.bytes.len;
                return buf;
            }

            fn load2D(hlp: *@This(), name: []const u8, rows: u32, cols: u32, interleave: bool) !mtl.Buffer {
                const t = hlp.sf.get(name) orelse {
                    std.log.err("DSpark missing tensor {s}", .{name});
                    return error.MissingDSparkTensor;
                };
                if (t.dtype != .bf16 or t.rank != 2 or t.shape[0] != rows or t.shape[1] != cols) return error.TensorShape;
                const dst = try hlp.d.device.buffer(@max(t.bytes.len, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
                errdefer dst.deinit();
                if (interleave) {
                    if (cols % 64 != 0) return error.NotAProjection;
                    @memcpy(hlp.stage.slice(u8, t.bytes.len), t.bytes);
                    const pool = mtl.objc.Pool.push();
                    defer pool.pop();
                    const cb = hlp.d.queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    hlp.d.k.interleaved(enc, .{ .buf = hlp.stage }, .{ .buf = dst }, rows, cols);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (cb.failure() != null) return error.GpuFailed;
                } else {
                    @memcpy(dst.slice(u8, t.bytes.len), t.bytes);
                }
                try hlp.d.owned.bufs.append(hlp.d.a, dst);
                hlp.d.owned.bytes += t.bytes.len;
                return dst;
            }
        };
        var hlp = Helper{ .d = d, .sf = &sf, .stage = stage };

        d.fc = try hlp.load2D("fc.weight", cfg.hidden, cfg.fcIn(), true);
        d.hidden_norm = try hlp.load1D("hidden_norm.weight", cfg.hidden);
        d.norm = try hlp.load1D("norm.weight", cfg.hidden);
        d.markov_w1 = try hlp.load2D("markov_head.markov_w1.weight", cfg.vocab, cfg.markov_rank, false);
        d.markov_w2 = try hlp.load2D("markov_head.markov_w2.weight", cfg.vocab, cfg.markov_rank, false);

        var name_buf: [128]u8 = undefined;
        for (0..cfg.layers) |li| {
            var lw: LayerWeights = undefined;
            lw.in_norm = try hlp.load1D(try std.fmt.bufPrint(&name_buf, "layers.{d}.input_layernorm.weight", .{li}), cfg.hidden);
            lw.post_norm = try hlp.load1D(try std.fmt.bufPrint(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{li}), cfg.hidden);
            lw.q_proj = try hlp.load2D(try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{li}), cfg.qDim(), cfg.hidden, true);
            lw.k_proj = try hlp.load2D(try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{li}), cfg.kvDim(), cfg.hidden, true);
            lw.v_proj = try hlp.load2D(try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{li}), cfg.kvDim(), cfg.hidden, true);
            lw.o_proj = try hlp.load2D(try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{li}), cfg.hidden, cfg.qDim(), true);
            lw.q_norm = try hlp.load1D(try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{li}), cfg.head_dim);
            lw.k_norm = try hlp.load1D(try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{li}), cfg.head_dim);
            lw.gate_proj = try hlp.load2D(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{li}), cfg.inter, cfg.hidden, true);
            lw.up_proj = try hlp.load2D(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj.weight", .{li}), cfg.inter, cfg.hidden, true);
            lw.down_proj = try hlp.load2D(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj.weight", .{li}), cfg.hidden, cfg.inter, true);
            d.layers[li] = lw;
        }

        if (need_lm_hi) {
            if (!exlr8_model.isExlr8Dir(io, gpa, target_dir)) return error.UnsupportedDSparkShardedLmHead;
            var arena = std.heap.ArenaAllocator.init(gpa);
            defer arena.deinit();
            const a = arena.allocator();
            const vpath = try std.fmt.allocPrint(a, "{s}/dense/exlr8-vocab.safetensors", .{target_dir});
            var vf = try st.File.open(gpa, io, vpath);
            defer vf.closeCopied(io);
            const vv = try ex.metadata.View.parse(a, vf.map.memory);
            const m_lm = try ex.dense.Matrix.fromView(vv, a, "lm_head");
            if (!try m_lm.verify()) return error.Exlr8ChecksumMismatch;
            if (m_lm.record.format != .bf16) return error.UnsupportedExlr8DenseFormat;
            const hi_rows: u32 = graph.c.vocab - vp.hi;
            const hi_bytes: usize = @as(usize, hi_rows) * cfg.hidden * 2;
            const src_off: usize = @as(usize, vp.hi) * cfg.hidden * 2;
            @memcpy(stage.slice(u8, hi_bytes), m_lm.data[0].bytes[src_off..][0..hi_bytes]);
            const dst = try device.buffer(hi_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
            errdefer dst.deinit();
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            k.interleaved(enc, .{ .buf = stage }, .{ .buf = dst }, hi_rows, cfg.hidden);
            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GpuFailed;
            try d.owned.bufs.append(gpa, dst);
            d.owned.bytes += hi_bytes;
            d.lm_head_hi = dst;
        }

        try d.allocRuntimeBuffers();
        std.log.info("Kimi DSpark loaded from {s}: {d} layers, k={d} greedy block, SWA-{d}, {d:.2} GB Metal", .{
            drafter_dir,
            cfg.layers,
            cfg.block_size,
            cfg.sliding_window,
            @as(f64, @floatFromInt(d.owned.bytes)) / 1e9,
        });
        return d;
    }

    pub fn initSynthetic(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const Kernels,
        graph: *const Graph,
        streams: u32,
        rows_max: u32,
    ) !*Drafter {
        var cfg: DSparkConfig = .{
            .hidden = graph.c.hidden,
            .inter = 512,
            .layers = 2,
            .q_heads = 12,
            .kv_heads = 4,
            .head_dim = 64,
            .sliding_window = 16,
            .vocab = graph.c.vocab,
            .markov_rank = 128,
            .block_size = 7,
            .mask_token_id = graph.c.vocab - 1,
            .num_taps = @min(graph.c.layers, 4),
            .aux_layers = .{ 0, 1, 2, 3, 0, 0, 0, 0 },
        };
        for (0..cfg.num_taps) |i| cfg.aux_layers[i] = @intCast(i);
        try cfg.validate();

        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        const slots = try gpa.alloc(SlotState, streams);
        errdefer gpa.free(slots);
        @memset(slots, .{});

        d.* = .{
            .a = gpa,
            .device = device,
            .queue = queue,
            .k = k,
            .cfg = cfg,
            .graph = graph,
            .rows_max = rows_max,
            .streams = streams,
            .owned = .{ .gpa = gpa },
            .fc = undefined,
            .hidden_norm = undefined,
            .norm = undefined,
            .markov_w1 = undefined,
            .markov_w2 = undefined,
            .taps_buf = undefined,
            .row_map = undefined,
            .aux_concat = undefined,
            .fc_out = undefined,
            .normed_ctx = undefined,
            .k_raw = undefined,
            .v_raw = undefined,
            .k_rings = undefined,
            .v_rings = undefined,
            .slots = slots,
            .q_ids = undefined,
            .h_buf = undefined,
            .x_norm = undefined,
            .q_raw = undefined,
            .q_rot = undefined,
            .kq_raw = undefined,
            .kq_rot = undefined,
            .vq_raw = undefined,
            .attn_out = undefined,
            .o_out = undefined,
            .gate_buf = undefined,
            .up_buf = undefined,
            .mlp_act = undefined,
            .base_logits = undefined,
            .seq_buf = undefined,
            .group_best = undefined,
            .group_id = undefined,
        };
        errdefer d.owned.deinit();

        const SynthAlloc = struct {
            d: *Drafter,
            seed: u32 = 701,
            fn make(sa: *@This(), count: u32, kind: u32) !mtl.Buffer {
                const bytes = @as(usize, count) * 2;
                const buf = try sa.d.device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
                errdefer buf.deinit();
                try sa.d.owned.bufs.append(sa.d.a, buf);
                sa.d.owned.bytes += bytes;
                const cb = sa.d.queue.commandBuffer();
                const enc = cb.compute(.serial);
                sa.d.k.fill(enc, .{ .buf = buf }, .bf16, .{ .seed = sa.seed, .count = count, .kind = kind, .e0 = 0 });
                sa.seed += 17;
                enc.end();
                cb.commit();
                cb.wait();
                return buf;
            }
        };
        var sa = SynthAlloc{ .d = d };
        d.fc = try sa.make(cfg.hidden * cfg.fcIn(), kernels.fill_w);
        d.hidden_norm = try sa.make(cfg.hidden, kernels.fill_one);
        d.norm = try sa.make(cfg.hidden, kernels.fill_one);
        d.markov_w1 = try sa.make(cfg.vocab * cfg.markov_rank, kernels.fill_w);
        d.markov_w2 = try sa.make(cfg.vocab * cfg.markov_rank, kernels.fill_w);
        for (0..cfg.layers) |li| {
            d.layers[li] = .{
                .in_norm = try sa.make(cfg.hidden, kernels.fill_one),
                .post_norm = try sa.make(cfg.hidden, kernels.fill_one),
                .q_proj = try sa.make(cfg.qDim() * cfg.hidden, kernels.fill_w),
                .k_proj = try sa.make(cfg.kvDim() * cfg.hidden, kernels.fill_w),
                .v_proj = try sa.make(cfg.kvDim() * cfg.hidden, kernels.fill_w),
                .o_proj = try sa.make(cfg.hidden * cfg.qDim(), kernels.fill_w),
                .q_norm = try sa.make(cfg.head_dim, kernels.fill_one),
                .k_norm = try sa.make(cfg.head_dim, kernels.fill_one),
                .gate_proj = try sa.make(cfg.inter * cfg.hidden, kernels.fill_w),
                .up_proj = try sa.make(cfg.inter * cfg.hidden, kernels.fill_w),
                .down_proj = try sa.make(cfg.hidden * cfg.inter, kernels.fill_w),
            };
        }
        try d.allocRuntimeBuffers();
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        d.owned.deinit();
        d.a.free(d.slots);
        d.a.destroy(d);
    }

    pub fn buffers(d: *const Drafter, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        try out.appendSlice(gpa, d.owned.bufs.items);
    }

    pub fn taps(d: *const Drafter) forward.Taps {
        return .{ .layers = d.cfg.aux_layers[0..d.cfg.num_taps], .out = d.taps_buf };
    }

    pub fn resetSlot(d: *Drafter, slot: u32) void {
        d.slots[slot] = .{};
    }

    fn ringOffset(d: *const Drafter, slot: u32, layer_idx: usize) usize {
        const per_layer = @as(usize, d.cfg.sliding_window) * d.cfg.kvDim() * 2;
        return (@as(usize, slot) * d.cfg.layers + layer_idx) * per_layer;
    }

    pub fn snapBytes(d: *const Drafter, at: u32) u64 {
        const used: u64 = @min(at, d.cfg.sliding_window);
        return 2 * @as(u64, d.cfg.layers) * used * d.cfg.kvDim() * 2;
    }

    pub fn appendSnapshotParts(d: *const Drafter, a: std.mem.Allocator, out: anytype, slot: u32, pos: u32) !void {
        const used: usize = @min(pos, d.cfg.sliding_window);
        if (used == 0) return;
        const len = used * @as(usize, d.cfg.kvDim()) * 2;
        for (0..d.cfg.layers) |li| {
            const off = d.ringOffset(slot, li);
            try out.append(a, .{ .buffer = d.k_rings, .offset = off, .len = len });
            try out.append(a, .{ .buffer = d.v_rings, .offset = off, .len = len });
        }
    }

    pub fn restoreSlotPos(d: *Drafter, slot: u32, pos: u32) void {
        d.slots[slot] = .{ .pos = pos, .avail = @min(pos, d.cfg.sliding_window) };
    }

    /// Absorb `total_rows` contiguous rows starting at `src_row0` in `taps_buf` at sequence `start_pos`.
    pub fn absorbContiguous(d: *Drafter, part_buf: mtl.Buffer, slot: u32, start_pos: u32, src_row0: u32, total_rows: u32) !void {
        if (total_rows == 0) return;
        const swa = d.cfg.sliding_window;
        const skip: u32 = if (total_rows > swa) total_rows - swa else 0;
        var pos = start_pos + skip;
        var r0 = src_row0 + skip;
        var rem = total_rows - skip;

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        const c = d.cfg;
        const fc_in = c.fcIn();
        const kvd = c.kvDim();
        const part_ref: Ref = .{ .buf = part_buf };

        while (rem > 0) {
            const n = @min(rem, absorb_chunk);
            d.k.dsparkPackTaps(enc, .{ .buf = d.taps_buf }, .{ .buf = d.row_map }, .{ .buf = d.aux_concat }, .{
                .rows = n,
                .rows_max = d.rows_max,
                .hidden = c.hidden,
                .taps = c.num_taps,
                .src_row0 = r0,
                .use_map = 0,
            });
            d.k.rows(enc, .{ .buf = d.aux_concat }, .{ .buf = d.fc }, .{ .buf = d.fc_out }, part_ref, false, .{
                .K = fc_in,
                .N = c.hidden,
                .rows = n,
                .x_stride = fc_in,
                .y_stride = c.hidden,
            });
            d.k.rmsNorm(enc, .{ .buf = d.fc_out }, .{ .buf = d.hidden_norm }, .{ .buf = d.normed_ctx }, n, .{
                .D = c.hidden,
                .x_stride = c.hidden,
                .y_stride = c.hidden,
                .eps = c.eps,
            });
            for (0..c.layers) |li| {
                const lw = d.layers[li];
                d.k.rows(enc, .{ .buf = d.normed_ctx }, .{ .buf = lw.k_proj }, .{ .buf = d.k_raw }, part_ref, false, .{
                    .K = c.hidden,
                    .N = kvd,
                    .rows = n,
                    .x_stride = c.hidden,
                    .y_stride = kvd,
                });
                d.k.rows(enc, .{ .buf = d.normed_ctx }, .{ .buf = lw.v_proj }, .{ .buf = d.v_raw }, part_ref, false, .{
                    .K = c.hidden,
                    .N = kvd,
                    .rows = n,
                    .x_stride = c.hidden,
                    .y_stride = kvd,
                });
                const ring_off = d.ringOffset(slot, li);
                d.k.dsparkStoreKv(
                    enc,
                    .{ .buf = d.k_raw },
                    .{ .buf = d.v_raw },
                    .{ .buf = lw.k_norm },
                    .{ .buf = d.k_rings, .off = ring_off },
                    .{ .buf = d.v_rings, .off = ring_off },
                    .{
                        .rows = n,
                        .kv_heads = c.kv_heads,
                        .start_pos = pos,
                        .ring = c.sliding_window,
                        .eps = c.eps,
                        .theta = c.rope_theta,
                    },
                );
            }
            pos += n;
            r0 += n;
            rem -= n;
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.KimiGpuFailed;

        const prev_avail = if (start_pos == d.slots[slot].pos) d.slots[slot].avail else 0;
        d.slots[slot].pos = start_pos + total_rows;
        d.slots[slot].avail = @min(prev_avail + total_rows, swa);
    }

    /// Propose `depth` (`1 <= depth <= cfg.block_size`) strictly greedy draft tokens starting from `anchor_token` at `query_start_pos`.
    pub fn propose(d: *Drafter, part_buf: mtl.Buffer, slot: u32, anchor_token: u32, query_start_pos: u32, depth: u32, out: []u32) !void {
        const c = d.cfg;
        const Q = @min(depth, c.block_size);
        if (Q == 0 or out.len < Q) return;

        const q_slice = d.q_ids.slice(u32, Q);
        q_slice[0] = anchor_token;
        for (q_slice[1..]) |*tok| tok.* = c.mask_token_id;
        d.seq_buf.slice(u32, Q + 1)[0] = anchor_token;

        const ctx_avail: u32 = if (d.slots[slot].pos == query_start_pos) d.slots[slot].avail else 0;
        const qd = c.qDim();
        const kvd = c.kvDim();
        const part_ref: Ref = .{ .buf = part_buf };
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.queue.commandBufferUnretained();
        const enc = cb.compute(.serial);

        d.k.embedRows(enc, .{ .buf = d.q_ids }, d.graph.head.embed.ref, .{ .buf = d.h_buf }, Q, c.hidden);
        for (0..c.layers) |li| {
            const lw = d.layers[li];
            d.k.rmsNorm(enc, .{ .buf = d.h_buf }, .{ .buf = lw.in_norm }, .{ .buf = d.x_norm }, Q, .{
                .D = c.hidden,
                .x_stride = c.hidden,
                .y_stride = c.hidden,
                .eps = c.eps,
            });
            d.k.rows(enc, .{ .buf = d.x_norm }, .{ .buf = lw.q_proj }, .{ .buf = d.q_raw }, part_ref, false, .{
                .K = c.hidden,
                .N = qd,
                .rows = Q,
                .x_stride = c.hidden,
                .y_stride = qd,
            });
            d.k.rows(enc, .{ .buf = d.x_norm }, .{ .buf = lw.k_proj }, .{ .buf = d.kq_raw }, part_ref, false, .{
                .K = c.hidden,
                .N = kvd,
                .rows = Q,
                .x_stride = c.hidden,
                .y_stride = kvd,
            });
            d.k.rows(enc, .{ .buf = d.x_norm }, .{ .buf = lw.v_proj }, .{ .buf = d.vq_raw }, part_ref, false, .{
                .K = c.hidden,
                .N = kvd,
                .rows = Q,
                .x_stride = c.hidden,
                .y_stride = kvd,
            });
            d.k.dsparkPrepQk(enc, .{ .buf = d.q_raw }, .{ .buf = d.kq_raw }, .{ .buf = lw.q_norm }, .{ .buf = lw.k_norm }, .{ .buf = d.q_rot }, .{ .buf = d.kq_rot }, .{
                .rows = Q,
                .q_heads = c.q_heads,
                .kv_heads = c.kv_heads,
                .start_pos = query_start_pos,
                .eps = c.eps,
                .theta = c.rope_theta,
            });
            const ring_off = d.ringOffset(slot, li);
            d.k.dsparkSwaAttend(
                enc,
                .{ .buf = d.q_rot },
                .{ .buf = d.k_rings, .off = ring_off },
                .{ .buf = d.v_rings, .off = ring_off },
                .{ .buf = d.kq_rot },
                .{ .buf = d.vq_raw },
                .{ .buf = d.attn_out },
                .{
                    .rows = Q,
                    .q_heads = c.q_heads,
                    .kv_heads = c.kv_heads,
                    .start_pos = query_start_pos,
                    .ctx_avail = ctx_avail,
                    .ring = c.sliding_window,
                    .window = c.sliding_window,
                    .scale = scale,
                },
            );
            d.k.rows(enc, .{ .buf = d.attn_out }, .{ .buf = lw.o_proj }, .{ .buf = d.o_out }, part_ref, false, .{
                .K = qd,
                .N = c.hidden,
                .rows = Q,
                .x_stride = qd,
                .y_stride = c.hidden,
            });
            d.k.add(enc, .{ .buf = d.h_buf }, .{ .buf = d.o_out }, .{ .buf = d.h_buf }, Q * c.hidden);

            d.k.rmsNorm(enc, .{ .buf = d.h_buf }, .{ .buf = lw.post_norm }, .{ .buf = d.x_norm }, Q, .{
                .D = c.hidden,
                .x_stride = c.hidden,
                .y_stride = c.hidden,
                .eps = c.eps,
            });
            d.k.rows(enc, .{ .buf = d.x_norm }, .{ .buf = lw.gate_proj }, .{ .buf = d.gate_buf }, part_ref, false, .{
                .K = c.hidden,
                .N = c.inter,
                .rows = Q,
                .x_stride = c.hidden,
                .y_stride = c.inter,
            });
            d.k.rows(enc, .{ .buf = d.x_norm }, .{ .buf = lw.up_proj }, .{ .buf = d.up_buf }, part_ref, false, .{
                .K = c.hidden,
                .N = c.inter,
                .rows = Q,
                .x_stride = c.hidden,
                .y_stride = c.inter,
            });
            d.k.dsparkSwiglu(enc, .{ .buf = d.gate_buf }, .{ .buf = d.up_buf }, .{ .buf = d.mlp_act }, Q * c.inter);
            d.k.rows(enc, .{ .buf = d.mlp_act }, .{ .buf = lw.down_proj }, .{ .buf = d.o_out }, part_ref, false, .{
                .K = c.inter,
                .N = c.hidden,
                .rows = Q,
                .x_stride = c.inter,
                .y_stride = c.hidden,
            });
            d.k.add(enc, .{ .buf = d.h_buf }, .{ .buf = d.o_out }, .{ .buf = d.h_buf }, Q * c.hidden);
        }

        d.k.rmsNorm(enc, .{ .buf = d.h_buf }, .{ .buf = d.norm }, .{ .buf = d.x_norm }, Q, .{
            .D = c.hidden,
            .x_stride = c.hidden,
            .y_stride = c.hidden,
            .eps = c.eps,
        });

        const vp = d.graph.plan.vocab(&d.graph.c);
        const vn_lo = vp.hi - vp.lo;
        d.k.rows(enc, .{ .buf = d.x_norm }, d.graph.head.lm_head.ref, .{ .buf = d.base_logits }, part_ref, false, .{
            .K = c.hidden,
            .N = vn_lo,
            .rows = Q,
            .x_stride = c.hidden,
            .y_stride = c.vocab,
        });
        if (d.lm_head_hi) |hi_buf| {
            const vn_hi = c.vocab - vn_lo;
            d.k.rows(enc, .{ .buf = d.x_norm }, .{ .buf = hi_buf }, .{ .buf = d.base_logits, .off = @as(usize, vn_lo) * 2 }, part_ref, false, .{
                .K = c.hidden,
                .N = vn_hi,
                .rows = Q,
                .x_stride = c.hidden,
                .y_stride = c.vocab,
            });
        }

        const groups = (c.vocab + 63) / 64;
        for (0..Q) |step_i| {
            const ma: kernels.DSparkMarkovArgs = .{
                .vocab = c.vocab,
                .rank = c.markov_rank,
                .step = @intCast(step_i),
                .groups = groups,
            };
            d.k.dsparkMarkovStep(
                enc,
                .{ .buf = d.base_logits },
                .{ .buf = d.markov_w1 },
                .{ .buf = d.markov_w2 },
                .{ .buf = d.seq_buf },
                .{ .buf = d.group_best },
                .{ .buf = d.group_id },
                ma,
            );
            d.k.dsparkMarkovPick(enc, .{ .buf = d.group_best }, .{ .buf = d.group_id }, .{ .buf = d.seq_buf }, ma);
        }

        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.KimiGpuFailed;

        const seq_out = d.seq_buf.slice(u32, Q + 1);
        @memcpy(out[0..Q], seq_out[1 .. Q + 1]);
    }
};
