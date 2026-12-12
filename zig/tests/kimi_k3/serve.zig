//! Cut-down synthetic K3 through the real lane adapter; no checkpoint or K3.1 reference is used.
const std = @import("std");
const mtl = @import("metal");
const k3 = @import("kimi_k3");
const lanes = @import("lanes");
const Gpu = @import("gpu.zig").Gpu;
const Synth = @import("synth.zig").Synth;
const M = k3.backend.Metal;
const A = std.mem.Allocator;

const Proposal = struct {
    ids: [7]u32 = .{ 1, 2, 3, 4, 5, 6, 7 },
    widest: u32 = 0,
    rounds: usize = 0,
    fn interface(p: *@This()) lanes.proposer.Proposer {
        return .{ .ptr = p, .vtable = &.{ .propose = propose, .last_match = match, .round = observed, .priced = true } };
    }
    fn propose(ptr: *anyopaque, _: []const u32, most: i64) ![]const u32 {
        const p: *@This() = @ptrCast(@alignCast(ptr));
        return p.ids[0..@min(p.ids.len, @as(usize, @intCast(@max(0, most))))];
    }
    fn match(_: *anyopaque) i64 {
        return 16;
    }
    fn observed(ptr: *anyopaque, rows: u32, _: u32) void {
        const p: *@This() = @ptrCast(@alignCast(ptr));
        p.widest = @max(p.widest, rows);
        p.rounds += 1;
    }
};

fn tokens(a: A, io: std.Io, m: *M, prompt: []const u32, proposal: ?*Proposal, saved: ?*k3.snapshot.Snap, sample: ?lanes.Sampling) ![]u32 {
    var config = try lanes.Config.init(a, m.facts(), k3.backend.window, k3.backend.window - 1);
    defer config.deinit(a);
    config.timed = false;
    var clock: lanes.backend.WallClock = .{ .io = io };
    var engine = lanes.Engine.init(a, &config, m.backend(), clock.clock());
    defer engine.deinit();
    var s = try lanes.Stream.init(a, .{ .id = "synthetic", .prompt = prompt, .max_new = 8, .sampling = sample, .drafts = proposal != null, .proposer = if (proposal) |p| p.interface() else null, .reuse = if (saved) |p| .{ .saved = p, .at = p.position.pos } else .{} });
    defer s.deinit(a);
    try engine.addStream(&s);
    var rounds: usize = 0;
    while (engine.activeCount() > 0) : (rounds += 1) {
        if (rounds > 64) return error.SyntheticRoundLimit;
        try engine.step();
    }
    try std.testing.expectEqual(@as(usize, 8), s.emitted().len);
    if (saved) |p| try std.testing.expectEqual(p.position.pos, s.cached);
    return a.dupe(u32, s.emitted());
}

fn together(a: A, io: std.Io, m: *M, prompts: []const []const u32, answers: []const []const u32, sample: ?lanes.Sampling) !void {
    var config = try lanes.Config.init(a, m.facts(), k3.backend.window, k3.backend.window - 1);
    defer config.deinit(a);
    config.timed = false;
    var clock: lanes.backend.WallClock = .{ .io = io };
    var engine = lanes.Engine.init(a, &config, m.backend(), clock.clock());
    defer engine.deinit();
    var streams: [2]lanes.Stream = undefined;
    var ready: usize = 0;
    defer for (streams[0..ready]) |*s| s.deinit(a);
    for (prompts, 0..) |p, i| {
        streams[i] = try lanes.Stream.init(a, .{ .id = if (i == 0) "a" else "b", .prompt = p, .max_new = 8, .sampling = sample, .drafts = false });
        ready += 1;
        try engine.addStream(&streams[i]);
    }
    var rounds: usize = 0;
    while (engine.activeCount() > 0) : (rounds += 1) {
        if (rounds > 64) return error.SyntheticRoundLimit;
        try engine.step();
    }
    for (&streams, answers) |*s, want| try std.testing.expectEqualSlices(u32, want, s.emitted());
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var gpu = try Gpu.init();
    defer gpu.deinit();
    var source: Synth = .{ .gpa = a, .device = gpu.device, .queue = gpu.queue, .k = &gpu.k };
    defer source.deinit();
    var c: k3.config.Config = .{};
    c.layers = 4;
    c.experts = 16;
    c.vocab = 512;
    c.full_attn = .empty;
    c.full_attn.set(3);
    var graph = try k3.graph.Graph.load(a, gpu.device, gpu.queue, &gpu.k, c, source.source());
    defer graph.deinit();
    source.sync();
    const m = try M.init(a, &graph, gpu.device, gpu.queue, &gpu.k, 3, 128, source.bufs.items);
    defer m.deinit();
    const p0 = [_]u32{ 1, 7, 3, 1, 7, 3, 1, 7, 3, 1, 7, 3, 1, 7, 3, 1, 7 };
    const p1 = [_]u32{ 5, 2, 4, 8, 5, 2, 4, 8, 5 };
    const plain = try tokens(a, init.io, m, &p0, null, null, null);
    defer a.free(plain);
    const first_logits = try a.dupe(u16, m.logits(0));
    defer a.free(first_logits);
    for (first_logits) |bits| try std.testing.expect(std.math.isFinite(@as(f32, @bitCast(@as(u32, bits) << 16))));
    const solo = try tokens(a, init.io, m, &p1, null, null, null);
    defer a.free(solo);
    try std.testing.expect(!std.mem.eql(u16, first_logits, m.logits(0)));
    std.debug.print("KIMI_NATIVE_TOKENS plain={any} other_prompt={any}; finite logits differ across prompts\n", .{ plain, solo });
    var proposal: Proposal = .{};
    const drafted = try tokens(a, init.io, m, &p0, &proposal, null, null);
    defer a.free(drafted);
    try std.testing.expectEqualSlices(u32, plain, drafted);
    try std.testing.expect(proposal.widest > 1 and proposal.rounds > 0);
    try together(a, init.io, m, &.{ &p0, &p1 }, &.{ plain, solo }, null);
    const sample: lanes.Sampling = .{ .seed = 973, .temperature = 0.7, .top_k = 8, .top_p = 0.9 };
    const sampled_plain = try tokens(a, init.io, m, &p0, null, null, sample);
    defer a.free(sampled_plain);
    const sampled_other = try tokens(a, init.io, m, &p1, null, null, sample);
    defer a.free(sampled_other);
    var sampled_proposal: Proposal = .{};
    const sampled_drafted = try tokens(a, init.io, m, &p0, &sampled_proposal, null, sample);
    defer a.free(sampled_drafted);
    try std.testing.expectEqualSlices(u32, sampled_plain, sampled_drafted);
    try std.testing.expect(sampled_proposal.widest > 1);
    try together(a, init.io, m, &.{ &p0, &p1 }, &.{ sampled_plain, sampled_other }, sample);
    std.debug.print("KIMI_NATIVE_SAMPLED seed=973 plain={any} other_prompt={any}\n", .{ sampled_plain, sampled_other });
    const backend = m.backend();
    for ([_]usize{ 1, 4, 15, 16, 17 }) |cut| {
        var prefix = try lanes.Stream.init(a, .{ .id = "prefix", .prompt = p0[0..cut], .max_new = 0, .drafts = false });
        defer prefix.deinit(a);
        try backend.vtable.prefill(backend.ptr, &prefix);
        const slot = try m.find(&prefix);
        const saved = try k3.snapshot.save(m, slot, prefix.prompt());
        defer saved.deinit(a);
        try std.testing.expect(saved.charge() <= k3.snapshot.bound(&c, @intCast(cut), k3.backend.window));
        backend.vtable.release(backend.ptr, &prefix);
        const resumed = try tokens(a, init.io, m, &p0, null, saved, null);
        defer a.free(resumed);
        try std.testing.expectEqualSlices(u32, plain, resumed);
    }
    // Capture after keeping only part of a verify window, while KDA's state still needs its logged replay.
    var base = try lanes.Stream.init(a, .{ .id = "rollback", .prompt = p0[0..11], .max_new = 8, .drafts = false });
    defer base.deinit(a);
    try backend.vtable.prefill(backend.ptr, &base);
    var positions = [_]u64{ 12, 13, 14, 15, 16, 17 };
    const held_ids = [_]u32{ 9, 4, 3, 2, 1 };
    const windows = [_]lanes.backend.Window{.{ .stream = &base, .pending = 7, .held = 0, .tokens = &held_ids, .parents = null, .positions = &positions }};
    var drawn: [6]u32 = undefined;
    var held: [5]u32 = undefined;
    var verified = [_]lanes.backend.Verified{.{ .sampled = &drawn, .drafts = &held }};
    try backend.vtable.verify(backend.ptr, &windows, &verified);
    try std.testing.expectEqualSlices(u32, m.scratch.tokens.slice(u32, drawn.len), &drawn);
    try backend.vtable.keep(backend.ptr, &windows, &.{&.{ 0, 1, 2 }});
    const rollback_slot = try m.find(&base);
    try std.testing.expectEqual(@as(u32, 3), m.state.streams[rollback_slot].kept);
    var forced: [14]u32 = undefined;
    @memcpy(forced[0..11], p0[0..11]);
    @memcpy(forced[11..], &[_]u32{ 7, 9, 4 });
    const replay = try k3.snapshot.save(m, rollback_slot, &forced);
    defer replay.deinit(a);
    backend.vtable.release(backend.ptr, &base);
    const fresh = try tokens(a, init.io, m, &forced, null, null, null);
    defer a.free(fresh);
    const restored = try tokens(a, init.io, m, &forced, null, replay, null);
    defer a.free(restored);
    try std.testing.expectEqualSlices(u32, fresh, restored);
    const sampled_fresh = try tokens(a, init.io, m, &forced, null, null, sample);
    defer a.free(sampled_fresh);
    const sampled_restored = try tokens(a, init.io, m, &forced, null, replay, sample);
    defer a.free(sampled_restored);
    try std.testing.expectEqualSlices(u32, sampled_fresh, sampled_restored);
    const Cancel = struct {
        fn check(ptr: *anyopaque) bool {
            return @as(*const bool, @ptrCast(@alignCast(ptr))).*;
        }
    };
    var cancelled = false;
    var cancel_stream = try lanes.Stream.init(a, .{ .id = "cancel", .prompt = &p0, .max_new = 8, .drafts = false, .cancel_check = .{ .ptr = &cancelled, .check = Cancel.check } });
    defer cancel_stream.deinit(a);
    defer backend.vtable.release(backend.ptr, &cancel_stream);
    try std.testing.expect(!try backend.vtable.prefill_step.?(backend.ptr, &cancel_stream, 4));
    cancelled = true;
    try std.testing.expectError(error.Cancelled, backend.vtable.prefill_step.?(backend.ptr, &cancel_stream, 4));
    try std.testing.expectEqual(@as(u32, 4), cancel_stream.fill_at.load(.acquire));
    backend.vtable.release(backend.ptr, &cancel_stream);
    const after_cancel = try tokens(a, init.io, m, &p0, null, null, null);
    defer a.free(after_cancel);
    try std.testing.expectEqualSlices(u32, plain, after_cancel);

    // K3.1 sparse DSA check (topk = 8 with 25-token prompt + 8 generated tokens = 33 positions > topk, plus snapshot restore & draft verify)
    {
        var dsa_src: Synth = .{ .gpa = a, .device = gpu.device, .queue = gpu.queue, .k = &gpu.k };
        defer dsa_src.deinit();
        var c31 = c;
        c31.dsa = .{ .heads = 32, .dim = 128, .topk = 8 };
        var g31 = try k3.graph.Graph.load(a, gpu.device, gpu.queue, &gpu.k, c31, dsa_src.source());
        defer g31.deinit();
        dsa_src.sync();
        const m31 = try M.init(a, &g31, gpu.device, gpu.queue, &gpu.k, 2, 128, dsa_src.bufs.items);
        defer m31.deinit();
        const long_p = [_]u32{ 2, 5, 9, 11, 3, 7, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89 };
        const dsa_plain = try tokens(a, init.io, m31, &long_p, null, null, null);
        defer a.free(dsa_plain);
        var dsa_prop: Proposal = .{};
        const dsa_drafted = try tokens(a, init.io, m31, &long_p, &dsa_prop, null, null);
        defer a.free(dsa_drafted);
        try std.testing.expectEqualSlices(u32, dsa_plain, dsa_drafted);
        const b31 = m31.backend();
        var pref31 = try lanes.Stream.init(a, .{ .id = "dsa_pref", .prompt = long_p[0..19], .max_new = 0, .drafts = false });
        defer pref31.deinit(a);
        try b31.vtable.prefill(b31.ptr, &pref31);
        const slot31 = try m31.find(&pref31);
        const snap31 = try k3.snapshot.save(m31, slot31, pref31.prompt());
        defer snap31.deinit(a);
        b31.vtable.release(b31.ptr, &pref31);
        const dsa_resumed = try tokens(a, init.io, m31, &long_p, null, snap31, null);
        defer a.free(dsa_resumed);
        try std.testing.expectEqualSlices(u32, dsa_plain, dsa_resumed);
        std.debug.print("KIMI_K31_DSA_SPARSE PASS: topk=8 over 33 tokens: drafted=plain and snapshot resumed=fresh ({any})\n", .{dsa_plain});
    }


    // 300-seam single-command-buffer Metal SharedEvent + Fence Pair verification (matches 93-layer K3.1 forward seam count)
    {
        const Pair = k3.Pair;
        const lp = try Pair.initLoopback(a, gpu.device, 16 * 512 * 4, 0);
        defer {
            lp.deinit();
            a.destroy(lp);
        }
        const out_sum = try gpu.device.buffer(4 * 256 * 2, mtl.ResourceOptions.shared);
        defer out_sum.deinit();
        const out_gath = try gpu.device.buffer(4 * 512 * 2, mtl.ResourceOptions.shared);
        defer out_gath.deinit();
        const out_two_a = try gpu.device.buffer(8 * 128 * 2, mtl.ResourceOptions.shared);
        defer out_two_a.deinit();
        const out_two_b = try gpu.device.buffer(8 * 128 * 2, mtl.ResourceOptions.shared);
        defer out_two_b.deinit();

        const cb = gpu.queue.commandBuffer();
        var enc = cb.compute(.serial);
        for (0..299) |step_i| {
            const p_ref = lp.part();
            if (step_i <= 1) {
                const dst = @as([*]u16, @ptrCast(@alignCast(p_ref.buf.contents() + p_ref.off)))[0 .. 4 * 256];
                for (dst, 0..) |*v, idx_v| {
                    const val = 1.0 + @as(f32, @floatFromInt(idx_v % 32)) * 0.25;
                    v.* = @truncate(@as(u32, @bitCast(val)) >> 16);
                }
            }
            lp.sumBf16Wire(&enc, .{ .buf = out_sum, .off = 0 }, 4, 256, 256);
        }
        {
            const g_ref = lp.part();
            const g_dst = @as([*]u16, @ptrCast(@alignCast(g_ref.buf.contents() + g_ref.off)))[0 .. 4 * 256];
            for (g_dst, 0..) |*v, idx_v| v.* = @as(u16, 0x3C00) + @as(u16, @intCast(idx_v % 16));
            lp.gatherBf16(&enc, .{ .buf = out_gath, .off = 0 }, 4, 256, 512);
        }
        enc.end();
        const t_seams0 = mtl.clock.seconds();
        cb.commit();
        cb.wait();
        const seams_ms = (mtl.clock.seconds() - t_seams0) * 1000.0;
        if (cb.failure() != null or lp.gaveUp() != 0) return error.PairEventSeamFailed;
        const sum_u16 = out_sum.slice(u16, 4 * 256);
        const first_f32: f32 = @bitCast(@as(u32, sum_u16[0]) << 16);
        try std.testing.expectApproxEqAbs(@as(f32, 2.0), first_f32, 1e-3);
        const g_u16 = out_gath.slice(u16, 4 * 512);
        try std.testing.expectEqual(@as(u16, 0x3C00), g_u16[0]);
        try std.testing.expectEqual(@as(u16, 0x3C00), g_u16[256]);

        // Verify sumBf16WireTwo across both ping-pong slot parities (x=301 odd, x=302 even) in one command buffer.
        const cb_two = gpu.queue.commandBuffer();
        var enc_two = cb_two.compute(.serial);
        {
            const p_odd = lp.part();
            const dst_odd = @as([*]u16, @ptrCast(@alignCast(p_odd.buf.contents() + p_odd.off)))[0 .. 4 * 256];
            for (dst_odd[0 .. 4 * 128]) |*v| v.* = @truncate(@as(u32, @bitCast(@as(f32, 1.25))) >> 16);
            for (dst_odd[4 * 128 .. 4 * 256]) |*v| v.* = @truncate(@as(u32, @bitCast(@as(f32, 2.75))) >> 16);
            lp.sumBf16WireTwo(&enc_two, .{ .buf = out_two_a, .off = 0 }, 128, 128, .{ .buf = out_two_b, .off = 0 }, 128, 128, 4);

            const p_even = lp.part();
            const dst_even = @as([*]u16, @ptrCast(@alignCast(p_even.buf.contents() + p_even.off)))[0 .. 4 * 256];
            for (dst_even[0 .. 4 * 128]) |*v| v.* = @truncate(@as(u32, @bitCast(@as(f32, 1.5))) >> 16);
            for (dst_even[4 * 128 .. 4 * 256]) |*v| v.* = @truncate(@as(u32, @bitCast(@as(f32, 3.25))) >> 16);
            lp.sumBf16WireTwo(&enc_two, .{ .buf = out_two_a, .off = 4 * 128 * 2 }, 128, 128, .{ .buf = out_two_b, .off = 4 * 128 * 2 }, 128, 128, 4);
        }
        enc_two.end();
        cb_two.commit();
        cb_two.wait();
        if (cb_two.failure() != null or lp.gaveUp() != 0) return error.PairEventSeamFailed;
        const two_odd_a: f32 = @bitCast(@as(u32, out_two_a.slice(u16, 8 * 128)[0]) << 16);
        const two_odd_b: f32 = @bitCast(@as(u32, out_two_b.slice(u16, 8 * 128)[0]) << 16);
        const two_a_f32: f32 = @bitCast(@as(u32, out_two_a.slice(u16, 8 * 128)[4 * 128]) << 16);
        const two_b_f32: f32 = @bitCast(@as(u32, out_two_b.slice(u16, 8 * 128)[4 * 128]) << 16);
        try std.testing.expectApproxEqAbs(@as(f32, 2.5), two_odd_a, 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, 5.5), two_odd_b, 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, 3.0), two_a_f32, 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, 6.5), two_b_f32, 1e-3);
        std.debug.print("PAIR_300_FAST_SEAMS PASS: 300+2 in-encoder BF16-wire seams exact in {d:.2} ms (sum={d:.2}, two={d:.2}/{d:.2})\n", .{ seams_ms, first_f32, two_a_f32, two_b_f32 });
    }

    // Verify EXLR8 4 MiB pmcgx_lut initialization and fused k3_situ_rotate bit-exactness vs situ_mul + tf_exlr8_rotate
    {
        var op_pipes = try k3.exlr8_projection.Pipelines.load(gpu.device);
        defer op_pipes.deinit();
        try std.testing.expectEqual(@as(usize, 1048576 * 4), op_pipes.pmcgx_lut.length());
        const lut_f16 = op_pipes.pmcgx_lut.slice(f16, 1048576 * 2);
        var non_zero: usize = 0;
        for ([_]usize{ 0, 1, 7, 1023, 65535, 524287, 1048575 }) |st_idx| {
            const lut_v0: f32 = @floatCast(lut_f16[2 * st_idx]);
            const lut_v1: f32 = @floatCast(lut_f16[2 * st_idx + 1]);
            try std.testing.expect(std.math.isFinite(lut_v0) and std.math.isFinite(lut_v1));
            if (lut_v0 != 0 or lut_v1 != 0) non_zero += 1;
        }
        try std.testing.expect(non_zero >= 6);

        // Bit-exactness check: k3_situ_rotate vs k3_situ_mul + tf_exlr8_rotate across 16 pairs (8 active, 8 NOWHERE) x 3072 cols
        const pairs_n: u32 = 16;
        const halves: u32 = 24;
        const z_blocks: u32 = 28;
        const N: u32 = halves * 128;
        const z_cols: u32 = z_blocks * 128;
        const opts = mtl.ResourceOptions.shared;
        const gu = try gpu.device.buffer(pairs_n * 2 * N * 2, opts);
        defer gu.deinit();
        const act_ref = try gpu.device.buffer(pairs_n * N * 2, opts);
        defer act_ref.deinit();
        const rot_ref = try gpu.device.buffer(pairs_n * N * 4, opts);
        defer rot_ref.deinit();
        const rot_fused = try gpu.device.buffer(pairs_n * N * 4, opts);
        defer rot_fused.deinit();
        const z_ref = try gpu.device.buffer(pairs_n * z_cols * 4, opts);
        defer z_ref.deinit();
        const z_fused = try gpu.device.buffer(pairs_n * z_cols * 4, opts);
        defer z_fused.deinit();
        const where_buf = try gpu.device.buffer(pairs_n * 4, opts);
        defer where_buf.deinit();
        const suh_buf = try gpu.device.buffer(pairs_n * 4, opts);
        defer suh_buf.deinit();
        const halves_buf = try gpu.device.buffer(2 * N * 2, opts);
        defer halves_buf.deinit();
        const signs_buf = try gpu.device.buffer(N, opts);
        defer signs_buf.deinit();

        const gu_s = gu.slice(u16, pairs_n * 2 * N);
        for (gu_s, 0..) |*v, idx| {
            const val: f32 = (@as(f32, @floatFromInt(idx % 97)) - 48.0) * 0.125;
            v.* = @truncate(@as(u32, @bitCast(val)) >> 16);
        }
        const h_s = halves_buf.slice(f16, 2 * N);
        for (h_s, 0..) |*v, idx| v.* = @floatCast((@as(f32, @floatFromInt(idx % 31)) - 15.0) * 0.0625);
        const w_s = where_buf.slice(u32, pairs_n);
        const suh_s = suh_buf.slice(u32, pairs_n);
        for (0..pairs_n) |p| {
            w_s[p] = if (p % 2 == 0) @intCast(p / 2) else 0xFFFFFFFF;
            suh_s[p] = if (p % 4 == 0) 0 else N;
        }
        @memset(z_ref.slice(f32, pairs_n * z_cols), 42.0);
        @memset(z_fused.slice(f32, pairs_n * z_cols), 42.0);
        @memset(rot_ref.slice(f32, pairs_n * N), 0.0);
        @memset(rot_fused.slice(f32, pairs_n * N), 0.0);

        const cb_sr = gpu.queue.commandBuffer();
        const enc_sr = cb_sr.compute(.serial);
        gpu.k.situMul(enc_sr, .{ .buf = gu }, .{ .buf = act_ref }, .{ .buf = where_buf }, .{ .buf = z_ref }, .{
            .rows = pairs_n,
            .N = N,
            .check_where = 1,
            .z_cols = z_cols,
            .beta = 4.0,
            .lin = 25.0,
        });
        try k3.exlr8_projection.encodeRotate(
            &op_pipes,
            enc_sr,
            .{ .buf = act_ref },
            signs_buf,
            halves_buf,
            .{ .buf = rot_ref },
            .{
                .rows = 1,
                .x_stride = pairs_n * N,
                .r_stride = pairs_n * N,
                .slot_cols = N,
                .scales = 1,
                .row_slots = pairs_n,
            },
            halves,
            pairs_n,
            .{ .buf = suh_buf },
        );
        gpu.k.situRotate(enc_sr, .{ .buf = gu }, .{ .buf = halves_buf }, .{ .buf = suh_buf }, .{ .buf = where_buf }, .{ .buf = rot_fused }, .{ .buf = z_fused }, .{
            .rows = pairs_n,
            .halves = halves,
            .check_where = 1,
            .z_blocks = z_blocks,
            .per_row_scale = 1,
            .beta = 4.0,
            .lin = 25.0,
        });
        enc_sr.end();
        cb_sr.commit();
        cb_sr.wait();
        if (cb_sr.failure() != null) return error.GpuFailed;

        const r_ref_s = rot_ref.slice(u32, pairs_n * N);
        const r_fus_s = rot_fused.slice(u32, pairs_n * N);
        for (0..pairs_n) |p| {
            if (w_s[p] != 0xFFFFFFFF) {
                try std.testing.expectEqualSlices(u32, r_ref_s[p * N .. (p + 1) * N], r_fus_s[p * N .. (p + 1) * N]);
            }
        }
        try std.testing.expectEqualSlices(u32, z_ref.slice(u32, pairs_n * z_cols), z_fused.slice(u32, pairs_n * z_cols));
        std.debug.print("EXLR8_LUT_AND_SITU_ROTATE PASS: 4 MiB pmcgx_lut initialized and k3_situ_rotate bit-identical to situ_mul+rotate\n", .{});
    }

    // End-to-end synthetic Kimi K3.1 DSpark (k=7 greedy block + low-rank Markov head + SWA-16 ring + snapshot save/restore)
    {
        var ds_src: Synth = .{ .gpa = a, .device = gpu.device, .queue = gpu.queue, .k = &gpu.k };
        defer ds_src.deinit();
        var cds = c;
        cds.dsa = .{ .heads = 32, .dim = 128, .topk = 8 };
        var gds = try k3.graph.Graph.load(a, gpu.device, gpu.queue, &gpu.k, cds, ds_src.source());
        defer gds.deinit();
        ds_src.sync();

        const m_plain = try M.init(a, &gds, gpu.device, gpu.queue, &gpu.k, 2, 128, ds_src.bufs.items);
        defer m_plain.deinit();

        const drafter = try k3.dspark.Drafter.initSynthetic(a, gpu.device, gpu.queue, &gpu.k, &gds, 2, k3.backend.gpu_rows);
        defer drafter.deinit();
        const m_ds = try M.initWithPairAndDrafter(a, &gds, gpu.device, gpu.queue, &gpu.k, null, drafter, 2, 128, ds_src.bufs.items);
        defer m_ds.deinit();

        const ds_prompt = [_]u32{ 2, 5, 9, 11, 3, 7, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71 };
        const ref_greedy = try tokens(a, init.io, m_plain, &ds_prompt, null, null, null);
        defer a.free(ref_greedy);
        const ref_sampled = try tokens(a, init.io, m_plain, &ds_prompt, null, null, sample);
        defer a.free(ref_sampled);

        const runDspark = struct {
            fn go(alloc: A, io_h: std.Io, md: *M, prm: []const u32, saved_snap: ?*k3.snapshot.Snap, smp: ?lanes.Sampling) !struct { out: []u32, drafted: u64 } {
                var cfg_ds = try lanes.Config.init(alloc, md.facts(), k3.backend.window, k3.backend.window - 1);
                defer cfg_ds.deinit(alloc);
                cfg_ds.timed = false;
                var clk: lanes.backend.WallClock = .{ .io = io_h };
                var eng = lanes.Engine.init(alloc, &cfg_ds, md.backend(), clk.clock());
                defer eng.deinit();
                var st_s = try lanes.Stream.init(alloc, .{
                    .id = "dspark_synth",
                    .prompt = prm,
                    .max_new = 8,
                    .sampling = smp,
                    .drafts = true,
                    .reuse = if (saved_snap) |sp| .{ .saved = sp, .at = sp.position.pos } else .{},
                });
                defer st_s.deinit(alloc);
                try eng.addStream(&st_s);
                var rds: usize = 0;
                while (eng.activeCount() > 0) : (rds += 1) {
                    if (rds > 64) return error.SyntheticRoundLimit;
                    try eng.step();
                }
                try std.testing.expectEqual(@as(usize, 8), st_s.emitted().len);
                return .{ .out = try alloc.dupe(u32, st_s.emitted()), .drafted = eng.drafted };
            }
        }.go;

        const got_greedy = try runDspark(a, init.io, m_ds, &ds_prompt, null, null);
        defer a.free(got_greedy.out);
        try std.testing.expectEqualSlices(u32, ref_greedy, got_greedy.out);
        try std.testing.expect(got_greedy.drafted >= 7);

        const got_sampled = try runDspark(a, init.io, m_ds, &ds_prompt, null, sample);
        defer a.free(got_sampled.out);
        try std.testing.expectEqualSlices(u32, ref_sampled, got_sampled.out);
        try std.testing.expect(got_sampled.drafted >= 7);

        // Snapshot save & restore with DSpark SWA ring across cut=18 (> SWA-16 wrap!)
        const b_ds = m_ds.backend();
        var pref_ds = try lanes.Stream.init(a, .{ .id = "ds_pref", .prompt = ds_prompt[0..18], .max_new = 0, .drafts = true });
        defer pref_ds.deinit(a);
        try b_ds.vtable.prefill(b_ds.ptr, &pref_ds);
        const slot_ds = try m_ds.find(&pref_ds);
        const snap_ds = try k3.snapshot.save(m_ds, slot_ds, pref_ds.prompt());
        defer snap_ds.deinit(a);
        b_ds.vtable.release(b_ds.ptr, &pref_ds);

        const got_resumed = try runDspark(a, init.io, m_ds, &ds_prompt, snap_ds, null);
        defer a.free(got_resumed.out);
        try std.testing.expectEqualSlices(u32, ref_greedy, got_resumed.out);
        std.debug.print("KIMI_DSPARK_SYNTHETIC PASS: k=7 greedy block + rank-128 Markov + SWA-16 ring exact (drafted={d}, greedy={any})\n", .{ got_greedy.drafted, got_greedy.out });
    }

    std.debug.print("KIMI_NATIVE_SYNTHETIC PASS: four layers, KDA/MLA and MXFP4 MoE; greedy and keyed sampled drafted=plain, concurrent=solo; five cuts and partial-verify replay resumed=fresh; cancelled prefill leaves fresh output exact; widest verify {d}\n", .{proposal.widest});
}
