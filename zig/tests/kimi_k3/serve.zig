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
            if (step_i == 0) {
                const dst = @as([*]f32, @ptrCast(@alignCast(p_ref.buf.contents() + p_ref.off)))[0 .. 4 * 256];
                for (dst, 0..) |*v, idx_v| v.* = 1.0 + @as(f32, @floatFromInt(idx_v % 32)) * 0.25;
            }
            lp.sumBf16(&enc, .{ .buf = out_sum, .off = 0 }, 4, 256, 256);
        }
        {
            const g_ref = lp.part();
            const g_dst = @as([*]u16, @ptrCast(@alignCast(g_ref.buf.contents() + g_ref.off)))[0 .. 4 * 256];
            for (g_dst, 0..) |*v, idx_v| v.* = @as(u16, 0x3C00) + @as(u16, @intCast(idx_v % 16));
            lp.gatherBf16(&enc, .{ .buf = out_gath, .off = 0 }, 4, 256, 512);
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null or lp.gaveUp() != 0) return error.PairEventSeamFailed;
        const sum_u16 = out_sum.slice(u16, 4 * 256);
        const first_f32: f32 = @bitCast(@as(u32, sum_u16[0]) << 16);
        try std.testing.expectApproxEqAbs(@as(f32, 2.0), first_f32, 1e-3);
        const g_u16 = out_gath.slice(u16, 4 * 512);
        try std.testing.expectEqual(@as(u16, 0x3C00), g_u16[0]);
        try std.testing.expectEqual(@as(u16, 0x3C00), g_u16[256]);

        // Verify sumBf16Two across both ping-pong slot parities (x=301 odd, x=302 even) in one command buffer.
        const cb_two = gpu.queue.commandBuffer();
        var enc_two = cb_two.compute(.serial);
        {
            const p_odd = lp.part();
            const dst_odd = @as([*]f32, @ptrCast(@alignCast(p_odd.buf.contents() + p_odd.off)))[0 .. 4 * 256];
            for (dst_odd[0 .. 4 * 128]) |*v| v.* = 1.25;
            for (dst_odd[4 * 128 .. 4 * 256]) |*v| v.* = 2.75;
            lp.sumBf16Two(&enc_two, .{ .buf = out_two_a, .off = 0 }, 128, 128, .{ .buf = out_two_b, .off = 0 }, 128, 128, 4);

            const p_even = lp.part();
            const dst_even = @as([*]f32, @ptrCast(@alignCast(p_even.buf.contents() + p_even.off)))[0 .. 4 * 256];
            for (dst_even[0 .. 4 * 128]) |*v| v.* = 1.5;
            for (dst_even[4 * 128 .. 4 * 256]) |*v| v.* = 3.25;
            lp.sumBf16Two(&enc_two, .{ .buf = out_two_a, .off = 4 * 128 * 2 }, 128, 128, .{ .buf = out_two_b, .off = 4 * 128 * 2 }, 128, 128, 4);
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
        std.debug.print("PAIR_300_EVENT_SEAMS PASS: 300+2 SharedEvent+Fence seams exact (sum={d:.2}, two={d:.2}/{d:.2})\n", .{ first_f32, two_a_f32, two_b_f32 });
    }

    std.debug.print("KIMI_NATIVE_SYNTHETIC PASS: four layers, KDA/MLA and MXFP4 MoE; greedy and keyed sampled drafted=plain, concurrent=solo; five cuts and partial-verify replay resumed=fresh; cancelled prefill leaves fresh output exact; widest verify {d}\n", .{proposal.widest});
}
