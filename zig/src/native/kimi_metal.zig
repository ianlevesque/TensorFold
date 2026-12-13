//! Kimi K3 / K3.1 on one Metal device or a 2-Mac MCDMA Pair (`--speed-up`), supporting EXLR8 v4 + DSA top-2048 MLA.
const std = @import("std");
const mtl = @import("metal");
const family = @import("kimi_k3");
const api = @import("engine_api");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const Pair = tf.pair.Pair;
const cache_fit = @import("cache_fit.zig");
const Gpu = @import("kimi_gpu.zig").Gpu;
const M = family.backend.Metal;
const A = std.mem.Allocator;
const GiB: u64 = 1 << 30;
const max_supported_ctx: i64 = 262144;

const Host = struct {
    a: A,
    gpu: ?Gpu = null,
    pair: ?*Pair = null,
    shards: ?family.shards.Shards = null,
    graph: ?family.graph.Graph = null,
    dspark: ?*family.dspark.Drafter = null,
    metal: ?*M = null,
    cache: ?api.prompt_cache.Store = null,
    config: ?lanes.Config = null,
    clock: lanes.backend.WallClock = undefined,
    core: ?lanes.Engine = null,
    host: ?api.LaneHost = null,
    warm: mtl.keepalive.Target = undefined,
    follower: ?std.Thread = null,
    limit: u64 = 0,
    started: bool = false,

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.started) h.host.?.stop();
        if (h.cache) |*store| store.deinit();
        if (h.follower) |th| {
            if (h.pair) |p| p.stopFollowing();
            th.join();
        }
        if (h.pair) |p| {
            p.deinit();
            h.a.destroy(p);
        }
        if (h.core) |*core| core.deinit();
        if (h.config) |*config| config.deinit(h.a);
        if (h.metal) |m| m.deinit();
        if (h.dspark) |ds| ds.deinit();
        if (h.graph) |*graph| graph.deinit();
        if (h.shards) |*shards| shards.deinit();
        if (h.gpu) |*gpu| gpu.deinit();
        h.a.destroy(h);
    }
    fn healthy(ptr: *anyopaque) bool {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.pair) |p| if (!p.solo and p.failed.load(.acquire)) return false;
        return h.metal.?.healthy.load(.acquire);
    }
    fn readMemory(ptr: ?*anyopaque, reset_peak: bool) ?api.Memory {
        const h: *Host = @ptrCast(@alignCast(ptr.?));
        return cache_fit.hostMemory(h.limit, reset_peak);
    }
    fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const g = &h.graph.?;
        const kh = g.plan.kdaHeads(&g.c);
        const extra: u64 = if (h.dspark) |ds| ds.snapBytes(at) else 0;
        return family.snapshot.boundWithHeads(&g.c, kh.hi - kh.lo, at, family.backend.window) + extra;
    }
    fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !api.prompt_cache.Saved {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.KimiSnapshotOwner));
        const m = h.metal.?;
        const slot = try m.find(stream);
        if (m.state.streams[slot].pos != at or at > stream.prompt_len) return error.KimiSnapshotPosition;
        const saved = try family.snapshot.save(m, slot, stream.prompt()[0..at]);
        return @as(api.prompt_cache.Saved, @ptrCast(saved));
    }
    fn snapRestore(ptr: *anyopaque, owner: ?*anyopaque, saved: api.prompt_cache.Saved) !void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.KimiSnapshotOwner));
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        const m = h.metal.?;
        if (m.find(stream)) |slot| {
            try family.snapshot.restore(m, slot, snap, stream.prompt(), @intCast(stream.reuse.at));
        } else |_| {
            _ = try m.acquire(stream);
        }
    }
    fn snapDrop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const snap: *family.snapshot.Snap = @ptrCast(@alignCast(saved));
        if (h.metal) |m| m.replicateSnapDrop(snap.peer_id);
        snap.deinit(h.a);
    }
    fn snapCharge(_: *anyopaque, saved: api.prompt_cache.Saved) u64 {
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        return snap.charge();
    }
};

fn followThread(h: *Host) void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const p = h.pair.?;
    defer p.follower_done.store(true, .release);
    family.follow.follow(h.metal.?) catch |err| {
        p.quarantine(err);
        std.log.err("kimi_k3 rank 1: following rank 0 ended: {s}", .{@errorName(err)});
    };
}

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1 or o.rank != 0) return "Kimi: pass --speed-up <settings.json> for 2-Mac TP=2 rather than --tp/--rank";
    if (o.device) |id| if (id != 0) return "Kimi: this native adapter serves the default Metal device only";
    if (o.vision != null) return "Kimi: image input is not supported by this text adapter";
    if (o.kv8 or o.prompt_int8) return "Kimi: this adapter retains bf16 activations and the exact latent cache";
    if (o.precision) |p| if (p != .full) return "Kimi: --precision checkpoint is unsupported; use full";
    if (o.mtp_drafts != null or o.mtp_confidence != null) return "Kimi: MTP confidence flags are unsupported; pass --drafter <dspark-dir> for DSpark k=7 drafting";
    if (o.slide or o.learn != null or o.learn_conversations or o.recall or o.record != null or o.spill != .off) return "Kimi: learned states and on-disk prompt states are not implemented";
    if (o.loops != null) return "Kimi: --loops is for a looped model, not this fixed-layer graph";
    if (o.policy.len != 0) return "Kimi: --policy is unsupported";
    if (o.decode_share != null) return "Kimi: --decode-share is not qualified for this adapter";
    if (o.segments) |n| if (n != 1) return "Kimi: --segments must be 1; independent streams already share exact rounds";
    const count = requestedLanes(o);
    if (count == 0 or count > 8) return "Kimi: --parallel must be 1 through 8";
    if (o.keep) |n| if (n < 0) return "Kimi: --checkpoint-slots must be nonnegative";
    if (o.prompt_cache_gib) |n| if (!std.math.isFinite(n) or n < 0 or n > 1024) return "Kimi: --prompt-cache-gib must be a finite budget from 0 through 1024";
    return null;
}

fn requestedLanes(o: api.Open) u32 {
    return @import("automatic_lanes").bounded(o.lanes, o.lanes_fixed, 8);
}

pub fn open(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (refusal(o)) |why| {
        problem.* = why;
        return null;
    }
    return inner(a, gpa, io, o, problem) catch |err| {
        if (err == error.OutOfMemory) return err;
        if (problem.*.len == 0) problem.* = words(null, err) orelse
            try std.fmt.allocPrint(a, "Kimi: this native Metal adapter cannot open the checkpoint ({s})", .{@errorName(err)});
        return null;
    };
}

fn inner(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !api.Opened {
    const config_path = try std.fs.path.join(a, &.{ o.dir, "config.json" });
    defer a.free(config_path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, config_path, a, .limited(16 << 20));
    defer a.free(bytes);
    const c = try family.config.parse(gpa, bytes);
    try family.graph.nativeShape(c);
    const is_exlr8 = family.exlr8_model.isExlr8Dir(io, gpa, o.dir);
    const default_ctx: i64 = if (is_exlr8) 32768 else if (c.dsa != null) 2047 else 4096;
    const capacity: i64 = o.context orelse default_ctx;
    if (capacity < 1 or capacity > max_supported_ctx) {
        problem.* = "Kimi: --context must be 1 through 262144";
        return error.KimiContextLimit;
    }
    try c.checkEnd(0, @intCast(capacity));

    const streams = requestedLanes(o);
    const cache: u64 = if (o.prompt_cache_gib) |g| @intFromFloat(g * GiB) else 8 * GiB;
    const tp_guess: u32 = if (o.speed_up != null) 2 else 1;
    const local_heads: u32 = (c.kda_heads + tp_guess - 1) / tp_guess;
    const ram = mtl.ResidencySet.totalRam() orelse return error.KimiUnknownMemoryBudget;
    const limit = ram / 100 * mtl.ResidencySet.share_percent;
    const fill_rows: u32 = if (is_exlr8) family.backend.exlr8_gpu_rows else family.backend.gpu_rows;
    const dspark_dir: ?[]const u8 = if (o.drafts) o.drafter else null;
    const dspark_fixed: u64 = if (dspark_dir != null) family.dspark.Drafter.estimateBytes(&c, streams, tp_guess) else 0;
    const fixed = (if (is_exlr8) @as(u64, 6) else 4) * GiB + family.snapshot.boundWithHeads(&c, local_heads, @intCast(capacity), family.backend.window) * streams;

    if (is_exlr8) {
        const ex_w = family.exlr8_model.exlr8WeightBytes(c, tp_guess);
        try budget(a, ex_w.dense_prepared + ex_w.experts_mapped + fixed + dspark_fixed + cache, limit, problem);
    } else {
        const weight = try family.graph.weightBytes(gpa, c);
        try budget(a, weight.source + weight.prepared + fixed + dspark_fixed + cache, limit, problem);
    }

    const t0 = mtl.clock.seconds();
    const h = try gpa.create(Host);
    h.* = .{ .a = gpa, .limit = limit };
    errdefer Host.close(h);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    h.gpu = try Gpu.init();
    const gpu = &h.gpu.?;
    const working_limit = @min(limit, gpu.device.maxWorkingSet());
    h.limit = working_limit;

    // Pair exchange slot: max(fill_rows * (3584 + 7168) * 4, fill_rows * 81920 * 2).
    const slot_bytes: usize = @max(@as(usize, fill_rows) * (c.latent + c.hidden) * 4, @as(usize, fill_rows) * ((c.vocab + 1) / 2) * 2);
    if (o.speed_up) |sp_path| {
        h.pair = try Pair.init(gpa, io, gpu.device, sp_path, slot_bytes);
    }

    const tp: u32 = if (h.pair) |p| p.ranks() else 1;
    const rank: u32 = if (h.pair) |p| p.rank else 0;
    const plan: family.parallel.Plan = .{ .tp = tp, .rank = rank, .ep = tp, .ep_rank = rank };

    var buffers: std.ArrayList(mtl.Buffer) = .empty;
    defer buffers.deinit(gpa);

    if (is_exlr8) {
        const ex_w = family.exlr8_model.exlr8WeightBytes(c, tp);
        const rank_cache: u64 = if (rank == 0) cache else 0;
        const rank_dspark: u64 = if (rank == 0 and dspark_dir != null) family.dspark.Drafter.estimateBytes(&c, streams, tp) else 0;
        try budget(a, ex_w.dense_prepared + ex_w.experts_mapped + fixed + rank_dspark + rank_cache, working_limit, problem);
        h.graph = try family.graph.Graph.loadExlr8(gpa, io, gpu.device, gpu.queue, &gpu.k, c, plan, o.dir, fill_rows);
    } else {
        if (tp != 1) return error.UnsupportedKimiShardsTp;
        const weight = try family.graph.weightBytes(gpa, c);
        h.shards = try family.shards.Shards.open(gpa, io, gpu.device, o.dir);
        var physical: u64 = 0;
        for (h.shards.?.files.items) |file| physical += (try std.Io.Dir.cwd().statFile(io, file.path, .{})).size;
        try budget(a, @max(weight.source, physical) + weight.prepared + fixed + dspark_fixed + cache, working_limit, problem);
        h.graph = try family.graph.Graph.load(gpa, gpu.device, gpu.queue, &gpu.k, c, h.shards.?.source());
        try h.shards.?.buffers(&buffers, gpa);
    }

    if (rank == 0) if (dspark_dir) |ddir| {
        h.dspark = try family.dspark.Drafter.load(gpa, io, gpu.device, gpu.queue, &gpu.k, &h.graph.?, o.dir, ddir, streams, fill_rows);
    };

    h.metal = try M.initWithPairAndDrafter(gpa, &h.graph.?, gpu.device, gpu.queue, &gpu.k, h.pair, h.dspark, streams, @intCast(capacity), buffers.items);
    const m = h.metal.?;
    var actual: u64 = m.last.length();
    inline for (@typeInfo(family.round.Scratch).@"struct".field_names, @typeInfo(family.round.Scratch).@"struct".field_types) |f, T| {
        if (T == mtl.Buffer) actual += @field(m.scratch, f).length();
    }
    buffers.clearRetainingCapacity();
    try m.state.buffers(&buffers, gpa);
    for (buffers.items) |b| actual += b.length();
    if (actual > fixed) return error.KimiScratchBound;

    if (h.pair) |p| try p.ready();

    var facts = m.facts();
    facts.copy_drafts = o.drafts and h.dspark == null;
    h.config = try lanes.Config.init(gpa, facts, family.backend.window, family.backend.window - 1);
    if (h.dspark != null) h.config.?.timed = false;
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config.?, m.backend(), h.clock.clock());
    const rank0 = rank == 0;
    h.host = nativeHost(gpa, io, &h.core.?, .{
        .benchmark_ranks = tp,
        .benchmark_group = if (h.pair) |p| p.benchmark_group else null,
        .name = if (c.dsa != null) "kimi_k31" else "kimi_k3",
        .lanes = streams,
        .context_window = @intCast(capacity),
        .prefill_step = fill_rows,
        .structures = true,
        .thinking_budget = false,
        .reasoning = true,
        .prompt_cache = rank0 and cache > 0,
        // Keep exact user/history prompt endpoints resident instead of running a post-reply
        // background warm pass whose equal-born reply-end snapshot (~8.2 GiB at 250K) would
        // supersede and evict the user prompt endpoint under budget pressure (causing ends_inside
        // misses on prompt replays, retries, and shared-prefix queries).
        .warm_turns = false,
        .plain_only = !o.drafts,
        .policy = if (is_exlr8 and h.dspark != null)
            "Kimi K3.1 Pro EXLR8 v4 + DSA top-2048 MLA + DSpark k=7 on Metal"
        else if (is_exlr8)
            "Kimi K3.1 Pro EXLR8 v4 + DSA top-2048 MLA on Metal"
        else
            "Kimi resident Metal adapter",
    });
    if (h.pair) |p| {
        h.host.?.health = if (p.solo) .{ .ctx = h, .read = Host.healthy } else p.healthSource(api.HealthSource);
    } else {
        h.host.?.health = .{ .ctx = h, .read = Host.healthy };
    }
    h.host.?.memory = .{ .ctx = h, .read = Host.readMemory };
    h.warm = .{ .queue = gpu.queue, .scratch = m.last };
    h.host.?.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    if (rank0 and cache > 0) {
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = h, .vtable = &.{ .bytes = Host.snapBytes, .save = Host.snapSave, .restore = Host.snapRestore, .drop = Host.snapDrop, .charged = Host.snapCharge } }, .{ .chunk = 256, .min_prompt = 0, .warm = .off, .repeat_min = 1 }, cache);
        if (o.keep) |n| h.cache.?.most = @intCast(n);
        h.host.?.cache = &h.cache.?;
        h.host.?.info_.prompt_cache_capacity = .{ .budget_bytes = cache, .minimum_state_bytes = Host.snapBytes(h, 1) };
    }
    try h.host.?.start();
    h.started = true;
    if (h.pair) |p| if (!p.solo and p.rank == 1) {
        h.follower = try std.Thread.spawn(.{ .stack_size = 16 << 20 }, followThread, .{h});
    };
    const alloc_gb = @as(f64, @floatFromInt(gpu.device.allocated())) / 1e9;
    std.log.info("Kimi ({s}) loaded in {d:.1} s, {d:.1} GB allocated on Metal, rank {d}/{d}, context {d} tokens, {d} streams", .{
        if (is_exlr8) "EXLR8" else "BF16/MXFP4",
        mtl.clock.seconds() - t0,
        alloc_gb,
        rank,
        tp,
        capacity,
        streams,
    });
    return .{ .engine = h.host.?.engine(), .close = Host.close, .ctx = h };
}

fn nativeHost(a: A, io: std.Io, core: *lanes.Engine, info: api.Info) api.LaneHost {
    var h = api.LaneHost.init(a, io, core, info);
    // XTML has a multi-token channel closer; do not inherit the generic lane host's answer-budget claims.
    h.info_.answer_limit = false;
    h.info_.loop_guard = false;
    h.explain = .{ .text = words };
    return h;
}

fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.FollowsPeer => "this Mac is rank 1 of the pair: send requests to rank 0",
        error.KimiScratchBound => "Kimi: stream state and working buffers exceed this adapter's reserved memory budget; the checkpoint cannot be opened safely",
        error.K31ContextLimit => family.config.dsa_config.limit_message,
        error.KimiContextLimit => "Kimi: prompt plus reply, including the reused prefix, exceeds configured --context",
        error.KimiSnapshotCapacity => "Kimi: cached prompt state exceeds this engine's configured --context",
        error.KimiSnapshotPrefix => "Kimi: cached prompt state does not match this prompt or engine",
        else => null,
    };
}

fn budget(a: A, need: u64, limit: u64, problem: *[]const u8) !void {
    if (need <= limit and mtl.ResidencySet.margin <= limit - need) return;
    problem.* = try std.fmt.allocPrint(a, "Kimi: resident checkpoint, prepared projections, streams and prompt states need {d:.2} GiB plus reserve; the load budget is {d:.2} GiB. The complete model does not fit on one Mac; this adapter has no SSD residency path", .{ @as(f64, @floatFromInt(need)) / GiB, @as(f64, @floatFromInt(limit)) / GiB });
    return error.KimiDoesNotFit;
}

test "Kimi full release refuses by budget before opening shaders, shards or weights" {
    const a = std.testing.allocator;
    var temp = std.testing.tmpDir(.{});
    defer temp.cleanup();
    try temp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = family.graph.k31_fixture });
    const path = try temp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(path);
    var why: []const u8 = "";
    const result = try open(a, a, std.testing.io, pathOpen(path), &why);
    defer a.free(why);
    try std.testing.expect(result == null);
    try std.testing.expect(std.mem.indexOf(u8, why, "complete model does not fit") != null);
}

fn pathOpen(path: []const u8) api.Open {
    return .{ .dir = path, .model_type = "kimi_k31", .lanes = 1 };
}

test "Kimi native capabilities remain limited after the shared lane host constructor" {
    const a = std.testing.allocator;
    var config = try lanes.Config.init(a, .{}, 1, 0);
    defer config.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &config, target.backend(), clock.clock());
    defer core.deinit();
    var h = nativeHost(a, std.testing.io, &core, .{ .thinking_budget = false, .reasoning = true, .prompt_cache = true, .warm_turns = false });
    const actual = h.engine().info();
    try std.testing.expect(actual.reasoning and actual.prompt_cache and !actual.warm_turns);
    try std.testing.expect(!actual.thinking_budget and !actual.answer_limit and !actual.loop_guard);
    try std.testing.expectEqualStrings(family.config.dsa_config.limit_message, h.words(error.K31ContextLimit));
    try std.testing.expect(std.mem.indexOf(u8, h.words(error.KimiSnapshotCapacity), "configured --context") != null);
}

test "Kimi scratch budget refusal names working memory rather than an internal error" {
    const want = "Kimi: stream state and working buffers exceed this adapter's reserved memory budget; the checkpoint cannot be opened safely";
    try std.testing.expectEqualStrings(want, words(null, error.KimiScratchBound) orelse @errorName(error.KimiScratchBound));
}

test "Metal capabilities: Kimi clamps only automatic lanes to its eight-stream adapter limit" {
    const automatic: api.Open = .{ .dir = "", .model_type = "kimi_k3", .lanes = 64 };
    try std.testing.expectEqual(@as(u32, 8), requestedLanes(automatic));
    try std.testing.expect(refusal(automatic) == null);
    const eight: api.Open = .{ .dir = "", .model_type = "kimi_k3", .lanes = 8, .lanes_fixed = true };
    try std.testing.expectEqual(@as(u32, 8), requestedLanes(eight));
    try std.testing.expect(refusal(eight) == null);
    const nine: api.Open = .{ .dir = "", .model_type = "kimi_k3", .lanes = 9, .lanes_fixed = true };
    try std.testing.expectEqual(@as(u32, 9), requestedLanes(nine));
    try std.testing.expectEqualStrings("Kimi: --parallel must be 1 through 8", refusal(nine).?);
}
