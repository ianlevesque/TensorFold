//! Rank 0 -> Rank 1 command replication over MCDMA Pair for Kimi K3 / K3.1 TP=2 serving.
const std = @import("std");
const round = @import("round.zig");
const snapshot = @import("snapshot.zig");
const Metal = @import("backend.zig").Metal;

pub const Kind = enum(u32) {
    reset = 1,
    run = 2,
    advance = 3,
    window_pos = 4,
    snap_save = 5,
    snap_restore = 6,
    snap_drop = 7,
};

fn activeRank0(m: *const Metal) bool {
    const p = m.pair orelse return false;
    return !p.solo and p.rank == 0;
}

pub fn sendReset(m: *Metal, slot: u32) !void {
    if (!activeRank0(m)) return;
    try m.pair.?.send(@intFromEnum(Kind.reset), &.{slot});
}

pub fn sendRun(m: *Metal, segments: []const round.Segment, ids: []const u32) !void {
    if (!activeRank0(m)) return;
    m.cmd_words.clearRetainingCapacity();
    try m.cmd_words.append(m.a, @intCast(segments.len));
    for (segments) |seg| {
        try m.cmd_words.appendSlice(m.a, &.{ seg.slot, seg.rows, @intFromBool(seg.commit) });
    }
    try m.cmd_words.append(m.a, @intCast(ids.len));
    try m.cmd_words.appendSlice(m.a, ids);
    try m.pair.?.send(@intFromEnum(Kind.run), m.cmd_words.items);
}

pub fn sendAdvance(m: *Metal, slot: u32, rows: u32, commit: bool, kept: u32) !void {
    if (!activeRank0(m)) return;
    try m.pair.?.send(@intFromEnum(Kind.advance), &.{ slot, rows, @intFromBool(commit), kept });
}

pub fn sendWindowPos(m: *Metal, slot: u32, start: u32, verified: u32, kept: u32) !void {
    if (!activeRank0(m)) return;
    try m.pair.?.send(@intFromEnum(Kind.window_pos), &.{ slot, start, verified, kept });
}

pub fn sendSnapSave(m: *Metal, snap_id: u32, slot: u32, at: u32) !void {
    if (!activeRank0(m)) return;
    try m.pair.?.send(@intFromEnum(Kind.snap_save), &.{ snap_id, slot, at });
}

pub fn sendSnapRestore(m: *Metal, snap_id: u32, slot: u32, at: u32) !void {
    if (!activeRank0(m)) return;
    try m.pair.?.send(@intFromEnum(Kind.snap_restore), &.{ snap_id, slot, at });
}

pub fn sendSnapDrop(m: *Metal, snap_id: u32) void {
    if (!activeRank0(m)) return;
    m.pair.?.send(@intFromEnum(Kind.snap_drop), &.{snap_id}) catch |err| {
        std.log.err("kimi_k3 rank 0: peer missed snap_drop({d}): {s}", .{ snap_id, @errorName(err) });
    };
}

const Reader = struct {
    w: []const u32,
    at: usize = 0,

    fn one(r: *Reader) !u32 {
        if (r.at >= r.w.len) return error.CommandOutOfStep;
        r.at += 1;
        return r.w[r.at - 1];
    }
    fn many(r: *Reader, n: usize) ![]const u32 {
        if (r.at + n > r.w.len) return error.CommandOutOfStep;
        r.at += n;
        return r.w[r.at - n .. r.at];
    }
};

/// Rank 1 loop: execute Rank 0's GPU rounds, slot transitions, and prompt-cache snapshots in lockstep.
pub fn follow(m: *Metal) !void {
    const p = m.pair orelse return error.FollowsPeer;
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(m.a);
    var segs: [8]round.Segment = undefined;
    while (try p.next(m.a, &words)) |raw_kind| {
        var r: Reader = .{ .w = words.items };
        const kind = std.enums.fromInt(Kind, raw_kind) orelse return error.CommandOutOfStep;
        const outcome: anyerror!void = switch (kind) {
            .reset => blk: {
                m.state.reset(try r.one());
                break :blk {};
            },
            .run => blk: {
                const nseg = try r.one();
                if (nseg == 0 or nseg > segs.len) return error.CommandOutOfStep;
                for (segs[0..nseg]) |*s| {
                    s.* = .{ .slot = try r.one(), .rows = try r.one(), .commit = (try r.one()) != 0 };
                }
                const nids = try r.one();
                const ids = try r.many(nids);
                break :blk m.runLocal(segs[0..nseg], ids);
            },
            .advance => blk: {
                m.state.advance(try r.one(), try r.one(), (try r.one()) != 0, try r.one());
                break :blk {};
            },
            .window_pos => blk: {
                const slot = try r.one();
                const start = try r.one();
                const verified = try r.one();
                const kept = try r.one();
                m.state.streams[slot].pos = start;
                m.state.advance(slot, verified, false, kept);
                break :blk {};
            },
            .snap_save => blk: {
                const snap_id = try r.one();
                const slot = try r.one();
                const at = try r.one();
                const saved = try snapshot.savePeer(m, slot, at);
                errdefer saved.deinit(m.a);
                if (m.peer_snaps.fetchRemove(snap_id)) |old| old.value.deinit(m.a);
                try m.peer_snaps.put(m.a, snap_id, saved);
                break :blk {};
            },
            .snap_restore => blk: {
                const snap_id = try r.one();
                const slot = try r.one();
                const at = try r.one();
                const saved = m.peer_snaps.get(snap_id) orelse return error.KimiSnapshotPrefix;
                break :blk snapshot.restorePeer(m, slot, saved, at);
            },
            .snap_drop => blk: {
                const snap_id = try r.one();
                if (m.peer_snaps.fetchRemove(snap_id)) |kv| kv.value.deinit(m.a);
                break :blk {};
            },
        };
        outcome catch |err| {
            if (err == error.PairLinkFailed or err == error.PairPeerSilent or err == error.PairPeerDown or err == error.KimiGpuFailed)
                return err;
            std.log.warn("kimi_k3 rank 1: {s} failed as on rank 0: {s}", .{ @tagName(kind), @errorName(err) });
        };
    }
}
