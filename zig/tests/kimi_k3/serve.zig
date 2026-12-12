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

fn timeGpu(queue: mtl.Queue, reps: usize, ctx: anytype, comptime body: anytype) !f64 {
    {
        const wcb = queue.commandBuffer();
        var wenc = wcb.compute(.serial);
        try body(ctx, &wenc);
        wenc.end();
        wcb.commit();
        wcb.wait();
        if (wcb.failure() != null) return error.GpuFailed;
    }
    const t0 = mtl.clock.seconds();
    for (0..reps) |_| {
        const cb = queue.commandBuffer();
        var enc = cb.compute(.serial);
        try body(ctx, &enc);
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GpuFailed;
    }
    return ((mtl.clock.seconds() - t0) * 1000.0) / @as(f64, @floatFromInt(reps));
}

fn benchExlr8(a: A, io: std.Io, gpu: *Gpu, dir: []const u8) !void {
    const t_load0 = mtl.clock.seconds();
    var c: k3.config.Config = .{};
    c.layers = 4;
    c.dsa = .{ .heads = 32, .dim = 128, .topk = 2048 };
    c.full_attn = .empty;
    c.full_attn.set(3);
    const plan: k3.parallel.Plan = .{ .tp = 2, .rank = 0, .ep = 2, .ep_rank = 0 };
    var g = try k3.graph.Graph.loadExlr8(a, io, gpu.device, gpu.queue, &gpu.k, c, plan, dir, k3.backend.exlr8_gpu_rows);
    defer g.deinit();
    const max_ctx: u32 = 36864;
    const m = try M.init(a, &g, gpu.device, gpu.queue, &gpu.k, 1, max_ctx, &.{});
    defer m.deinit();
    std.debug.print("BENCH_EXLR8_LOADED dir={s} load_s={d:.2} alloc_gib={d:.2}\n", .{
        dir,
        mtl.clock.seconds() - t_load0,
        @as(f64, @floatFromInt(gpu.device.allocated())) / (1024.0 * 1024.0 * 1024.0),
    });

    // Seed MLA & DSA caches at layer 3 with non-zero bf16 values across max_ctx so sparse/dense reads realistic data.
    {
        const cb = gpu.queue.commandBuffer();
        const e = cb.compute(.serial);
        const mla_buf = m.state.mla[3].?;
        gpu.k.fill(e, .{ .buf = mla_buf }, .bf16, .{ .seed = 0x12345678, .count = @intCast(mla_buf.length() / 2), .kind = k3.kernels.fill_w, .e0 = 8 });
        if (m.state.dsa[3]) |dsa_buf| {
            gpu.k.fill(e, .{ .buf = dsa_buf }, .bf16, .{ .seed = 0x87654321, .count = @intCast(dsa_buf.length() / 2), .kind = k3.kernels.fill_w, .e0 = 8 });
        }
        e.end();
        cb.commit();
        cb.wait();
    }

    var tok_buf = try a.alloc(u32, 1024);
    defer a.free(tok_buf);
    for (tok_buf, 0..) |*t, idx| t.* = @intCast((idx * 131 + 17) % g.c.vocab);

    const Case = struct { label: []const u8, rows: u32, pos: u32, commit: bool, only_last: bool, reps: usize };
    const cases = [_]Case{
        .{ .label = "decode_r1_ctx256", .rows = 1, .pos = 256, .commit = false, .only_last = false, .reps = 6 },
        .{ .label = "verify_r4_ctx256", .rows = 4, .pos = 256, .commit = false, .only_last = false, .reps = 6 },
        .{ .label = "verify_r8_ctx256", .rows = 8, .pos = 256, .commit = false, .only_last = false, .reps = 6 },
        .{ .label = "verify_r8_ctx35k", .rows = 8, .pos = 35381, .commit = false, .only_last = false, .reps = 6 },
        .{ .label = "prefill_r1024_ctx2k", .rows = 1024, .pos = 1024, .commit = true, .only_last = true, .reps = 2 },
        .{ .label = "prefill_r1024_ctx35k", .rows = 1024, .pos = 34365, .commit = true, .only_last = true, .reps = 2 },
    };

    for (cases) |cs| {
        m.state.streams[0] = .{ .pos = cs.pos, .kept = 0 };
        try m.scratch.load(&m.state, &.{.{ .slot = 0, .rows = cs.rows, .commit = cs.commit }}, tok_buf[0..cs.rows]);
        const x: k3.layer.Ctx = .{
            .k = &gpu.k,
            .c = &g.c,
            .sc = &m.scratch,
            .st = &m.state,
            .experts = undefined,
            .pair = null,
            .plan = plan,
            .exlr8_rt = if (g.exlr8_rt) |*rt| rt else null,
            .exlr8_layers = g.exlr8_layers.items,
            .only_last_logits = cs.only_last,
        };

        // Prime realistic hidden states & router assignments from real embeddings + layer 0 + layer 1 pre-MoE.
        {
            const cb = gpu.queue.commandBuffer();
            var enc = cb.compute(.serial);
            x.k.embedRows(enc, x.sc.ref("ids"), g.head.embed.ref, x.sc.ref("prefix"), x.sc.rows, g.c.hidden);
            try k3.layer.encode(x, &enc, 0, &g.layers[0]);
            k3.layer.residual(x, enc, 1, &g.layers[1], true);
            k3.layer.kda(x, &enc, 1, &g.layers[1].attn.kda);
            k3.layer.residual(x, enc, 1, &g.layers[1], false);
            const mw = &g.layers[1].mlp.moe;
            x.k.rows(enc, x.sc.ref("xin"), mw.router.ref, x.sc.ref("rlogits"), x.sc.ref("part"), true, .{ .K = g.c.hidden, .N = g.c.experts, .rows = x.sc.rows, .x_stride = g.c.hidden, .y_stride = g.c.experts });
            x.k.routeTopk(enc, x.sc.ref("rlogits"), mw.bias.ref, x.sc.ref("tids"), x.sc.ref("tw"), x.sc.rows, .{ .experts = g.c.experts, .topk = g.c.topk });
            x.k.rows(enc, x.sc.ref("xin"), mw.down.ref, x.sc.ref("lat"), x.sc.ref("part"), false, .{ .K = g.c.hidden, .N = g.c.latent, .rows = x.sc.rows, .x_stride = g.c.hidden, .y_stride = g.c.latent });
            enc.end();
            cb.commit();
            cb.wait();
        }

        const res_ms = (try timeGpu(gpu.queue, cs.reps, .{ .x = x, .l = &g.layers[1] }, struct {
            fn run(c_in: anytype, enc: *mtl.ComputeEncoder) !void {
                for (0..4) |_| k3.layer.residual(c_in.x, enc.*, 1, c_in.l, false);
            }
        }.run)) / 4.0;

        const kda_total_ms = try timeGpu(gpu.queue, cs.reps, .{ .x = x, .w = &g.layers[1].attn.kda }, struct {
            fn run(c_in: anytype, enc: *mtl.ComputeEncoder) !void {
                k3.layer.kda(c_in.x, enc, 1, c_in.w);
            }
        }.run);

        const kda_rec_ms = try timeGpu(gpu.queue, cs.reps, .{ .x = x, .w = &g.layers[1].attn.kda }, struct {
            fn run(c_in: anytype, enc: *mtl.ComputeEncoder) !void {
                const cfg = c_in.x.c;
                const kh = c_in.x.plan.kdaHeads(cfg);
                const nh = kh.hi - kh.lo;
                const W = nh * cfg.kda_dim;
                const kw = k3.kernels.KdaWeights{
                    .conv_q = k3.kernels.addr(c_in.w.conv_q.ref),
                    .conv_k = k3.kernels.addr(c_in.w.conv_k.ref),
                    .conv_v = k3.kernels.addr(c_in.w.conv_v.ref),
                    .A_log = k3.kernels.addr(c_in.w.A_log.ref),
                    .dt_bias = k3.kernels.addr(c_in.w.dt_bias.ref),
                    .o_norm = k3.kernels.addr(c_in.w.o_norm.ref),
                };
                const ka = k3.kernels.KdaArgs{ .heads = nh, .head0 = kh.lo, .proj_stride = 3 * W, .gate_stride = W, .out_stride = W, .log_rows = c_in.x.st.limits.log_rows, .lower_bound = cfg.lower_bound, .eps = cfg.eps };
                const seg0 = c_in.x.sc.kseg.slice(k3.kernels.KdaSeg, 1)[0];
                if (c_in.x.sc.nseg == 1 and c_in.x.sc.rows >= 32 and seg0.kept == 0 and (seg0.flags & k3.kernels.seg_commit) != 0) {
                    c_in.x.k.kdaRoundFast(enc.*, c_in.x.sc.ref("proj"), c_in.x.sc.ref("f"), c_in.x.sc.ref("braw"), c_in.x.sc.ref("g2"), c_in.x.sc.ref("y"), c_in.x.sc.ref("kseg"), c_in.x.sc.ref("qlat"), c_in.x.sc.ref("olat"), c_in.x.sc.rows, c_in.x.st.kdaState(1), kw, ka);
                } else {
                    c_in.x.k.kdaRound(enc.*, c_in.x.sc.ref("proj"), c_in.x.sc.ref("f"), c_in.x.sc.ref("braw"), c_in.x.sc.ref("g2"), c_in.x.sc.ref("y"), c_in.x.sc.ref("kseg"), c_in.x.sc.nseg, c_in.x.st.kdaState(1), kw, ka);
                }
            }
        }.run);

        const mla_total_ms = try timeGpu(gpu.queue, cs.reps, .{ .x = x, .w = &g.layers[3].attn.mla }, struct {
            fn run(c_in: anytype, enc: *mtl.ComputeEncoder) !void {
                k3.layer.mla(c_in.x, enc, 3, c_in.w);
            }
        }.run);

        const mla_qlat_uv_ms = try timeGpu(gpu.queue, cs.reps, .{ .x = x, .w = &g.layers[3].attn.mla }, struct {
            fn run(c_in: anytype, enc: *mtl.ComputeEncoder) !void {
                const ma = k3.layer.mlaArgs(c_in.x, 3, c_in.w.kvb.shape[0]);
                c_in.x.k.mlaCache(enc.*, c_in.x.sc.ref("kv"), c_in.w.kva_norm.ref, c_in.x.sc.ref("mrows"), ma);
                c_in.x.k.mlaQlat(enc.*, c_in.x.sc.ref("q"), c_in.w.kvb.ref, c_in.x.sc.ref("qlat"), ma);
                c_in.x.k.mlaUv(enc.*, c_in.x.sc.ref("olat"), c_in.w.kvb.ref, c_in.x.sc.ref("g2"), c_in.x.sc.ref("y"), ma);
            }
        }.run);

        const mla_dsa_att_ms = try timeGpu(gpu.queue, cs.reps, .{ .x = x, .w = &g.layers[3].attn.mla }, struct {
            fn run(c_in: anytype, enc: *mtl.ComputeEncoder) !void {
                const cfg = c_in.x.c;
                const sc = c_in.x.sc;
                const ma = k3.layer.mlaArgs(c_in.x, 3, c_in.w.kvb.shape[0]);
                const d = cfg.dsa.?;
                const idx = &c_in.w.indexer.?;
                const da = k3.kernels.DsaArgs{
                    .cache = c_in.x.st.dsaCache(3),
                    .rows = sc.rows,
                    .slot_keys = c_in.x.st.limits.max_ctx,
                    .topk = d.topk,
                    .score_stride = sc.score_stride,
                    .eps = cfg.eps,
                    .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d.dim))),
                    .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d.heads))),
                };
                c_in.x.k.dsaKey(enc.*, sc.ref("dk"), idx.norm.ref, idx.bias.ref, sc.ref("mrows"), da);
                var max_n: u32 = 0;
                for (sc.mrows.slice(k3.kernels.MlaRow, sc.rows)) |r| max_n = @max(max_n, r.pos + 1);
                if (max_n > d.topk) {
                    c_in.x.k.dsaScores(enc.*, sc.ref("dq"), sc.ref("dw"), sc.ref("mrows"), sc.ref("dsa_scores"), max_n, da);
                    c_in.x.k.dsaTopk(enc.*, sc.ref("dsa_scores"), sc.ref("mrows"), sc.ref("dsa_lists"), sc.ref("dsa_nkeys"), da);
                    c_in.x.k.mlaAttendSparse(enc.*, sc.ref("q"), sc.ref("qlat"), sc.ref("mrows"), sc.ref("dsa_lists"), sc.ref("dsa_nkeys"), sc.ref("partial"), ma, d.topk);
                    c_in.x.k.mlaMergeSparse(enc.*, sc.ref("partial"), sc.ref("dsa_nkeys"), sc.ref("olat"), ma);
                } else {
                    c_in.x.k.mlaAttend(enc.*, sc.ref("q"), sc.ref("qlat"), sc.ref("mrows"), sc.ref("partial"), ma);
                    c_in.x.k.mlaMerge(enc.*, sc.ref("partial"), sc.ref("mrows"), sc.ref("olat"), ma);
                }
            }
        }.run);

        const dense_mlp_ms = try timeGpu(gpu.queue, cs.reps, .{ .x = x, .w = &g.layers[0].mlp.dense }, struct {
            fn run(c_in: anytype, enc: *mtl.ComputeEncoder) !void {
                k3.layer.dense(c_in.x, enc, c_in.w);
            }
        }.run);

        // Re-prime router & lat for layer 1 MoE breakdown
        {
            const cb = gpu.queue.commandBuffer();
            const enc = cb.compute(.serial);
            k3.layer.residual(x, enc, 1, &g.layers[1], false);
            const mw = &g.layers[1].mlp.moe;
            x.k.rows(enc, x.sc.ref("xin"), mw.router.ref, x.sc.ref("rlogits"), x.sc.ref("part"), true, .{ .K = g.c.hidden, .N = g.c.experts, .rows = x.sc.rows, .x_stride = g.c.hidden, .y_stride = g.c.experts });
            x.k.routeTopk(enc, x.sc.ref("rlogits"), mw.bias.ref, x.sc.ref("tids"), x.sc.ref("tw"), x.sc.rows, .{ .experts = g.c.experts, .topk = g.c.topk });
            x.k.rows(enc, x.sc.ref("xin"), mw.down.ref, x.sc.ref("lat"), x.sc.ref("part"), false, .{ .K = g.c.hidden, .N = g.c.latent, .rows = x.sc.rows, .x_stride = g.c.hidden, .y_stride = g.c.latent });
            enc.end();
            cb.commit();
            cb.wait();
        }

        const moe_routed_ms = try timeGpu(gpu.queue, cs.reps, .{ .x = x }, struct {
            fn run(c_in: anytype, enc: *mtl.ComputeEncoder) !void {
                try k3.exlr8_model.runRouted(c_in.x.exlr8_rt.?, &c_in.x.exlr8_layers[0], c_in.x.k, c_in.x.c, null, enc, c_in.x.sc);
            }
        }.run);

        const moe_shared_ms = try timeGpu(gpu.queue, cs.reps, .{ .x = x }, struct {
            fn run(c_in: anytype, enc: *mtl.ComputeEncoder) !void {
                try k3.exlr8_model.runShared(c_in.x.exlr8_rt.?, &c_in.x.exlr8_layers[0], c_in.x.k, c_in.x.c, null, enc, c_in.x.sc);
            }
        }.run);

        const moe_total_ms = try timeGpu(gpu.queue, cs.reps, .{ .x = x, .w = &g.layers[1].mlp.moe }, struct {
            fn run(c_in: anytype, enc: *mtl.ComputeEncoder) !void {
                try k3.layer.moe(c_in.x, enc, c_in.w);
            }
        }.run);

        const head_ms = try timeGpu(gpu.queue, cs.reps, .{ .x = x, .h = &g.head }, struct {
            fn run(c_in: anytype, enc: *mtl.ComputeEncoder) !void {
                k3.layer.head(c_in.x, enc, c_in.h, 4);
            }
        }.run);

        const kda_proj_ms = @max(0.0, kda_total_ms - kda_rec_ms);
        const mla_proj_ms = @max(0.0, mla_total_ms - mla_qlat_uv_ms - mla_dsa_att_ms);
        const moe_dense_ms = @max(0.0, moe_total_ms - moe_routed_ms - moe_shared_ms);

        const ex_res = 186.0 * res_ms;
        const ex_kda_proj = 69.0 * kda_proj_ms;
        const ex_kda_rec = 69.0 * kda_rec_ms;
        const ex_mla_proj = 24.0 * mla_proj_ms;
        const ex_mla_qlat_uv = 24.0 * mla_qlat_uv_ms;
        const ex_mla_dsa_att = 24.0 * mla_dsa_att_ms;
        const ex_dense_mlp = 1.0 * dense_mlp_ms;
        const ex_moe_dense = 92.0 * moe_dense_ms;
        const ex_moe_routed = 92.0 * moe_routed_ms;
        const ex_moe_shared = 92.0 * moe_shared_ms;
        const ex_total = ex_res + 69.0 * kda_total_ms + 24.0 * mla_total_ms + ex_dense_mlp + 92.0 * moe_total_ms + head_ms;

        std.debug.print(
            "BENCH_93L [{s}] TOTAL={d:.1}ms | MoE_routed={d:.1} MoE_shared={d:.1} MoE_dense={d:.1} | KDA_proj={d:.1} KDA_rec={d:.1} | MLA_proj={d:.1} MLA_qlat_uv={d:.1} MLA_dsa_att={d:.1} | resNorm={d:.1} dense0={d:.1} head={d:.1}\n",
            .{
                cs.label,
                ex_total,
                ex_moe_routed,
                ex_moe_shared,
                ex_moe_dense,
                ex_kda_proj,
                ex_kda_rec,
                ex_mla_proj,
                ex_mla_qlat_uv,
                ex_mla_dsa_att,
                ex_res,
                ex_dense_mlp,
                head_ms,
            },
        );
    }
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var gpu = try Gpu.init();
    defer gpu.deinit();
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    if (argv.len >= 3 and std.mem.eql(u8, argv[1], "--bench-exlr8")) {
        try benchExlr8(a, init.io, &gpu, argv[2]);
        return;
    }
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
        std.debug.print("PAIR_300_FAST_SEAMS PASS: 300+2 BF16-wire seams exact in {d:.2} ms (sum={d:.2}, two={d:.2}/{d:.2})\n", .{ seams_ms, first_f32, two_a_f32, two_b_f32 });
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
        try std.testing.expectEqual(@as(usize, 1048576 * 4), op_pipes.pmul1x_lut.length());
        const pmul_i16 = op_pipes.pmul1x_lut.slice(i16, 1048576 * 2);
        for ([_]usize{ 0, 1, 7, 1023, 65535, 524287, 1048575 }) |st_idx| {
            const q0 = pmul_i16[2 * st_idx];
            const q1 = pmul_i16[2 * st_idx + 1];
            try std.testing.expect(q0 >= -510 and q0 <= 510 and q1 >= -510 and q1 <= 510);
        }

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

        // Verify M5 NAX rowsNax (bf16 & f32) + gluNax parity vs scalar rowsBy/gluBy across odd/tail shapes (rows=37, K=128, N=32 & rows=64, K=256, N=160)
        for ([_]struct { rn: u32, K: u32, N: u32 }{ .{ .rn = 37, .K = 128, .N = 32 }, .{ .rn = 64, .K = 256, .N = 160 } }) |sh| {
            const x_b = try gpu.device.buffer(sh.rn * sh.K * 2, opts);
            defer x_b.deinit();
            const g_raw = try gpu.device.buffer(sh.N * sh.K * 2, opts);
            defer g_raw.deinit();
            const u_raw = try gpu.device.buffer(sh.N * sh.K * 2, opts);
            defer u_raw.deinit();
            const g_int = try gpu.device.buffer(sh.N * sh.K * 2, opts);
            defer g_int.deinit();
            const u_int = try gpu.device.buffer(sh.N * sh.K * 2, opts);
            defer u_int.deinit();
            const part_b = try gpu.device.buffer(k3.kernels.partFloats(sh.rn) * 4, opts);
            defer part_b.deinit();
            const y_ref_f32 = try gpu.device.buffer(sh.rn * sh.N * 4, opts);
            defer y_ref_f32.deinit();
            const y_nax_f32 = try gpu.device.buffer(sh.rn * sh.N * 4, opts);
            defer y_nax_f32.deinit();
            const y_ref_bf = try gpu.device.buffer(sh.rn * sh.N * 2, opts);
            defer y_ref_bf.deinit();
            const y_nax_bf = try gpu.device.buffer(sh.rn * sh.N * 2, opts);
            defer y_nax_bf.deinit();
            const y_ref_glu = try gpu.device.buffer(sh.rn * sh.N * 2, opts);
            defer y_ref_glu.deinit();
            const y_nax_glu = try gpu.device.buffer(sh.rn * sh.N * 2, opts);
            defer y_nax_glu.deinit();

            const cb_nx = gpu.queue.commandBuffer();
            const enc_nx = cb_nx.compute(.serial);
            gpu.k.fill(enc_nx, .{ .buf = x_b }, .bf16, .{ .seed = 0x1111, .count = sh.rn * sh.K, .kind = k3.kernels.fill_w, .e0 = 6 });
            gpu.k.fill(enc_nx, .{ .buf = g_raw }, .bf16, .{ .seed = 0x2222, .count = sh.N * sh.K, .kind = k3.kernels.fill_w, .e0 = 6 });
            gpu.k.fill(enc_nx, .{ .buf = u_raw }, .bf16, .{ .seed = 0x3333, .count = sh.N * sh.K, .kind = k3.kernels.fill_w, .e0 = 6 });
            gpu.k.interleaved(enc_nx, .{ .buf = g_raw }, .{ .buf = g_int }, sh.N, sh.K);
            gpu.k.interleaved(enc_nx, .{ .buf = u_raw }, .{ .buf = u_int }, sh.N, sh.K);
            const ra_nx: k3.kernels.RowsArgs = .{ .K = sh.K, .N = sh.N, .rows = sh.rn, .x_stride = sh.K, .y_stride = sh.N, .beta = 4.0, .lin = 25.0 };
            gpu.k.rowsBy(enc_nx, .{ .buf = x_b }, .{ .buf = g_int }, .{ .buf = y_ref_f32 }, .{ .buf = part_b }, true, ra_nx, false);
            gpu.k.rowsNax(enc_nx, .{ .buf = x_b }, .{ .buf = g_int }, .{ .buf = y_nax_f32 }, .{ .buf = part_b }, true, ra_nx);
            gpu.k.rowsBy(enc_nx, .{ .buf = x_b }, .{ .buf = g_int }, .{ .buf = y_ref_bf }, .{ .buf = part_b }, false, ra_nx, false);
            gpu.k.rowsNax(enc_nx, .{ .buf = x_b }, .{ .buf = g_int }, .{ .buf = y_nax_bf }, .{ .buf = part_b }, false, ra_nx);
            gpu.k.gluBy(enc_nx, .{ .buf = x_b }, .{ .buf = g_int }, .{ .buf = u_int }, .{ .buf = y_ref_glu }, .{ .buf = part_b }, ra_nx, false);
            gpu.k.gluNax(enc_nx, .{ .buf = x_b }, .{ .buf = g_int }, .{ .buf = u_int }, .{ .buf = y_nax_glu }, .{ .buf = part_b }, ra_nx);
            enc_nx.end();
            cb_nx.commit();
            cb_nx.wait();
            if (cb_nx.failure() != null) return error.GpuFailed;

            const rf = y_ref_f32.slice(f32, sh.rn * sh.N);
            const nf = y_nax_f32.slice(f32, sh.rn * sh.N);
            for (rf, nf) |rv, nv| try std.testing.expectApproxEqAbs(rv, nv, 1e-2);
            const rb = y_ref_bf.slice(u16, sh.rn * sh.N);
            const nb = y_nax_bf.slice(u16, sh.rn * sh.N);
            for (rb, nb) |rv, nv| {
                const rfv: f32 = @bitCast(@as(u32, rv) << 16);
                const nfv: f32 = @bitCast(@as(u32, nv) << 16);
                try std.testing.expectApproxEqAbs(rfv, nfv, 2e-2);
            }
            const rg = y_ref_glu.slice(u16, sh.rn * sh.N);
            const ng = y_nax_glu.slice(u16, sh.rn * sh.N);
            for (rg, ng) |rv, nv| {
                const rgv: f32 = @bitCast(@as(u32, rv) << 16);
                const ngv: f32 = @bitCast(@as(u32, nv) << 16);
                try std.testing.expectApproxEqAbs(rgv, ngv, 5e-2);
            }
        }
        std.debug.print("K3_NAX_GEMM_GLU_PARITY PASS: M5 NAX rowsNax (bf16/f32) and gluNax match scalar across N=32/160, K=128/256, rows=37/64\n", .{});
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
