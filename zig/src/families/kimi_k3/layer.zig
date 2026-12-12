//! One decoder layer on a round: attention residual + norm, KDA or MLA (+DSA), attention residual + norm, dense or MoE.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const Pair = core.pair.Pair;
const Config = @import("config.zig").Config;
const kernels = @import("kernels.zig");
const weights = @import("weights.zig");
const Scratch = @import("round.zig").Scratch;
const State = @import("state.zig").State;
const experts_mod = @import("experts.zig");
const parallel = @import("parallel.zig");
const exlr8_model = @import("exlr8_model.zig");
const store = @import("store.zig");
const Ref = kernels.Ref;

pub const Ctx = struct {
    k: *const kernels.Kernels,
    c: *const Config,
    sc: *Scratch,
    st: *const State,
    experts: experts_mod.Experts,
    pair: ?*Pair = null,
    plan: parallel.Plan = .{},
    exlr8_rt: ?*exlr8_model.Exlr8Runtime = null,
    exlr8_layers: []const exlr8_model.Exlr8MoeLayer = &.{},
    only_last_logits: bool = false,

    pub fn isSolo(x: Ctx) bool {
        return x.pair == null or x.pair.?.solo;
    }
};

fn toKRef(r: core.pair.Ref) Ref {
    return .{ .buf = r.buf, .off = r.off };
}

fn toPRef(r: Ref) core.pair.Ref {
    return .{ .buf = r.buf, .off = r.off };
}

fn rows(x: Ctx, e: mtl.ComputeEncoder, in: Ref, w: anytype, out: Ref, K: u32, N: u32, x_stride: u32, y_stride: u32) void {
    const a: kernels.RowsArgs = .{ .K = K, .N = N, .rows = x.sc.rows, .x_stride = x_stride, .y_stride = y_stride };
    if (x.exlr8_rt != null and x.sc.rows >= 32) {
        x.k.rowsNax(e, in, w.ref, out, x.sc.ref("part"), false, a);
    } else {
        x.k.rows(e, in, w.ref, out, x.sc.ref("part"), false, a);
    }
}

fn rowsAllReduce(x: Ctx, e: *mtl.ComputeEncoder, in: Ref, w: anytype, out: Ref, K: u32, N: u32, x_stride: u32, y_stride: u32) void {
    if (x.isSolo()) {
        rows(x, e.*, in, w, out, K, N, x_stride, y_stride);
        return;
    }
    const p = x.pair.?;
    const a: kernels.RowsArgs = .{ .K = K, .N = N, .rows = x.sc.rows, .x_stride = x_stride, .y_stride = N };
    if (x.exlr8_rt != null and x.sc.rows >= 32) {
        x.k.rowsNax(e.*, in, w.ref, toKRef(p.part()), x.sc.ref("part"), false, a);
    } else {
        x.k.rows(e.*, in, w.ref, toKRef(p.part()), x.sc.ref("part"), false, a);
    }
    p.sumBf16Wire(e, toPRef(out), x.sc.rows, N, y_stride);
}

/// The residual step before attention (`pre`) or before the MLP, ending in that sublayer's normed input (xin).
pub fn residual(x: Ctx, e: mtl.ComputeEncoder, i: u32, w: *const weights.Layer, pre: bool) void {
    const c = x.c;
    const boundary = i % c.block == 0;
    var flags: u32 = kernels.res_delta | kernels.res_prefix;
    if (pre and i == 0) flags = kernels.res_prefix;
    if (pre and boundary) flags |= kernels.res_append;
    if (!pre and boundary) flags = kernels.res_delta;
    const blocks = if (pre) c.blocksBefore(i) else i / c.block + 1;
    const nw = if (pre) w.sa_res_norm else w.mlp_res_norm;
    const pw = if (pre) w.sa_res_proj else w.mlp_res_proj;
    x.k.resNorm(e, x.sc.ref("prefix"), x.sc.ref("delta"), x.sc.ref("blocks"), nw.ref, pw.ref, (if (pre) w.in_norm else w.post_norm).ref, x.sc.ref("xin"), .{ .D = c.hidden, .rows = x.sc.rows, .blocks = blocks, .flags = flags, .eps = c.eps });
}

pub fn kda(x: Ctx, e: *mtl.ComputeEncoder, i: u32, w: *const weights.Kda) void {
    const c = x.c;
    const H = c.hidden;
    const kh = x.plan.kdaHeads(c);
    const nh = kh.hi - kh.lo;
    const W = nh * c.kda_dim;
    const sc = x.sc;
    const xin = sc.ref("xin");
    for ([_]store.Tensor{ w.q, w.k, w.v }, 0..) |t, j| rows(x, e.*, xin, t, sc.ref("proj").at(j * W * 2), H, W, H, 3 * W);
    rows(x, e.*, xin, w.fa, sc.ref("fa"), H, c.kda_dim, H, c.kda_dim);
    rows(x, e.*, sc.ref("fa"), w.fb, sc.ref("f"), c.kda_dim, W, c.kda_dim, W);
    rows(x, e.*, xin, w.b, sc.ref("braw"), H, nh, H, nh);
    rows(x, e.*, xin, w.g, sc.ref("g2"), H, W, H, W);
    const kw = kernels.KdaWeights{ .conv_q = kernels.addr(w.conv_q.ref), .conv_k = kernels.addr(w.conv_k.ref), .conv_v = kernels.addr(w.conv_v.ref), .A_log = kernels.addr(w.A_log.ref), .dt_bias = kernels.addr(w.dt_bias.ref), .o_norm = kernels.addr(w.o_norm.ref) };
    const ka = kernels.KdaArgs{ .heads = nh, .head0 = kh.lo, .proj_stride = 3 * W, .gate_stride = W, .out_stride = W, .log_rows = x.st.limits.log_rows, .lower_bound = c.lower_bound, .eps = c.eps };
    const seg0 = sc.kseg.slice(kernels.KdaSeg, 1)[0];
    if (sc.nseg == 1 and sc.rows >= 32 and seg0.kept == 0 and (seg0.flags & kernels.seg_commit) != 0) {
        x.k.kdaRoundFast(e.*, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.ref("qlat"), sc.ref("olat"), sc.rows, x.st.kdaState(i), kw, ka);
    } else {
        x.k.kdaRound(e.*, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.nseg, x.st.kdaState(i), kw, ka);
    }
    rowsAllReduce(x, e, sc.ref("y"), w.o, sc.ref("delta"), W, H, W, H);
}

pub fn mlaArgs(x: Ctx, i: u32, kvb_rows: u32) kernels.MlaArgs {
    const c = x.c;
    const mh = x.plan.mlaHeads(c);
    const nh = mh.hi - mh.lo;
    const head0: u32 = if (kvb_rows == nh * (c.nope + c.v_dim)) 0 else mh.lo;
    return .{
        .cache = x.st.mlaCache(i),
        .slot_keys = x.st.limits.max_ctx,
        .heads = nh,
        .head0 = head0,
        .rows = x.sc.rows,
        .q_stride = nh * c.qHead(),
        .kv_stride = c.kv_lora + c.rope,
        .gate_stride = nh * c.v_dim,
        .out_stride = nh * c.v_dim,
        .eps = c.eps,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.qHead()))),
    };
}

pub fn mla(x: Ctx, e: *mtl.ComputeEncoder, i: u32, w: *const weights.Mla) void {
    const c = x.c;
    const H = c.hidden;
    const sc = x.sc;
    const xin = sc.ref("xin");
    const a = mlaArgs(x, i, w.kvb.shape[0]);
    const qw = a.heads * c.qHead();
    const ow = a.heads * c.v_dim;
    rows(x, e.*, xin, w.qa, sc.ref("qa"), H, c.q_lora, H, c.q_lora);
    x.k.rmsNorm(e.*, sc.ref("qa"), w.qa_norm.ref, sc.ref("qan"), sc.rows, .{ .D = c.q_lora, .x_stride = c.q_lora, .y_stride = c.q_lora, .eps = c.eps });
    rows(x, e.*, sc.ref("qan"), w.qb, sc.ref("q"), c.q_lora, qw, c.q_lora, qw);
    rows(x, e.*, xin, w.kva, sc.ref("kv"), H, c.kv_lora + c.rope, H, c.kv_lora + c.rope);
    x.k.mlaCache(e.*, sc.ref("kv"), w.kva_norm.ref, sc.ref("mrows"), a);
    x.k.mlaQlat(e.*, sc.ref("q"), w.kvb.ref, sc.ref("qlat"), a);

    var sparse = false;
    if (w.indexer) |*idx| {
        const d = c.dsa.?;
        rows(x, e.*, xin, idx.k, sc.ref("dk"), H, d.dim, H, d.dim);
        const da = kernels.DsaArgs{
            .cache = x.st.dsaCache(i),
            .rows = sc.rows,
            .slot_keys = x.st.limits.max_ctx,
            .topk = d.topk,
            .score_stride = sc.score_stride,
            .eps = c.eps,
            .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d.dim))),
            .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d.heads))),
        };
        x.k.dsaKey(e.*, sc.ref("dk"), idx.norm.ref, idx.bias.ref, sc.ref("mrows"), da);
        var max_n: u32 = 0;
        for (sc.mrows.slice(kernels.MlaRow, sc.rows)) |r| max_n = @max(max_n, r.pos + 1);
        if (max_n > d.topk) {
            sparse = true;
            rows(x, e.*, sc.ref("qan"), idx.q, sc.ref("dq"), c.q_lora, d.heads * d.dim, c.q_lora, d.heads * d.dim);
            rows(x, e.*, xin, idx.weights, sc.ref("dw"), H, d.heads, H, d.heads);
            x.k.dsaScores(e.*, sc.ref("dq"), sc.ref("dw"), sc.ref("mrows"), sc.ref("dsa_scores"), max_n, da);
            x.k.dsaTopk(e.*, sc.ref("dsa_scores"), sc.ref("mrows"), sc.ref("dsa_lists"), sc.ref("dsa_nkeys"), da);
            x.k.mlaAttendSparse(e.*, sc.ref("q"), sc.ref("qlat"), sc.ref("mrows"), sc.ref("dsa_lists"), sc.ref("dsa_nkeys"), sc.ref("partial"), a, d.topk);
            x.k.mlaMergeSparse(e.*, sc.ref("partial"), sc.ref("dsa_nkeys"), sc.ref("olat"), a);
        }
    }
    if (!sparse) {
        x.k.mlaAttend(e.*, sc.ref("q"), sc.ref("qlat"), sc.ref("mrows"), sc.ref("partial"), a);
        x.k.mlaMerge(e.*, sc.ref("partial"), sc.ref("mrows"), sc.ref("olat"), a);
    }

    rows(x, e.*, xin, w.g, sc.ref("g2"), H, ow, H, ow);
    x.k.mlaUv(e.*, sc.ref("olat"), w.kvb.ref, sc.ref("g2"), sc.ref("y"), a);
    rowsAllReduce(x, e, sc.ref("y"), w.o, sc.ref("delta"), ow, H, ow, H);
}

pub fn dense(x: Ctx, e: *mtl.ComputeEncoder, w: *const weights.Dense) void {
    const c = x.c;
    const sc = x.sc;
    const dc = x.plan.denseCols(c);
    const dn = dc.hi - dc.lo;
    const ga: kernels.RowsArgs = .{ .K = c.hidden, .N = dn, .rows = sc.rows, .x_stride = c.hidden, .y_stride = dn, .beta = c.situ_beta, .lin = c.situ_linear };
    if (x.exlr8_rt != null and sc.rows >= 32) {
        x.k.gluNax(e.*, sc.ref("xin"), w.gate.ref, w.up.ref, sc.ref("dact"), sc.ref("part"), ga);
    } else {
        x.k.glu(e.*, sc.ref("xin"), w.gate.ref, w.up.ref, sc.ref("dact"), sc.ref("part"), ga);
    }
    rowsAllReduce(x, e, sc.ref("dact"), w.down, sc.ref("delta"), dn, c.hidden, dn, c.hidden);
}

/// Latent MoE: router, routed experts (EXLR8 k1p5 or MXFP4), norm + up-projection, shared GLU (EXLR8 k2 or BF16).
pub fn moe(x: Ctx, e: *mtl.ComputeEncoder, w: *const weights.Moe) !void {
    const c = x.c;
    const H = c.hidden;
    const sc = x.sc;
    const xin = sc.ref("xin");
    const ra: kernels.RowsArgs = .{ .K = H, .N = c.experts, .rows = sc.rows, .x_stride = H, .y_stride = c.experts };
    if (x.exlr8_rt != null and sc.rows >= 32) {
        x.k.rowsNax(e.*, xin, w.router.ref, sc.ref("rlogits"), sc.ref("part"), true, ra);
    } else {
        x.k.rows(e.*, xin, w.router.ref, sc.ref("rlogits"), sc.ref("part"), true, ra);
    }
    x.k.routeTopk(e.*, sc.ref("rlogits"), w.bias.ref, sc.ref("tids"), sc.ref("tw"), sc.rows, .{ .experts = c.experts, .topk = c.topk });
    rows(x, e.*, xin, w.down, sc.ref("lat"), H, c.latent, H, c.latent);

    if (w.exlr8_layer) |ex_idx| {
        const rt = x.exlr8_rt orelse return error.MissingExlr8Runtime;
        const lx = &x.exlr8_layers[ex_idx];
        try exlr8_model.runMoe(rt, lx, x.k, c, x.pair, e, sc, w);
        return;
    }

    try x.experts.run(e.*, w.table, sc);
    if (!x.isSolo()) x.pair.?.sumBf16(e, toPRef(sc.ref("ysum")), sc.rows, c.latent, c.latent);
    x.k.rmsNorm(e.*, sc.ref("ysum"), w.norm.ref, sc.ref("ynorm"), sc.rows, .{ .D = c.latent, .x_stride = c.latent, .y_stride = c.latent, .eps = c.eps });
    rows(x, e.*, sc.ref("ynorm"), w.up, sc.ref("up"), c.latent, H, c.latent, H);
    const scols = x.plan.sharedCols(c);
    const sn = scols.hi - scols.lo;
    x.k.glu(e.*, xin, w.sh_gate.ref, w.sh_up.ref, sc.ref("sact"), sc.ref("part"), .{ .K = H, .N = sn, .rows = sc.rows, .x_stride = H, .y_stride = sn, .beta = c.situ_beta, .lin = c.situ_linear });
    rowsAllReduce(x, e, sc.ref("sact"), w.sh_down, sc.ref("sh"), sn, H, sn, H);
    x.k.add(e.*, sc.ref("up"), sc.ref("sh"), sc.ref("delta"), sc.rows * H);
}

/// Layer i on the round: prefix, blocks and delta in the scratch carry the residual stream between layers.
pub fn encode(x: Ctx, e: *mtl.ComputeEncoder, i: u32, w: *const weights.Layer) !void {
    if (x.c.dsa != null) for (x.sc.mrows.slice(kernels.MlaRow, x.sc.rows)) |r| try x.c.checkEnd(r.pos, 1);
    residual(x, e.*, i, w, true);
    switch (w.attn) {
        .kda => |*a| kda(x, e, i, a),
        .mla => |*a| mla(x, e, i, a),
    }
    residual(x, e.*, i, w, false);
    switch (w.mlp) {
        .dense => |*d| dense(x, e, d),
        .moe => |*m| try moe(x, e, m),
    }
}

/// After the last layer: the output attention residual, final norm, and LM head bf16 logits (all-gathered on TP=2).
pub fn head(x: Ctx, e: *mtl.ComputeEncoder, h: *const weights.Head, layers: u32) void {
    const c = x.c;
    const sc = x.sc;
    x.k.resNorm(e.*, sc.ref("prefix"), sc.ref("delta"), sc.ref("blocks"), h.res_norm.ref, h.res_proj.ref, h.norm.ref, sc.ref("xin"), .{ .D = c.hidden, .rows = sc.rows, .blocks = (layers - 1) / c.block + 1, .flags = kernels.res_delta | kernels.res_prefix, .eps = c.eps });
    const vp = x.plan.vocab(c);
    const vn = vp.hi - vp.lo;
    const r0: u32 = if (x.only_last_logits and sc.rows > 1) sc.rows - 1 else 0;
    const rn: u32 = sc.rows - r0;
    const xin_ref = sc.ref("xin").at(@as(usize, r0) * c.hidden * 2);
    const logits_ref = sc.ref("logits").at(@as(usize, r0) * c.vocab * 2);
    if (x.isSolo()) {
        const ha: kernels.RowsArgs = .{ .K = c.hidden, .N = vn, .rows = rn, .x_stride = c.hidden, .y_stride = c.vocab };
        if (x.exlr8_rt != null and rn >= 32) {
            x.k.rowsNax(e.*, xin_ref, h.lm_head.ref, logits_ref, sc.ref("part"), false, ha);
        } else {
            x.k.rows(e.*, xin_ref, h.lm_head.ref, logits_ref, sc.ref("part"), false, ha);
        }
    } else {
        const p = x.pair.?;
        const ha: kernels.RowsArgs = .{ .K = c.hidden, .N = vn, .rows = rn, .x_stride = c.hidden, .y_stride = vn };
        if (x.exlr8_rt != null and rn >= 32) {
            x.k.rowsNax(e.*, xin_ref, h.lm_head.ref, toKRef(p.part()), sc.ref("part"), false, ha);
        } else {
            x.k.rows(e.*, xin_ref, h.lm_head.ref, toKRef(p.part()), sc.ref("part"), false, ha);
        }
        p.gatherBf16(e, toPRef(logits_ref), rn, vn, c.vocab);
    }
}

test {
    std.testing.refAllDecls(@This());
}
