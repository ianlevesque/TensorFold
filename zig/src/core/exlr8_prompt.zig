//! EXLR8 prompt rows on the tensor units: trellis jobs (tiles decoded once for 32 rows) and dense matrices, bf16 rows.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const frags = @import("frags.zig");
const op = @import("exlr8_projection.zig");
const job = @import("exlr8_job.zig");
const dg = @import("exlr8_dense_gpu.zig");

/// The rows one job takes at most (its member list's length).
pub const job_rows = 32;

pub const Pipelines = struct {
    prompt: mtl.Pipeline,
    nax16: ?mtl.Pipeline,
    nax16_pair: ?mtl.Pipeline,
    nax: mtl.Pipeline,
    nax_pair: ?mtl.Pipeline,
    nax64: mtl.Pipeline,
    dense: mtl.Pipeline,
    pmcgx_lut: mtl.Buffer,
    pmul1x_lut: mtl.Buffer,

    fn library(gpa: std.mem.Allocator, device: mtl.Device, parts: []const []const u8) !mtl.Library {
        const joined = try std.mem.concat(gpa, u8, parts);
        defer gpa.free(joined);
        const text = try frags.source(device, gpa, joined);
        defer gpa.free(text);
        return mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
    }

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lt = try library(gpa, device, &.{ sources.core_exlr8_projection, sources.core_exlr8_prompt });
        defer lt.deinit();
        const ld = try library(gpa, device, &.{ sources.core_exlr8_dense, sources.core_exlr8_dense_prompt });
        defer ld.deinit();
        const p = try mtl.Pipeline.init(device, lt, "tf_exlr8_prompt", false);
        errdefer p.deinit();
        const nax16: ?mtl.Pipeline = mtl.Pipeline.init(device, lt, "tf_exlr8_prompt_nax16", false) catch null;
        errdefer if (nax16) |q| q.deinit();
        const nax16_pair: ?mtl.Pipeline = mtl.Pipeline.init(device, lt, "tf_exlr8_prompt_nax16_pair", false) catch null;
        errdefer if (nax16_pair) |q| q.deinit();
        const nax = try mtl.Pipeline.init(device, lt, "tf_exlr8_prompt_nax", false);
        errdefer nax.deinit();
        const nax_pair: ?mtl.Pipeline = mtl.Pipeline.init(device, lt, "tf_exlr8_prompt_nax_pair", false) catch null;
        errdefer if (nax_pair) |q| q.deinit();
        const nax64 = try mtl.Pipeline.init(device, lt, "tf_exlr8_prompt_nax64", false);
        errdefer nax64.deinit();
        const d = try mtl.Pipeline.init(device, ld, "tf_exlr8_dense_prompt", false);
        errdefer d.deinit();
        if (p.simdWidth() != 32 or p.maxThreads() < 256 or nax.simdWidth() != 32 or nax.maxThreads() < 256 or nax64.simdWidth() != 32 or nax64.maxThreads() < 256 or d.maxThreads() < 64)
            return error.UnsupportedExlr8Pipeline;
        const pmcgx_lut = try op.initPmcgxLut(device, lt);
        errdefer pmcgx_lut.deinit();
        const pmul1x_lut = try op.initPmul1xLut(device, lt);
        return .{ .prompt = p, .nax16 = nax16, .nax16_pair = nax16_pair, .nax = nax, .nax_pair = nax_pair, .nax64 = nax64, .dense = d, .pmcgx_lut = pmcgx_lut, .pmul1x_lut = pmul1x_lut };
    }

    pub fn deinit(p: *Pipelines) void {
        p.pmul1x_lut.deinit();
        p.pmcgx_lut.deinit();
        p.prompt.deinit();
        if (p.nax16) |q| q.deinit();
        if (p.nax16_pair) |q| q.deinit();
        p.nax.deinit();
        if (p.nax_pair) |q| q.deinit();
        p.nax64.deinit();
        p.dense.deinit();
    }
};

/// Row tiles a window of `rows` takes.
pub fn tiles(rows: usize) usize {
    return (rows + job_rows - 1) / job_rows;
}

fn bindPipe(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, x: op.Ref, t: op.Tables, y: op.Ref, rows: usize, x_stride: usize, y_stride: usize, y_f32: bool, members: ?op.Ref) void {
    e.setPipeline(pipe);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.weights, 0, 1);
    e.setBuffer(t.bases, 0, 2);
    e.setBuffer(t.halves, 0, 3);
    e.setBuffer(t.signs, 0, 4);
    e.setBuffer(t.jobs, t.jobs_off, 5);
    e.setValue(job.Rows{ .rows = @intCast(rows), .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(y_f32) }, 6);
    e.setBuffer(y.buf, y.off, 7);
    const m = members orelse op.Ref{ .buf = t.jobs };
    e.setBuffer(m.buf, m.off, 8);
}

fn bind(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: op.Tables, y: op.Ref, rows: usize, x_stride: usize, y_stride: usize, y_f32: bool, members: ?op.Ref) void {
    bindPipe(p.prompt, e, x, t, y, rows, x_stride, y_stride, y_f32, members);
}

/// `t.count` jobs over member rows (32 a job), or over the window's `rows` 32 at a time without members, x into y.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: op.Tables, y: op.Ref, rows: usize, x_stride: usize, y_stride: usize, y_f32: bool, members: ?op.Ref) !void {
    if (t.count == 0 or rows == 0 or t.jobs.length() < t.jobs_off + t.count * @sizeOf(job.Job)) return error.InvalidExlr8Jobs;
    bind(p, e, x, t, y, rows, x_stride, y_stride, y_f32, members);
    e.dispatchGroups(.{ .width = t.count, .height = if (members == null) tiles(rows) else 1 }, .{ .width = 256 });
}

/// `encode` on NAX Tensor Units (including EXLR8 v4 pmcgx E4M3 `0x10200u` and pmul1x-f16 `0x10700u`).
pub fn encodeNax(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: op.Tables, y: op.Ref, rows: usize, x_stride: usize, y_stride: usize, y_f32: bool, members: ?op.Ref) !void {
    if (t.count == 0 or rows == 0 or t.jobs.length() < t.jobs_off + t.count * @sizeOf(job.Job)) return error.InvalidExlr8Jobs;
    if (members == null and rows >= 48) {
        bindPipe(p.nax64, e, x, t, y, rows, x_stride, y_stride, y_f32, null);
        e.setBuffer(p.pmcgx_lut, 0, 9);
        e.setBuffer(p.pmul1x_lut, 0, 10);
        e.dispatchGroups(.{ .width = t.count, .height = (rows + 63) / 64 }, .{ .width = 256 });
        return;
    }
    if (members == null and rows <= 16) {
        if (p.nax16) |q16| {
            bindPipe(q16, e, x, t, y, rows, x_stride, y_stride, y_f32, null);
            e.setBuffer(p.pmcgx_lut, 0, 9);
            e.setBuffer(p.pmul1x_lut, 0, 10);
            e.dispatchGroups(.{ .width = t.count, .height = 1 }, .{ .width = 256 });
            return;
        }
    }
    bindPipe(p.nax, e, x, t, y, rows, x_stride, y_stride, y_f32, members);
    e.setBuffer(p.pmcgx_lut, 0, 9);
    e.setBuffer(p.pmul1x_lut, 0, 10);
    e.dispatchGroups(.{ .width = t.count, .height = if (members == null) tiles(rows) else 1 }, .{ .width = 256 });
}

pub fn encodeNax16Indirect(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: op.Tables, y: op.Ref, x_stride: usize, y_stride: usize, y_f32: bool, members: op.Ref, args: op.Ref) void {
    bindPipe(p.nax16 orelse p.nax, e, x, t, y, 16, x_stride, y_stride, y_f32, members);
    e.setBuffer(p.pmcgx_lut, 0, 9);
    e.setBuffer(p.pmul1x_lut, 0, 10);
    e.dispatchIndirect(args.buf, args.off, .{ .width = 256 });
}

pub fn encodeNax16PairIndirect(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: op.Tables, y: op.Ref, x_stride: usize, y_stride: usize, y_f32: bool, members: op.Ref, args: op.Ref) void {
    bindPipe(p.nax16_pair orelse (p.nax16 orelse p.nax), e, x, t, y, 16, x_stride, y_stride, y_f32, members);
    e.setBuffer(p.pmcgx_lut, 0, 9);
    e.setBuffer(p.pmul1x_lut, 0, 10);
    e.dispatchIndirect(args.buf, args.off, .{ .width = 256 });
}

pub fn encodeNaxPairIndirect(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: op.Tables, y: op.Ref, x_stride: usize, y_stride: usize, y_f32: bool, members: op.Ref, args: op.Ref) void {
    bindPipe(p.nax_pair orelse p.nax, e, x, t, y, job_rows, x_stride, y_stride, y_f32, members);
    e.setBuffer(p.pmcgx_lut, 0, 9);
    e.setBuffer(p.pmul1x_lut, 0, 10);
    e.dispatchIndirect(args.buf, args.off, .{ .width = 256 });
}

pub fn encodeNax64Indirect(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: op.Tables, y: op.Ref, x_stride: usize, y_stride: usize, y_f32: bool, members: op.Ref, args: op.Ref) void {
    bindPipe(p.nax64, e, x, t, y, 64, x_stride, y_stride, y_f32, members);
    e.setBuffer(p.pmcgx_lut, 0, 9);
    e.setBuffer(p.pmul1x_lut, 0, 10);
    e.dispatchIndirect(args.buf, args.off, .{ .width = 256 });
}

/// `encode` over member jobs with the job count read on the GPU (three u32 at `args`).
pub fn encodeIndirect(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: op.Tables, y: op.Ref, x_stride: usize, y_stride: usize, y_f32: bool, members: op.Ref, args: op.Ref) void {
    bind(p, e, x, t, y, job_rows, x_stride, y_stride, y_f32, members);
    e.dispatchIndirect(args.buf, args.off, .{ .width = 256 });
}

/// `encodeNax` over member jobs with the job count read on the GPU (three u32 at `args`).
pub fn encodeNaxIndirect(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: op.Tables, y: op.Ref, x_stride: usize, y_stride: usize, y_f32: bool, members: op.Ref, args: op.Ref) void {
    bindPipe(p.nax, e, x, t, y, job_rows, x_stride, y_stride, y_f32, members);
    e.setBuffer(p.pmcgx_lut, 0, 9);
    e.setBuffer(p.pmul1x_lut, 0, 10);
    e.dispatchIndirect(args.buf, args.off, .{ .width = 256 });
}

/// Row-stored matrices (any format but fp32) over the window's `rows`, 32 outputs and 32 rows a threadgroup.
pub fn encodeDense(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: dg.Tables, y: op.Ref, rows: usize, x_stride: usize, y_stride: usize, y_f32: bool) !void {
    if (rows == 0 or t.count == 0) return error.InvalidExlr8Rows;
    e.setPipeline(p.dense);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.weights, 0, 1);
    e.setBuffer(t.jobs, 0, 2);
    e.setBuffer(t.groups, t.groups_off, 3);
    e.setValue(job.Rows{ .rows = @intCast(rows), .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(y_f32) }, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.dispatchGroups(.{ .width = t.count, .height = tiles(rows) }, .{ .width = 64 });
}
