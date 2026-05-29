/**
 * Training Pipeline — GPU buffer allocation, bind groups, and batch encoding
 *
 * All the GPU orchestration primitives used by BPETrainer during the
 * training loop. Separated from trainer.js for clarity.
 */

import { WORKGROUP_SIZE, TABLE_SIZE, dispatch2D } from './engine.js';
import { uploadBuffer, allocBuffer, destroyBuffers } from './gpu-utils.js';

// ─── Constants ──────────────────────────────────────────────

export const BATCH_SIZE = 128;
export const MERGE_LOG_STRIDE = 3;           // [pair, newTokenId, count] per merge
export const ITER_STATE_SIZE = 48;           // 12 × u32

// Hierarchical scan chunk size — must match SCAN_CHUNK_SIZE in bpe.wgsl.
// Each pass-1 workgroup scans this many block_sum entries. Pass-2 (single
// WG) is bounded to the same number of chunks → max block_sums =
// SCAN_CHUNK_SIZE² = 4M (= ~1B symbols), more than enough for any
// browser-feasible corpus.
const SCAN_CHUNK_SIZE = 2048;

// Lazy: these are defined only when WebGPU is available. Touching them at
// module load would crash the page in WebGPU-less browsers / contexts.
let _BUFFER_USAGE = null;
function bufferUsage() {
    if (_BUFFER_USAGE) return _BUFFER_USAGE;
    if (typeof GPUBufferUsage === 'undefined') {
        throw new Error('WebGPU not available in this context');
    }
    _BUFFER_USAGE = {
        STORAGE_SRC: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        STORAGE_ALL: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        READBACK: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    };
    return _BUFFER_USAGE;
}

// ─── Training Buffers ───────────────────────────────────────

/**
 * Pre-allocate all persistent GPU buffers needed during training.
 *
 * @param {GPUDevice} device
 * @param {number} maxSymbols
 * @returns {TrainingBuffers}
 */
export function allocTrainingBuffers(device, maxSymbols) {
    const maxBlocks = Math.ceil(maxSymbols / WORKGROUP_SIZE);
    // find_max_pair4: 4 elements/thread × 256 threads = 1024 entries/workgroup
    const findMaxBlocks = Math.ceil(TABLE_SIZE / (256 * 4));
    // Hierarchical scan dispatch counts:
    //   pass1: ceil(maxBlocks / SCAN_CHUNK_SIZE) workgroups
    //   pass2: 1 workgroup (always)
    //   pass3: ceil(maxBlocks / WORKGROUP_SIZE) workgroups
    // Both pass1 and pass3 over-dispatch on later iterations as
    // symbol_count drops, but each kernel guards with an in-bounds check.
    const scanChunkCount = Math.ceil(maxBlocks / SCAN_CHUNK_SIZE);
    const scanPass1Wg = scanChunkCount;
    const scanPass3Wg = Math.ceil(maxBlocks / WORKGROUP_SIZE);

    return {
        // Hash table
        pairCounts: allocBuffer(device, TABLE_SIZE * 4, bufferUsage().STORAGE_SRC),
        pairIds: allocBuffer(device, TABLE_SIZE * 4, bufferUsage().STORAGE_SRC),

        // FindMax reduction (4× fewer blocks thanks to find_max_pair4)
        blockMaxCounts: allocBuffer(device, findMaxBlocks * 4, GPUBufferUsage.STORAGE),
        blockMaxPairIds: allocBuffer(device, findMaxBlocks * 4, GPUBufferUsage.STORAGE),
        maxCount: allocBuffer(device, 4, bufferUsage().STORAGE_SRC),
        maxPairId: allocBuffer(device, 4, bufferUsage().STORAGE_SRC),

        // Compaction (merge_reduce writes valid_mask + block_sums in one pass)
        validMask: allocBuffer(device, maxSymbols * 4, GPUBufferUsage.STORAGE),
        blockSums: allocBuffer(device, maxBlocks * 4, GPUBufferUsage.STORAGE),
        compact: allocBuffer(device, maxSymbols * 4, bufferUsage().STORAGE_SRC),

        // Hierarchical scan: per-chunk totals for pass1 → pass2 → pass3
        scanChunkSums: allocBuffer(device, Math.max(scanChunkCount, 1) * 4, GPUBufferUsage.STORAGE),

        // Batched iteration
        iterState: allocBuffer(device, ITER_STATE_SIZE, bufferUsage().STORAGE_ALL),
        mergeLog: allocBuffer(device, BATCH_SIZE * MERGE_LOG_STRIDE * 4, bufferUsage().STORAGE_SRC),

        // Indirect dispatch buffer (3 × u32: wgX, wgY, wgZ)
        // Written by scan_blocks kernel, read by dispatchWorkgroupsIndirect
        indirectDispatch: allocBuffer(device, 12,
            GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST),

        // Readback staging
        readbackState: allocBuffer(device, ITER_STATE_SIZE, bufferUsage().READBACK),
        readbackLog: allocBuffer(device, BATCH_SIZE * MERGE_LOG_STRIDE * 4, bufferUsage().READBACK),

        // Uniform param buffers
        clearTableParam: uploadBuffer(device, new Uint32Array([TABLE_SIZE, 0]), GPUBufferUsage.UNIFORM),
        findMaxParam1: uploadBuffer(device, new Uint32Array([TABLE_SIZE, 0]), GPUBufferUsage.UNIFORM),
        findMaxParam2: uploadBuffer(device, new Uint32Array([findMaxBlocks, 0]), GPUBufferUsage.UNIFORM),

        // Derived constants
        maxBlocks,
        findMaxBlocks,
        maxSymbols,
        scanPass1Wg,
        scanPass3Wg,
    };
}

/** @param {TrainingBuffers} b */
export function destroyTrainingBuffers(b) {
    destroyBuffers([
        b.pairCounts, b.pairIds,
        b.blockMaxCounts, b.blockMaxPairIds,
        b.maxCount, b.maxPairId,
        b.validMask, b.blockSums, b.compact,
        b.scanChunkSums,
        b.iterState, b.mergeLog, b.indirectDispatch,
        b.readbackState, b.readbackLog,
        b.clearTableParam, b.findMaxParam1, b.findMaxParam2,
    ]);
}

// ─── Bind Group Factory ─────────────────────────────────────

/**
 * Initialize all bind groups needed for batched training.
 *
 * @param {GPUDevice} device
 * @param {Record<string, GPUComputePipeline>} pipelines
 * @param {GPUBuffer} symbolBufA
 * @param {GPUBuffer} symbolBufB
 * @param {TrainingBuffers} tb
 * @returns {Record<string, GPUBindGroup>}
 */
export function buildBindGroups(device, pipelines, symbolBufA, symbolBufB, tb) {
    const p = pipelines;

    /** Helper to init a bind group with less boilerplate */
    const bg = (pipeline, bindings) => device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: bindings.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });

    return {
        clearTable: bg(p.bpe_clear_table, [
            tb.pairCounts, tb.pairIds, tb.clearTableParam,
        ]),

        // Ping-pong pair counting
        pairCountA: bg(p.bpe_pair_count_b, [
            symbolBufA, tb.pairCounts, tb.pairIds, tb.iterState,
        ]),
        pairCountB: bg(p.bpe_pair_count_b, [
            symbolBufB, tb.pairCounts, tb.pairIds, tb.iterState,
        ]),

        // Two-pass findMax (4 elem/thread, deterministic tie-breaking)
        findMax1: bg(p.bpe_find_max_pair4, [
            tb.pairCounts, tb.pairIds, tb.blockMaxCounts, tb.blockMaxPairIds, tb.findMaxParam1,
        ]),
        findMax2: bg(p.bpe_find_max_pair_final_det, [
            tb.blockMaxCounts, tb.blockMaxPairIds, tb.maxCount, tb.maxPairId, tb.findMaxParam2,
        ]),

        // Merge setup
        setupMerge: bg(p.bpe_setup_merge, [
            tb.maxCount, tb.maxPairId, tb.iterState, tb.mergeLog,
        ]),

        // FUSED merge MARK + reduce (ping-pong) — bit 0 of valid_mask is
        // self-validity, bit 1 marks A-side merge intent. The actual merge
        // write is folded into bpe_finalize_compact_b (which reads both
        // bits and emits the merged token directly during scatter).
        mergeReduceA: bg(p.bpe_merge_reduce_b, [
            symbolBufA, tb.validMask, tb.blockSums, tb.iterState,
        ]),
        mergeReduceB: bg(p.bpe_merge_reduce_b, [
            symbolBufB, tb.validMask, tb.blockSums, tb.iterState,
        ]),

        // Hierarchical 3-pass exclusive scan over block_sums.
        // pass1: per-chunk local scan + chunk totals
        // pass2: single-WG scan of chunk_sums + state.symbol_count + indirect
        // pass3: apply chunk offsets back to block_sums
        scanPass1: bg(p.bpe_scan_pass1_local, [
            tb.blockSums, tb.scanChunkSums, tb.iterState,
        ]),
        scanPass2: bg(p.bpe_scan_pass2_chunks, [
            tb.scanChunkSums, tb.iterState, tb.indirectDispatch,
        ]),
        scanPass3: bg(p.bpe_scan_pass3_apply, [
            tb.blockSums, tb.scanChunkSums, tb.iterState,
        ]),

        // Fused finalize + compact
        finalizeCompactAB: bg(p.bpe_finalize_compact_b, [
            tb.validMask, tb.blockSums, symbolBufA, symbolBufB, tb.iterState,
        ]),
        finalizeCompactBA: bg(p.bpe_finalize_compact_b, [
            tb.validMask, tb.blockSums, symbolBufB, symbolBufA, tb.iterState,
        ]),
    };
}

// ─── Batch Encoding ─────────────────────────────────────────

/**
 * Encode one batch of BPE merge iterations into a command encoder.
 *
 * Pipeline per iteration (9 dispatches):
 *   clear → count → findMax4 → findMaxFinal → setupMerge
 *   → mergeReduce (FUSED mark + reduce)
 *   → scanPass1 → scanPass2 → scanPass3
 *   → finalizeCompact (FUSED merge_apply + scatter)
 *
 * @param {GPUCommandEncoder} cmd
 * @param {Record<string, GPUComputePipeline>} pipelines
 * @param {Record<string, GPUBindGroup>} bg
 * @param {number} batchMerges
 * @param {number} maxDispatch
 * @param {number} _maxBlocks (unused — historical)
 * @param {number} findMaxBlocks
 * @param {GPUBuffer} indirectBuf
 * @param {{ scanPass1Wg: number, scanPass3Wg: number }} scanWg
 *        Static dispatch counts for scan pass 1 / pass 3 (over-dispatch
 *        on later iterations is OK — both kernels guard with
 *        `id >= block_count`).
 * @param {{ querySet: GPUQuerySet, next(name: string): { begin: number, end: number } } | null} [tp]
 *        Optional timestamp profiling session.
 */
export function encodeBatch(cmd, pipelines, bg, batchMerges, maxDispatch, _maxBlocks, findMaxBlocks, indirectBuf, scanWg, tp = null) {
    const p = pipelines;
    const { scanPass1Wg, scanPass3Wg } = scanWg;

    for (let i = 0; i < batchMerges; i++) {
        const even = (i % 2 === 0);

        // Phase A: clear → count → findMax4 → findMaxFinal → setupMerge
        encodePass(cmd, p.bpe_clear_table, bg.clearTable,
            Math.ceil(TABLE_SIZE / WORKGROUP_SIZE), tp, 'bpe_clear_table');

        // First iteration uses static maxDispatch; subsequent use indirect buffer
        if (i === 0) {
            encodePass(cmd, p.bpe_pair_count_b, even ? bg.pairCountA : bg.pairCountB,
                maxDispatch, tp, 'bpe_pair_count_b');
        } else {
            encodeIndirectPass(cmd, p.bpe_pair_count_b,
                even ? bg.pairCountA : bg.pairCountB, indirectBuf, tp, 'bpe_pair_count_b');
        }

        encodePass(cmd, p.bpe_find_max_pair4, bg.findMax1, findMaxBlocks, tp, 'bpe_find_max_pair4');
        encodePass(cmd, p.bpe_find_max_pair_final_det, bg.findMax2, 1, tp, 'bpe_find_max_pair_final_det');
        encodePass(cmd, p.bpe_setup_merge, bg.setupMerge, 1, tp, 'bpe_setup_merge');

        // Phase B: mergeReduce (MARK both bits) → 3-pass scan → finalizeCompact
        // (which reads bit 1 and emits the merged token during scatter — no
        // separate merge_apply pass needed any more).
        if (i === 0) {
            encodePass(cmd, p.bpe_merge_reduce_b,
                even ? bg.mergeReduceA : bg.mergeReduceB, maxDispatch, tp, 'bpe_merge_reduce_b');
        } else {
            encodeIndirectPass(cmd, p.bpe_merge_reduce_b,
                even ? bg.mergeReduceA : bg.mergeReduceB, indirectBuf, tp, 'bpe_merge_reduce_b');
        }

        // Hierarchical scan — static dispatch (over-dispatch tolerated).
        encodePass(cmd, p.bpe_scan_pass1_local, bg.scanPass1, scanPass1Wg, tp, 'bpe_scan_pass1_local');
        encodePass(cmd, p.bpe_scan_pass2_chunks, bg.scanPass2, 1, tp, 'bpe_scan_pass2_chunks');
        encodePass(cmd, p.bpe_scan_pass3_apply, bg.scanPass3, scanPass3Wg, tp, 'bpe_scan_pass3_apply');

        // FinalizeCompact — first iter static, subsequent indirect (uses
        // the freshly written indirect from pass 2 above).
        if (i === 0) {
            encodePass(cmd, p.bpe_finalize_compact_b,
                even ? bg.finalizeCompactAB : bg.finalizeCompactBA, maxDispatch, tp, 'bpe_finalize_compact_b');
        } else {
            encodeIndirectPass(cmd, p.bpe_finalize_compact_b,
                even ? bg.finalizeCompactAB : bg.finalizeCompactBA, indirectBuf, tp, 'bpe_finalize_compact_b');
        }
    }
}

// ─── Pass Helpers ───────────────────────────────────────────

/** Build a beginComputePass descriptor with optional timestampWrites. */
function passDesc(tp, name) {
    if (!tp) return undefined;
    const slots = tp.next(name);
    return {
        timestampWrites: {
            querySet: tp.querySet,
            beginningOfPassWriteIndex: slots.begin,
            endOfPassWriteIndex: slots.end,
        },
    };
}

/** Encode a single compute pass with indirect dispatch. */
function encodeIndirectPass(cmd, pipeline, bindGroup, indirectBuffer, tp = null, name = '') {
    const pass = cmd.beginComputePass(passDesc(tp, name));
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroupsIndirect(indirectBuffer, 0);
    pass.end();
}

/** Encode a single compute pass. */
export function encodePass(cmd, pipeline, bindGroup, workgroups, tp = null, name = '') {
    const pass = cmd.beginComputePass(passDesc(tp, name));
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    dispatch2D(pass, workgroups);
    pass.end();
}
