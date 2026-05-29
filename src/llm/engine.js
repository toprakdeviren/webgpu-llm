/**
 * LLM Engine — WebGPU device, shader compilation, dispatch helpers.
 *
 * Mirrors the BPE engine's design: each WGSL file has kernels delimited
 * by `// --- KERNEL: <name> ---` markers, with a shared preamble before
 * the first marker. Each kernel becomes its own GPUShaderModule + pipeline.
 */

const MB = 1024 * 1024;
export const MAX_WG_DIM = 65535;

/** Shared helpers prepended to every per-file preamble. No kernel markers. */
import INLINED_SHADERS from './shaders/_inlined.js';
import { log } from '../log.js';

const SHARED_PREAMBLE_PATH = './shaders/00_shared.wgsl';

/**
 * WGSL files to load (relative to this module). Numbered prefix mirrors
 * the Metal pipeline order so `ls` reads as a forward → backward → optim
 * trace. Order in this array doesn't affect runtime — kernels are looked
 * up by name — but the on-disk numbering keeps the mental map honest.
 *
 * Pipeline numbering (mirrors metal/llm/.../Shaders/00..12):
 *   00 — preamble + utility (shared, infrastructure)
 *   01 — embedding (forward + backward)
 *   02 — RMSNorm   (forward + backward)
 *   03 — linear matmul variants (forward + backward, including w16)
 *   04 — RoPE      (forward + backward)
 *   05 — attention forward (+ decode for KV-cache generation)
 *   06 — activation (gelu, swiglu — forward path of FFN)
 *   07 — loss      (cross-entropy, sum_losses)
 *   08 — cast      (f32 ↔ f16 for mixed precision)
 *   09 — backward FFN  (gelu/swiglu derivatives)
 *   10 — backward attention (split short-path + dKdV companion)
 *   12 — optimizer (AdamW + multi-tensor + 8-bit variant)
 */
const SHADER_PATHS = [
    './shaders/00_infrastructure.wgsl',
    './shaders/01_embedding.wgsl',
    './shaders/02_norm.wgsl',
    './shaders/03_linear.wgsl',
    './shaders/04_rope.wgsl',
    './shaders/05_attention.wgsl',
    './shaders/06_activation.wgsl',
    './shaders/07_loss.wgsl',
    './shaders/09_backward_ffn.wgsl',
    './shaders/10_backward_attention.wgsl',
    './shaders/12_optimizer.wgsl',
];

/** Loaded only when `shader-f16` is available on the adapter. */
const F16_SHADER_PATHS = [
    './shaders/08_cast.wgsl',
];

// ─── Dispatch helper ────────────────────────────────────────

/**
 * Dispatch with automatic 2D split when total workgroups exceeds MAX_WG_DIM.
 * Kernels use `flat_id(gid, num_workgroups)` to linearize.
 */
export function dispatch1D(pass, totalWorkgroups) {
    if (totalWorkgroups <= 0) return;
    if (totalWorkgroups <= MAX_WG_DIM) {
        pass.dispatchWorkgroups(totalWorkgroups);
        return;
    }
    const x = Math.min(totalWorkgroups, MAX_WG_DIM);
    const y = Math.ceil(totalWorkgroups / x);
    pass.dispatchWorkgroups(x, y);
}

/** Workgroup count for a 1D problem of `n` items at workgroup size `wg`. */
export function wgCount(n, wg = 256) {
    return Math.ceil(n / wg);
}

// ─── Shader splitting ───────────────────────────────────────

function splitKernels(source, fileLabel, sharedPreamble = '') {
    const marker = /^\/\/ --- KERNEL: (\S+) ---$/gm;
    const matches = [...source.matchAll(marker)];
    if (matches.length === 0) {
        throw new Error(`No kernel markers in ${fileLabel}`);
    }
    const filePreamble = source.slice(0, matches[0].index);
    const preamble = sharedPreamble + '\n' + filePreamble;
    const kernels = {};
    for (let i = 0; i < matches.length; i++) {
        const name = matches[i][1];
        const start = matches[i].index + matches[i][0].length;
        const end = matches[i + 1]?.index ?? source.length;
        kernels[name] = preamble + source.slice(start, end);
    }
    return kernels;
}

async function loadShader(path, _baseUrl) {
    // Shaders are inlined at build time (tools/inline-shaders.mjs) — no runtime fetch.
    const src = INLINED_SHADERS[path];
    if (src == null) throw new Error(`Shader not inlined: ${path}`);
    return src;
}

async function compileAll(device, kernelSources) {
    const pipelines = {};
    for (const [name, code] of Object.entries(kernelSources)) {
        const module = device.createShaderModule({ code, label: name });
        const info = await module.getCompilationInfo();
        let hadError = false;
        for (const m of info.messages) {
            const tag = `[WGSL ${name}:${m.lineNum}:${m.linePos}]`;
            if (m.type === 'error') {
                console.error(`${tag} ${m.message}`);
                hadError = true;
            } else {
                console.warn(`${tag} ${m.message}`);
            }
        }
        if (hadError) {
            throw new Error(`Shader ${name} failed to compile`);
        }
        pipelines[name] = await device.createComputePipelineAsync({
            label: name,
            layout: 'auto',
            compute: { module, entryPoint: name },
        });
    }
    return pipelines;
}

// ─── Device init ────────────────────────────────────────────

async function requestDevice() {
    if (!navigator.gpu) throw new Error('WebGPU not supported in this browser');

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter found');

    const wantStorage = Math.min(adapter.limits.maxStorageBufferBindingSize, 1024 * MB);
    const wantBuffer = Math.min(adapter.limits.maxBufferSize, 1024 * MB);

    // Required features — no fallback path. If the adapter doesn't expose
    // these, the LLM stack won't run. Targets: Chrome/Edge desktop with a
    // modern GPU. Safari and mobile are out of scope.
    //   shader-f16: mixed-precision forward weights (linear_w16, etc.)
    //   subgroups:  faster wg_reduce_* in attention/loss kernels (8-iter
    //               tree reduction → 2 subgroup ops, ~%2-5 step speedup).
    if (!adapter.features.has('shader-f16')) {
        throw new Error('Adapter does not expose shader-f16 (Chrome 113+ on supported GPUs)');
    }
    if (!adapter.features.has('subgroups')) {
        throw new Error('Adapter does not expose subgroups (Chrome 125+ behind WebGPU subgroups flag, or release builds with M4/Vulkan)');
    }
    if (!adapter.features.has('timestamp-query')) {
        throw new Error('Adapter does not expose timestamp-query (required for per-kernel profiling)');
    }
    const requiredFeatures = ['shader-f16', 'subgroups', 'timestamp-query'];

    // Flash attention forward needs ~21 KB workgroup storage (Q/K/V tile
    // caches at FLASH_MAX_HEAD_DIM=64); WebGPU default is 16 KB. Apple/NVIDIA
    // expose up to 32 KB on the adapter. Clamp to the adapter's reported max
    // so we don't over-request on a hypothetical 16 KB-only device.
    const wantWgStorage = Math.min(adapter.limits.maxComputeWorkgroupStorageSize ?? 16384, 32768);

    // The cross-doc-masked attention backward kernels bind 9 storage buffers
    // (Q/K/V/dO/LSE/dQ/dK/dV + seg, or +P_out/dS_out on the short path). The
    // WebGPU guaranteed minimum is 8, so we must raise the per-stage limit.
    // Modern desktop adapters expose 10+; fail loudly if not (this stack
    // already requires f16/subgroups/timestamp, so 8-only adapters are out of
    // scope anyway).
    const NEED_STORAGE_BUFFERS = 9;
    const haveStorageBuffers = adapter.limits.maxStorageBuffersPerShaderStage ?? 8;
    if (haveStorageBuffers < NEED_STORAGE_BUFFERS) {
        throw new Error(`Adapter exposes maxStorageBuffersPerShaderStage=${haveStorageBuffers}; cross-doc attention backward needs ${NEED_STORAGE_BUFFERS}`);
    }
    const wantStorageBuffers = Math.min(haveStorageBuffers, 10);

    const device = await adapter.requestDevice({
        requiredFeatures,
        requiredLimits: {
            maxStorageBufferBindingSize: wantStorage,
            maxBufferSize: wantBuffer,
            maxComputeWorkgroupsPerDimension: MAX_WG_DIM,
            maxComputeWorkgroupStorageSize: wantWgStorage,
            maxStorageBuffersPerShaderStage: wantStorageBuffers,
        },
    });

    // Hard-fail on GPUs whose subgroup width != 32. Shared kernels hardcode
    // SUBGROUP_SIZE=32u (00_shared.wgsl:24); any other width — AMD CDNA=64,
    // some Intel configs=8/16 — silently corrupts wg_reduce_*. Better to
    // refuse than to train on broken gradients.
    //
    // Source of truth: spec is migrating these from GPUAdapterInfo to
    // GPUSupportedLimits. Chrome ≤ M126 exposes them only on adapter.info
    // (subgroupMinSize/subgroupMaxSize). Read both, take whichever is defined.
    const minSg = device.limits.minSubgroupSize ?? adapter.info?.subgroupMinSize;
    const maxSg = device.limits.maxSubgroupSize ?? adapter.info?.subgroupMaxSize;
    if (minSg === undefined || maxSg === undefined) {
        console.warn('[llm/gpu] subgroup size limits not exposed by browser; assuming 32 (correct for Apple/NVIDIA, wrong for AMD CDNA — silent reductions corruption if mismatched)');
    } else if (minSg !== 32 || maxSg !== 32) {
        throw new Error(`This implementation requires subgroup size 32, got min=${minSg} max=${maxSg}`);
    }

    return {
        device,
        limits: {
            maxStorageBuffer: wantStorage,
            maxBuffer: wantBuffer,
        },
    };
}

// ─── LLM Engine ─────────────────────────────────────────────

export class LLMEngine {
    #device = null;
    #pipelines = {};
    #limits = null;
    #initialized = false;

    get device() { this.#assert(); return this.#device; }
    get pipelines() { this.#assert(); return this.#pipelines; }
    get limits() { this.#assert(); return this.#limits; }
    get isInitialized() { return this.#initialized; }
    get kernelNames() { return Object.keys(this.#pipelines); }

    async init() {
        if (this.#initialized) return this;

        const { device, limits } = await requestDevice();
        this.#device = device;
        this.#limits = limits;

        device.lost.then((info) => {
            console.error(`[llm/gpu] device lost: ${info.reason} — ${info.message}`);
            this.#initialized = false;
            this.#device = null;
            this.#pipelines = {};
        });

        let sharedPreamble = await loadShader(SHARED_PREAMBLE_PATH, import.meta.url);
        if (/^\/\/ --- KERNEL:/m.test(sharedPreamble)) {
            throw new Error(`${SHARED_PREAMBLE_PATH} must not contain kernel markers`);
        }
        // Required extensions — prepended once for every kernel module.
        sharedPreamble = 'enable f16;\nenable subgroups;\n' + sharedPreamble;

        const allShaderPaths = [...SHADER_PATHS, ...F16_SHADER_PATHS];

        const all = {};
        for (const path of allShaderPaths) {
            const src = await loadShader(path, import.meta.url);
            const kernels = splitKernels(src, path, sharedPreamble);
            for (const [name, code] of Object.entries(kernels)) {
                if (all[name]) {
                    throw new Error(`Duplicate kernel name "${name}" across shader files`);
                }
                all[name] = code;
            }
        }
        this.#pipelines = await compileAll(device, all);
        this.#initialized = true;

        const names = Object.keys(this.#pipelines);
        log(`[llm] engine ready · ${names.length} kernels · f16+subgroups`);
        log(`[llm] kernels: ${names.join(', ')}`);
        return this;
    }

    // ─── Buffer helpers ─────────────────────────────────────

    /** Allocate a storage buffer of `byteLen` bytes. */
    storage(byteLen, label = '') {
        return this.#device.createBuffer({
            label,
            size: Math.max(16, byteLen),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
    }

    /** Allocate a uniform buffer of `byteLen` bytes (rounded up to 16). */
    uniform(byteLen, label = '') {
        return this.#device.createBuffer({
            label,
            size: Math.max(16, byteLen),
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
    }

    /** Write a TypedArray (or ArrayBuffer) to a buffer at `offset`. */
    write(buf, data, offset = 0) {
        const view = ArrayBuffer.isView(data) ? data : new Uint8Array(data);
        this.#device.queue.writeBuffer(buf, offset, view.buffer, view.byteOffset, view.byteLength);
    }

    /** Read `byteLen` bytes from a buffer back to the CPU as an ArrayBuffer. */
    async read(buf, byteLen, offset = 0) {
        const staging = this.#device.createBuffer({
            size: byteLen,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        const enc = this.#device.createCommandEncoder();
        enc.copyBufferToBuffer(buf, offset, staging, 0, byteLen);
        this.#device.queue.submit([enc.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const out = staging.getMappedRange().slice(0);
        staging.unmap();
        staging.destroy();
        return out;
    }

    // ─── Timestamp profiling pool ───────────────────────────
    //
    // Per-kernel GPU timing for one-off profiling runs. Each profiled
    // kernel gets its own compute pass with timestampWrites — captures
    // GPU-side start/end timestamps. Allocated lazily on first call.
    //
    // Caller pattern:
    //   const tp = engine.beginTimestamps(64);
    //   // ... per-kernel passes use tp.querySet, indices tp.next() each ...
    //   engine.resolveTimestamps(enc, tp);
    //   await engine.readTimestamps(tp) → { name → { count, totalNs } }

    #ts = { querySet: null, resolveBuf: null, readbackBuf: null, capacity: 0 };

    // Generous fixed pool — sized to comfortably cover any single phase
    // (largest observed: backward ≈ 222 dispatches → 444 slots). Never
    // grown after first alloc to avoid mid-session destroy() races where
    // an in-flight CommandBuffer still references the destroyed QuerySet.
    static #TS_POOL_SLOTS = 2048;

    #ensureTimestampPool() {
        if (this.#ts.querySet) return;
        const cap = LLMEngine.#TS_POOL_SLOTS;
        this.#ts.capacity   = cap;
        this.#ts.querySet   = this.#device.createQuerySet({
            label: 'profile-timestamps',
            type: 'timestamp', count: cap,
        });
        this.#ts.resolveBuf = this.#device.createBuffer({
            label: 'profile-resolve',
            size: cap * 8,
            usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        this.#ts.readbackBuf = this.#device.createBuffer({
            label: 'profile-readback',
            size: cap * 8,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
    }

    /**
     * Begin a profiling session. Returns an object with `querySet`,
     * `next(name)` (allocates two slots, returns { begin, end, idx }), and
     * `entries` (array of { name, idx } populated by next()). Pool is
     * fixed-size; throws if exceeded.
     */
    beginTimestamps(_estimatedKernels = 64) {
        this.#assert();
        this.#ensureTimestampPool();
        const cap = this.#ts.capacity;
        const tp = {
            querySet: this.#ts.querySet,
            entries: [],
            cursor: 0,
        };
        tp.next = (name) => {
            const idx = tp.cursor;
            if ((idx + 1) * 2 > cap) {
                throw new Error(`Timestamp pool exhausted (${idx} kernels in single session, max ${cap >> 1})`);
            }
            tp.entries.push({ name, idx });
            tp.cursor++;
            return { begin: idx * 2, end: idx * 2 + 1 };
        };
        return tp;
    }

    /** Encode resolveQuerySet + copyToReadback for the active session. */
    resolveTimestamps(enc, tp) {
        if (tp.cursor === 0) return;
        enc.resolveQuerySet(this.#ts.querySet, 0, tp.cursor * 2, this.#ts.resolveBuf, 0);
        enc.copyBufferToBuffer(this.#ts.resolveBuf, 0,
                               this.#ts.readbackBuf, 0,
                               tp.cursor * 2 * 8);
    }

    /**
     * After the encoder has been submitted, await GPU completion and
     * decode timestamps. Returns:
     *   { kernel_name: { count: N, totalNs: M, samplesNs: [...] } }
     */
    async readTimestamps(tp) {
        if (tp.cursor === 0) return {};
        await this.#ts.readbackBuf.mapAsync(GPUMapMode.READ, 0, tp.cursor * 2 * 8);
        const view = new BigInt64Array(this.#ts.readbackBuf.getMappedRange(0, tp.cursor * 2 * 8));
        const stats = {};
        for (const { name, idx } of tp.entries) {
            const begin = view[idx * 2];
            const end   = view[idx * 2 + 1];
            const ns    = Number(end - begin);
            if (!stats[name]) stats[name] = { count: 0, totalNs: 0, samplesNs: [] };
            stats[name].count++;
            stats[name].totalNs += ns;
            stats[name].samplesNs.push(ns);
        }
        this.#ts.readbackBuf.unmap();
        return stats;
    }

    // ─── Bind / dispatch helpers ────────────────────────────

    /**
     * Build a bind group for `kernelName` from a list of buffers.
     * Bindings are assigned in the order given (binding 0, 1, 2, ...).
     * Each entry can be a GPUBuffer or { buffer, offset?, size? }.
     */
    bind(kernelName, buffers) {
        const pipeline = this.#pipelines[kernelName];
        if (!pipeline) throw new Error(`No pipeline named "${kernelName}"`);
        const layout = pipeline.getBindGroupLayout(0);
        const entries = buffers.map((b, i) => {
            const resource = (b instanceof GPUBuffer)
                ? { buffer: b }
                : b;
            return { binding: i, resource };
        });
        return this.#device.createBindGroup({ layout, entries });
    }

    /**
     * Dispatch `kernelName` with the given bindings and total workgroup count.
     * Convenience for simple one-shot kernels — for batched/encoded passes use
     * a manual encoder.
     */
    dispatch(kernelName, buffers, totalWorkgroups) {
        const pipeline = this.#pipelines[kernelName];
        if (!pipeline) throw new Error(`No pipeline named "${kernelName}"`);
        const bindGroup = this.bind(kernelName, buffers);
        const enc = this.#device.createCommandEncoder({ label: kernelName });
        const pass = enc.beginComputePass({ label: kernelName });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        dispatch1D(pass, totalWorkgroups);
        pass.end();
        this.#device.queue.submit([enc.finish()]);
    }

    #assert() {
        if (!this.#initialized) throw new Error('LLMEngine not initialized — call await engine.init() first');
    }
}
