/**
 * WebGPU BPE Engine
 *
 * Initializes the WebGPU device, loads and splits the WGSL shader
 * source into per-kernel modules, and compiles compute pipelines.
 */

// ─── Constants ──────────────────────────────────────────────

export const WORKGROUP_SIZE = 256;
export const TABLE_SIZE = 2_097_152;      // 2^21 — power-of-2 for bitwise AND modulo
export const INVALID_TOKEN = 0xFFFF_FFFF;
export const MAX_WG_DIM = 65_535;         // WebGPU max workgroups per dimension

// Hash table uses `hash & (table_size - 1)` for modulo — requires power-of-2.
// Catch accidental edits at module load instead of producing silently corrupted
// vocabularies at training time.
if (TABLE_SIZE <= 0 || (TABLE_SIZE & (TABLE_SIZE - 1)) !== 0) {
    throw new Error(`TABLE_SIZE must be a positive power of 2, got ${TABLE_SIZE}`);
}
if (WORKGROUP_SIZE !== 256) {
    // Several kernels hardcode 256 in shared-memory sizing and dispatch math.
    throw new Error(`WORKGROUP_SIZE is hardcoded to 256 across kernels, got ${WORKGROUP_SIZE}`);
}

const MB = 1024 * 1024;

/** @readonly */
export const GPU_LIMITS = Object.freeze({
    MAX_STORAGE_BUFFER_SIZE: 512 * MB,      // default fallback
    MAX_BUFFER_SIZE: 512 * MB,              // default fallback
    MAX_COMPUTE_WORKGROUPS_PER_DIM: MAX_WG_DIM,
});

import INLINED_SHADERS from './shaders/_inlined.js';
import { log } from '../log.js';

const SHADER_PATHS = ['./shaders/bpe.wgsl'];

// ─── Dispatch Helper ────────────────────────────────────────

/**
 * Dispatch a compute pass, splitting into a 2D grid when
 * total workgroups exceeds the per-dimension limit (65,535).
 *
 * WGSL kernels use `flat_id(gid, num_workgroups)` to linearize.
 *
 * @param {GPUComputePassEncoder} pass
 * @param {number} totalWorkgroups
 */
export function dispatch2D(pass, totalWorkgroups) {
    if (totalWorkgroups <= 0) return;

    if (totalWorkgroups <= MAX_WG_DIM) {
        pass.dispatchWorkgroups(totalWorkgroups);
        return;
    }

    const x = Math.min(totalWorkgroups, MAX_WG_DIM);
    const y = Math.ceil(totalWorkgroups / x);
    pass.dispatchWorkgroups(x, y);
}

// ─── Shader Splitting ───────────────────────────────────────

/**
 * Split a single WGSL source into per-kernel sources.
 *
 * Uses `// --- KERNEL: <name> ---` markers. Everything before
 * the first marker becomes a shared preamble prepended to every
 * kernel module.
 *
 * @param {string} source
 * @returns {Record<string, string>}
 */
function splitKernels(source) {
    const marker = /^\/\/ --- KERNEL: (\S+) ---$/gm;
    const matches = [...source.matchAll(marker)];

    if (matches.length === 0) {
        throw new Error('No kernel markers found in shader source');
    }

    const preamble = source.slice(0, matches[0].index);
    const kernels = {};

    for (let i = 0; i < matches.length; i++) {
        const name = matches[i][1];
        const start = matches[i].index + matches[i][0].length;
        const end = matches[i + 1]?.index ?? source.length;
        kernels[name] = preamble + source.slice(start, end);
    }

    return kernels;
}

// ─── Shader Loading ─────────────────────────────────────────

/**
 * @param {string} path - Shader file path (relative to baseUrl)
 * @param {string} baseUrl - import.meta.url of the calling module
 * @returns {Promise<string>}
 */
async function loadShaderSource(path, _baseUrl) {
    // Shaders are inlined at build time (tools/inline-shaders.mjs) — no runtime fetch.
    const src = INLINED_SHADERS[path];
    if (src == null) throw new Error(`Shader not inlined: ${path}`);
    return src;
}

// ─── Pipeline Compilation ───────────────────────────────────

/**
 * Compile all kernel sources into compute pipelines.
 *
 * @param {GPUDevice} device
 * @param {Record<string, string>} kernelSources
 * @returns {Promise<Record<string, GPUComputePipeline>>}
 */
async function compilePipelines(device, kernelSources) {
    const pipelines = {};

    for (const [name, code] of Object.entries(kernelSources)) {
        const module = device.createShaderModule({ code, label: name });

        // Check for compilation errors before building the pipeline
        const info = await module.getCompilationInfo();
        for (const msg of info.messages) {
            if (msg.type === 'error') {
                console.error(`[WGSL] ${name}:${msg.lineNum}:${msg.linePos} ${msg.message}`);
            }
        }

        pipelines[name] = await device.createComputePipelineAsync({
            label: name,
            layout: 'auto',
            compute: { module, entryPoint: name },
        });
    }

    return pipelines;
}

// ─── Device Initialization ──────────────────────────────────

/**
 * @returns {Promise<{ device: GPUDevice, limits: { maxBufferSize: number, maxStorageBufferBindingSize: number } }>}
 */
async function requestGPUDevice() {
    if (!navigator.gpu) {
        throw new Error('WebGPU not supported in this browser');
    }

    const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance',
    });

    if (!adapter) {
        throw new Error('No WebGPU adapter found');
    }

    // Query adapter's actual hardware limits
    const adapterLimits = adapter.limits;
    const rawMaxBuffer = Math.min(adapterLimits.maxBufferSize, 4 * 1024 * MB);
    const rawMaxStorage = Math.min(adapterLimits.maxStorageBufferBindingSize, 4 * 1024 * MB);
    // Effective limit: the SMALLER of the two (storage binding is often 4 bytes less than buffer max)
    const effectiveMax = Math.min(rawMaxBuffer, rawMaxStorage);

    // timestamp-query is optional — when present, BPEEngine exposes
    // beginTimestamps()/resolveTimestamps()/readTimestamps() for per-kernel
    // GPU timing. Adapters without it (older drivers, disabled flags)
    // still run training/encode normally.
    const wantTimestamps = adapter.features.has('timestamp-query');

    // subgroups: required for the subgroup-cooperative scan in
    // bpe_finalize_compact_b. SUBGROUP_SIZE=32 covers Apple M*, NVIDIA,
    // Intel, and AMD-RDNA-on-Chrome. Hard-fail if absent — the kernels
    // assume it.
    if (!adapter.features.has('subgroups')) {
        throw new Error('Adapter does not expose subgroups (Chrome 125+ on M-series macOS / Windows with up-to-date drivers)');
    }

    const requiredFeatures = ['subgroups'];
    if (wantTimestamps) requiredFeatures.push('timestamp-query');

    // bpe_pair_count_b's LOCAL_TABLE_SIZE=2048 needs 16 KB of shared mem
    // (2 × 2048 × 4 B). Default limit is 16 KB — request 32 KB explicitly
    // so the implementation has headroom for any future bump.
    const wantWgStorage = Math.min(adapter.limits.maxComputeWorkgroupStorageSize ?? 16384, 32768);

    const device = await adapter.requestDevice({
        requiredFeatures,
        requiredLimits: {
            maxStorageBufferBindingSize: rawMaxStorage,
            maxBufferSize: rawMaxBuffer,
            maxComputeWorkgroupsPerDimension: GPU_LIMITS.MAX_COMPUTE_WORKGROUPS_PER_DIM,
            maxComputeWorkgroupStorageSize: wantWgStorage,
        },
    });

    log(`  [gpu] maxBufferSize: ${(effectiveMax / MB).toFixed(0)} MB (buffer=${(rawMaxBuffer / MB).toFixed(0)}, storage=${(rawMaxStorage / MB).toFixed(0)})`);
    log(`  [gpu] subgroups: enabled, workgroupStorage: ${wantWgStorage} bytes`);
    if (wantTimestamps) log('  [gpu] timestamp-query: enabled');

    return {
        device,
        limits: { maxBufferSize: effectiveMax },
        features: { timestampQuery: wantTimestamps },
    };
}

// ─── BPE Engine ─────────────────────────────────────────────

export class BPEEngine {
    /** @type {GPUDevice} */
    #device = null;

    /** @type {Record<string, GPUComputePipeline>} */
    #pipelines = {};

    /** @type {boolean} */
    #initialized = false;

    /** @type {{ maxBufferSize: number }} */
    #limits = null;

    /** @type {{ timestampQuery: boolean }} */
    #features = { timestampQuery: false };

    /** Read-only access to the GPU device */
    get device() {
        this.#assertInitialized();
        return this.#device;
    }

    /** Read-only access to compiled pipelines */
    get pipelines() {
        this.#assertInitialized();
        return this.#pipelines;
    }

    /** Read-only access to runtime GPU limits */
    get limits() {
        this.#assertInitialized();
        return this.#limits;
    }

    /** Whether timestamp-query is available on the GPU adapter. */
    get hasTimestampQuery() {
        return this.#features.timestampQuery;
    }

    /**
     * Initialize the engine: request device, load shader, compile pipelines.
     * @returns {Promise<this>}
     */
    async init() {
        if (this.#initialized) return this;

        const { device, limits, features } = await requestGPUDevice();
        this.#device = device;
        this.#limits = limits;
        this.#features = features;

        // Mark engine unusable on device loss (driver crash, TDR, resource pressure).
        // Caller must construct a new BPEEngine to recover.
        device.lost.then((info) => {
            console.error(`[gpu] device lost: ${info.reason} — ${info.message}`);
            this.#initialized = false;
            this.#device = null;
            this.#pipelines = {};
            if (typeof postMessage === 'function') {
                postMessage({ type: 'error', message: `GPU device lost: ${info.reason}` });
            }
        });

        // Load and compile all shader modules (train + tokenize)
        const allKernels = {};
        for (const path of SHADER_PATHS) {
            const source = await loadShaderSource(path, import.meta.url);
            const kernels = splitKernels(source);
            Object.assign(allKernels, kernels);
        }
        this.#pipelines = await compilePipelines(this.#device, allKernels);

        this.#initialized = true;

        const kernelCount = Object.keys(this.#pipelines).length;
        log(`[ok] BPE Engine initialized (${kernelCount} kernels)`);

        return this;
    }

    // ─── Timestamp profiling pool ────────────────────────────
    //
    // Per-kernel GPU timing for profiling runs. Each profiled kernel gets
    // its own compute pass with timestampWrites. Mirrors the LLMEngine
    // timing API so callers can share aggregation code across both engines.
    //
    // Caller pattern:
    //   const tp = engine.beginTimestamps();
    //   // dispatches: pass `tp` to encodePass/encodeBatch, which call
    //   //   tp.next(name) and embed timestampWrites in the pass desc
    //   engine.resolveTimestamps(enc, tp);
    //   await engine.readTimestamps(tp) → { name → { count, totalNs } }

    #ts = { querySet: null, resolveBuf: null, readbackBuf: null, capacity: 0 };

    // Sized to cover one full BPE batch with comfortable headroom:
    // 11 dispatches × 128 merges = 1408 kernels = 2816 slots. Bumped to
    // 4096 (= 2048 kernels) so future kernel additions don't need a
    // pool resize. Never resized after first alloc to avoid mid-flight
    // destroy() races.
    static #TS_POOL_SLOTS = 4096;

    #ensureTimestampPool() {
        if (this.#ts.querySet) return;
        const cap = BPEEngine.#TS_POOL_SLOTS;
        this.#ts.capacity   = cap;
        this.#ts.querySet   = this.#device.createQuerySet({
            label: 'bpe-profile-timestamps',
            type: 'timestamp', count: cap,
        });
        this.#ts.resolveBuf = this.#device.createBuffer({
            label: 'bpe-profile-resolve',
            size: cap * 8,
            usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        this.#ts.readbackBuf = this.#device.createBuffer({
            label: 'bpe-profile-readback',
            size: cap * 8,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
    }

    /**
     * Begin a profiling session. Returns an object with `querySet`,
     * `next(name)` (allocates two slots, returns { begin, end }), and
     * `entries` (populated by next()). Throws if timestamp-query is
     * unavailable or the pool is exhausted.
     */
    beginTimestamps() {
        this.#assertInitialized();
        if (!this.#features.timestampQuery) {
            throw new Error('timestamp-query not available — profiling unsupported on this adapter');
        }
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
        if (!tp || tp.cursor === 0) return;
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
        if (!tp || tp.cursor === 0) return {};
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

    #assertInitialized() {
        if (!this.#initialized) {
            throw new Error('BPEEngine not initialized — call await engine.init() first');
        }
    }
}
