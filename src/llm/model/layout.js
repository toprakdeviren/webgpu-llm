/**
 * model/layout.js — param layout, buffer helpers, small data utilities.
 *
 * The Model class lays out every fp32 weight contiguously in a single
 * `mega_w` GPUBuffer; per-param "weights" are sub-range descriptors
 * (`{ buffer, offset, size }`) that WebGPU treats as independent bindings.
 * Same trick for grad / m / v buffers (in allocBackward). Optimizer step
 * dispatches over contiguous wd / no-wd blocks instead of one-per-param.
 *
 * Shared helpers live here so every other split module can import without
 * pulling in the Model class.
 */

export const F32 = 4;

// ─── Small data helpers ─────────────────────────────────────

function gaussian(rng) {
    // Box-Muller. rng() returns uniform [0,1).
    let u1 = Math.max(rng(), 1e-9);
    let u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function makeRng(seed) {
    let s = seed | 0;
    return function () {
        s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
        return ((s >>> 0) / 0x100000000);
    };
}

export function gaussianFill(n, std, seed) {
    const arr = new Float32Array(n);
    const rng = makeRng(seed);
    for (let i = 0; i < n; i++) arr[i] = gaussian(rng) * std;
    return arr;
}

export function uniformFill(n, val) {
    const arr = new Float32Array(n);
    arr.fill(val);
    return arr;
}

export function u32buf(...vals) { return new Uint32Array(vals); }
export function f32buf(...vals) { return new Float32Array(vals); }

// ─── Buffer-ref helpers ─────────────────────────────────────
//
// A "buffer ref" is either a raw GPUBuffer or a sub-range descriptor
// `{ buffer, offset, size }`. WebGPU's createBindGroup accepts either
// form transparently; for `engine.read` / `engine.write` we need to
// unwrap the descriptor manually since those take a bare buffer + offset.

/** Sub-range descriptor (byte offsets) into a mega-buffer. */
export function subRange(megaBuf, offsetElems, sizeElems) {
    return { buffer: megaBuf, offset: offsetElems * F32, size: sizeElems * F32 };
}

/** Sub-range into a mega-buffer of f16 (2 B/elem). Mirrors mega_w's element
 * offsets so the same `entry.offset/size` from the layout works unchanged. */
export function subRangeF16(megaBuf, offsetElems, sizeElems) {
    return { buffer: megaBuf, offset: offsetElems * 2, size: sizeElems * 2 };
}

/** GPUBuffer underlying a buffer ref. */
export function bufOf(ref)    { return (ref instanceof GPUBuffer) ? ref : ref.buffer; }

/** Byte offset within the underlying GPUBuffer. */
export function offsetOf(ref) { return (ref instanceof GPUBuffer) ? 0   : ref.offset; }

// ─── Param layout ───────────────────────────────────────────

/**
 * Build the param layout used by allocate() and allocBackward().
 *
 * Params are laid out contiguously in mega-buffers (mega_w / mega_g /
 * mega_m / mega_v) so the optimizer step can collapse 74 per-tensor
 * dispatches into 2 sub-range dispatches (one for the wd=true block,
 * one for the wd=false block). Forward/backward kernels still see each
 * weight as an independent binding via WebGPU sub-range bindings; the
 * kernels themselves are unchanged.
 *
 * Ordering: dense matrices (apply_wd=true) first, then RMSNorm γ
 * (apply_wd=false). This makes each block contiguous so a single
 * sub-range binding covers it.
 *
 * Sub-range offsets must satisfy WGPU's `minStorageBufferOffsetAlignment`
 * (256 bytes = 64 floats). All param sizes here are multiples of d_model
 * or larger and divisible by 64 floats, so cumulative offsets are
 * naturally aligned.
 */
export function computeParamLayout(cfg) {
    const c = cfg;
    const init_std    = 0.02;
    const residual_std = init_std / Math.sqrt(2 * c.n_layers);

    const dense  = [];   // apply_wd=true
    const noWd   = [];   // apply_wd=false (RMSNorm γ)

    // ── Dense (weight-decay) block ──
    dense.push({ label: 'tok_emb', size: c.vocab_size * c.d_model, init: 'gaussian', std: init_std });
    for (let l = 0; l < c.n_layers; l++) {
        const lbl = (k) => `L${l}.${k}`;
        dense.push({ label: lbl('wq'), size: c.d_model * c.d_model, init: 'gaussian', std: init_std });
        dense.push({ label: lbl('wk'), size: c.d_model * c.kv_dim,  init: 'gaussian', std: init_std });
        dense.push({ label: lbl('wv'), size: c.d_model * c.kv_dim,  init: 'gaussian', std: init_std });
        dense.push({ label: lbl('wo'), size: c.d_model * c.d_model, init: 'gaussian', std: residual_std });
        if (c.activation === 'swiglu') {
            dense.push({ label: lbl('w_gate'), size: c.d_model * c.d_ff,  init: 'gaussian', std: init_std });
            dense.push({ label: lbl('w_up'),   size: c.d_model * c.d_ff,  init: 'gaussian', std: init_std });
            dense.push({ label: lbl('w_down'), size: c.d_ff   * c.d_model, init: 'gaussian', std: residual_std });
        } else {
            dense.push({ label: lbl('w1'), size: c.d_model * c.d_ff,  init: 'gaussian', std: init_std });
            dense.push({ label: lbl('w2'), size: c.d_ff   * c.d_model, init: 'gaussian', std: residual_std });
        }
    }

    // ── No-wd block (RMSNorm γ) ──
    for (let l = 0; l < c.n_layers; l++) {
        noWd.push({ label: `L${l}.attn_norm_w`, size: c.d_model, init: 'ones' });
        noWd.push({ label: `L${l}.ffn_norm_w`,  size: c.d_model, init: 'ones' });
    }
    noWd.push({ label: 'final_norm_w', size: c.d_model, init: 'ones' });

    const entries = [];
    let cursor = 0;
    const push = (p, apply_wd) => {
        entries.push({ ...p, offset: cursor, apply_wd });
        cursor += p.size;
    };
    const wd_offset = cursor;
    for (const p of dense) push(p, true);
    const wd_size = cursor - wd_offset;
    const no_wd_offset = cursor;
    for (const p of noWd) push(p, false);
    const no_wd_size = cursor - no_wd_offset;

    const byLabel = new Map(entries.map(e => [e.label, e]));
    return {
        entries,
        wd_offset, wd_size,
        no_wd_offset, no_wd_size,
        total_size: cursor,
        find: (label) => {
            const e = byLabel.get(label);
            if (!e) throw new Error(`unknown param label "${label}"`);
            return e;
        },
    };
}
