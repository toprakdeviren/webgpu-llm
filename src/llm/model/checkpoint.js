/**
 * model/checkpoint.js — weight + optimizer state serialization, plus destroy().
 *
 *   exportWeights         — read every weight tensor back to CPU, in
 *                           this.params order.
 *   importWeights         — write a name→data map back into the right
 *                           sub-range of mega_w.
 *   exportOptimizerState  — read AdamW (m, v) state. For 8-bit also
 *                           returns packed state (mp/vp/ms/vs).
 *   importOptimizerState  — restore m/v (and packed state if 8-bit).
 *   setStepCount          — bump-restore the step counter from a checkpoint.
 *   destroy               — release every GPUBuffer this Model owns.
 *
 * Sub-range descriptors (from the mega-buffer split) need an offset-aware
 * read/write — bufOf/offsetOf unwrap them transparently.
 */

import { F32, bufOf, offsetOf } from './layout.js';

/**
 * Read every weight tensor back to the CPU. Returns an array of
 * `{ name, data: Float32Array }` ordered to match `this.params`.
 * AdamW state (m, v) and gradients are NOT exported — saving them
 * would double file size and they're recoverable as zeros.
 */
export async function exportWeights() {
    if (!this.params) throw new Error('exportWeights() before allocBackward()');
    // p.w is a sub-range descriptor over mega_w; engine.read takes a
    // GPUBuffer + byte offset, so unwrap.
    const out = [];
    for (const p of this.params) {
        const buf = await this.engine.read(bufOf(p.w), p.size * F32, offsetOf(p.w));
        out.push({ name: p.label, data: new Float32Array(buf) });
    }
    return out;
}

/**
 * Write tensors back into weight buffers. `tensors` is an array of
 * `{ name, data: Float32Array }`. Names must match the labels used
 * in allocate()/allocBackward(), and sizes must match exactly.
 * Order doesn't matter — we look up by name.
 */
export function importWeights(tensors) {
    if (!this.params) throw new Error('importWeights() before allocBackward()');
    const byName = new Map(tensors.map(t => [t.name, t.data]));
    for (const p of this.params) {
        const data = byName.get(p.label);
        if (!data) throw new Error(`missing tensor "${p.label}" in checkpoint`);
        if (data.length !== p.size) {
            throw new Error(`size mismatch for "${p.label}": ${data.length} vs ${p.size}`);
        }
        this.engine.write(bufOf(p.w), data, offsetOf(p.w));
    }
}

/**
 * Read AdamW state (m, v) back to the CPU. For 8-bit optimizer also
 * returns m_packed/v_packed (u32) and m_scale/v_scale (f32).
 *
 * Names use prefix:label so the importer can look them up with O(1).
 * Returned shape: [{ name, dtype: 'f32'|'u32', size, data }, ...]
 */
export async function exportOptimizerState() {
    if (!this.params) throw new Error('exportOptimizerState() before allocBackward()');
    const useInt8 = this.cfg.optimizer === '8bit';
    const out = [];
    for (const p of this.params) {
        const mb = await this.engine.read(bufOf(p.m), p.size * F32, offsetOf(p.m));
        const vb = await this.engine.read(bufOf(p.v), p.size * F32, offsetOf(p.v));
        out.push({ name: `m:${p.label}`, dtype: 'f32', size: p.size, data: new Float32Array(mb) });
        out.push({ name: `v:${p.label}`, dtype: 'f32', size: p.size, data: new Float32Array(vb) });
        if (useInt8) {
            const packedN = p.nBlocks * 64;             // 256 / 4 = 64 u32 per block
            const mpb = await this.engine.read(p.m_packed, packedN * F32);
            const vpb = await this.engine.read(p.v_packed, packedN * F32);
            const msb = await this.engine.read(p.m_scale, p.nBlocks * F32);
            const vsb = await this.engine.read(p.v_scale, p.nBlocks * F32);
            out.push({ name: `mp:${p.label}`, dtype: 'u32', size: packedN, data: new Uint32Array(mpb) });
            out.push({ name: `vp:${p.label}`, dtype: 'u32', size: packedN, data: new Uint32Array(vpb) });
            out.push({ name: `ms:${p.label}`, dtype: 'f32', size: p.nBlocks, data: new Float32Array(msb) });
            out.push({ name: `vs:${p.label}`, dtype: 'f32', size: p.nBlocks, data: new Float32Array(vsb) });
        }
    }
    return out;
}

/**
 * Restore AdamW state from a list of tensors produced by
 * exportOptimizerState(). `kind` must match cfg.optimizer — converting
 * between fp32 and 8-bit optimizer state is lossy and not supported here;
 * mismatch throws so the caller can fall back to a cold start.
 */
export function importOptimizerState(tensors, kind) {
    if (!this.params) throw new Error('importOptimizerState() before allocBackward()');
    if (kind !== this.cfg.optimizer) {
        throw new Error(`optimizer kind mismatch: saved=${kind}, current=${this.cfg.optimizer}`);
    }
    const byName = new Map(tensors.map(t => [t.name, t.data]));
    const useInt8 = kind === '8bit';
    for (const p of this.params) {
        const m = byName.get(`m:${p.label}`);
        const v = byName.get(`v:${p.label}`);
        if (!m || !v) throw new Error(`missing optim tensor for "${p.label}"`);
        if (m.length !== p.size || v.length !== p.size) {
            throw new Error(`optim size mismatch for "${p.label}"`);
        }
        this.engine.write(bufOf(p.m), m, offsetOf(p.m));
        this.engine.write(bufOf(p.v), v, offsetOf(p.v));
        if (useInt8) {
            const packedN = p.nBlocks * 64;
            const mp = byName.get(`mp:${p.label}`);
            const vp = byName.get(`vp:${p.label}`);
            const ms = byName.get(`ms:${p.label}`);
            const vs = byName.get(`vs:${p.label}`);
            if (!mp || !vp || !ms || !vs) throw new Error(`missing 8bit optim tensor for "${p.label}"`);
            if (mp.length !== packedN || vp.length !== packedN) {
                throw new Error(`packed optim size mismatch for "${p.label}"`);
            }
            if (ms.length !== p.nBlocks || vs.length !== p.nBlocks) {
                throw new Error(`scale optim size mismatch for "${p.label}"`);
            }
            this.engine.write(p.m_packed, mp);
            this.engine.write(p.v_packed, vp);
            this.engine.write(p.m_scale, ms);
            this.engine.write(p.v_scale, vs);
        }
    }
}

/** Restore the step counter from a checkpoint. */
export function setStepCount(n) { this._stepCount = n | 0; }

// ─── Cleanup ────────────────────────────────────────────────

export function destroy() {
    const destroy = (b) => b?.destroy?.();
    // Master fp32 + f16 mirror both live in single mega-buffers; per-param
    // refs are sub-range descriptors with no .destroy(). Destroy each mega
    // once.
    destroy(this._megaW);
    destroy(this._megaW16);
    // Same pattern for grad/m/v mega-buffers. Per-param 8-bit packed
    // state remains individual buffers and is destroyed via this.params.
    destroy(this._megaG);
    destroy(this._megaM);
    destroy(this._megaV);
    if (this.params) {
        for (const p of this.params) {
            destroy(p.m_packed); destroy(p.v_packed);
            destroy(p.m_scale); destroy(p.v_scale);
        }
    }
    if (this.activations) {
        for (const k of Object.keys(this.activations)) {
            const v = this.activations[k];
            if (Array.isArray(v)) {
                for (const L of v) for (const kk of Object.keys(L)) destroy(L[kk]);
            } else {
                destroy(v);
            }
        }
    }
    if (this.actGrads) {
        for (const k of Object.keys(this.actGrads)) destroy(this.actGrads[k]);
    }
    if (this.kvCache) {
        for (const L of this.kvCache.layers) { destroy(L.K); destroy(L.V); }
        for (const k of Object.keys(this.kvCache)) {
            if (k !== 'layers') destroy(this.kvCache[k]);
        }
    }
    if (this.uniforms) {
        for (const k of Object.keys(this.uniforms)) destroy(this.uniforms[k]);
    }
    this.weights = null;
    this.grads = null;
    this.adam = null;
    this.params = null;
    this.activations = null;
    this.actGrads = null;
    this.kvCache = null;
    this.uniforms = null;
    this.paramLayout = null;
    this._megaW = null;
    this._megaW16 = null;
    this._megaG = null;
    this._megaM = null;
    this._megaV = null;
    this.allocated = false;
    this.bwdInit = false;
}
