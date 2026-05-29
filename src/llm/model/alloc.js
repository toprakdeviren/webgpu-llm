/**
 * model/alloc.js — buffer allocation for weights, activations, and backward state.
 *
 * Methods exported here are mixed into Model.prototype via Object.assign in
 * model.js, so they retain `this` access to engine / cfg / weights / etc.
 *
 *   allocate              — mega_w + per-param sub-range descriptors + (optional) f16 mirrors
 *   _weightPairs          — flat list of (master, f16Key, owner) triples for cast iteration
 *   _allocF16Weights      — allocate per-tensor f16 mirrors (mixed precision only)
 *   _refreshF16Weights    — cast f32 master → f16 mirror after each optimizer step
 *   allocActivations      — every per-step scratch (Q/K/V, x_norm, hidden, logits, …) + uniforms
 *   allocBackward         — mega_g/m/v + per-param sub-range descriptors + activation grads + bwd uniforms
 *   _fillZero             — convenience wrapper over the fill_zero kernel
 */

import { dispatch1D } from '../engine.js';
import { log } from '../../log.js';
import { F32, gaussianFill, uniformFill, u32buf, f32buf,
         subRange, subRangeF16, computeParamLayout } from './layout.js';

export function allocate(seedBase = 1337) {
    const c = this.cfg;
    const e = this.engine;
    let seed = seedBase;
    const next = () => (seed = (seed * 1103515245 + 12345) >>> 0);

    const layout = computeParamLayout(c);
    this.paramLayout = layout;

    // Single fp32 master-weight buffer; per-param weights are sub-range
    // descriptors over it. Forward/backward kernels bind these as if they
    // were independent buffers (engine.bind passes the descriptor through).
    const mega_w = e.storage(layout.total_size * F32, 'mega_w');
    this._megaW = mega_w;

    // Initialize each param at its offset.
    for (const entry of layout.entries) {
        const fill = entry.init === 'ones'
            ? uniformFill(entry.size, 1.0)
            : gaussianFill(entry.size, entry.std, next());
        e.write(mega_w, fill, entry.offset * F32);
    }

    // Build the weights tree of sub-range descriptors. Same shape as
    // before (w.tok_emb, w.layers[l].wq, etc.) so call sites stay put.
    const w = { layers: [] };
    const sr = (label) => {
        const ent = layout.find(label);
        return subRange(mega_w, ent.offset, ent.size);
    };

    w.tok_emb = sr('tok_emb');
    for (let l = 0; l < c.n_layers; l++) {
        const L = {
            attn_norm_w: sr(`L${l}.attn_norm_w`),
            wq: sr(`L${l}.wq`),
            wk: sr(`L${l}.wk`),
            wv: sr(`L${l}.wv`),
            wo: sr(`L${l}.wo`),
            ffn_norm_w: sr(`L${l}.ffn_norm_w`),
        };
        if (c.activation === 'swiglu') {
            L.w_gate = sr(`L${l}.w_gate`);
            L.w_up   = sr(`L${l}.w_up`);
            L.w_down = sr(`L${l}.w_down`);
        } else {
            L.w1 = sr(`L${l}.w1`);
            L.w2 = sr(`L${l}.w2`);
        }
        w.layers.push(L);
    }
    w.final_norm_w = sr('final_norm_w');
    this.weights = w;

    // Mixed precision: allocate f16 forward weights alongside the f32
    // master copy. Master stays the source of truth for AdamW; forward
    // kernels read the f16 mirror (refreshed after every optimizer step).
    // shader-f16 is a hard engine requirement, so no support check needed.
    if (c.precision === 'mixed') {
        this._allocF16Weights();
        this._refreshF16Weights();
    }
}

/** (master, f16Key, owner, label, size) triples for every weight that needs an
 * f16 mirror. `label` matches paramLayout entry labels — used to look up each
 * mirror's offset inside mega_w16. */
export function _weightPairs() {
    const c = this.cfg;
    const w = this.weights;
    const pairs = [
        { master: w.tok_emb,       f16Key: 'tok_emb_f16',       label: 'tok_emb',      size: c.vocab_size * c.d_model, owner: w },
        { master: w.final_norm_w,  f16Key: 'final_norm_w_f16',  label: 'final_norm_w', size: c.d_model,                owner: w },
    ];
    for (let i = 0; i < w.layers.length; i++) {
        const L = w.layers[i];
        const lbl = (k) => `L${i}.${k}`;
        pairs.push({ master: L.attn_norm_w, f16Key: 'attn_norm_w_f16', label: lbl('attn_norm_w'), size: c.d_model,             owner: L });
        pairs.push({ master: L.wq,          f16Key: 'wq_f16',          label: lbl('wq'),          size: c.d_model * c.d_model, owner: L });
        pairs.push({ master: L.wk,          f16Key: 'wk_f16',          label: lbl('wk'),          size: c.d_model * c.kv_dim,  owner: L });
        pairs.push({ master: L.wv,          f16Key: 'wv_f16',          label: lbl('wv'),          size: c.d_model * c.kv_dim,  owner: L });
        pairs.push({ master: L.wo,          f16Key: 'wo_f16',          label: lbl('wo'),          size: c.d_model * c.d_model, owner: L });
        pairs.push({ master: L.ffn_norm_w,  f16Key: 'ffn_norm_w_f16',  label: lbl('ffn_norm_w'),  size: c.d_model,             owner: L });
        if (c.activation === 'swiglu') {
            pairs.push({ master: L.w_gate, f16Key: 'w_gate_f16', label: lbl('w_gate'), size: c.d_model * c.d_ff, owner: L });
            pairs.push({ master: L.w_up,   f16Key: 'w_up_f16',   label: lbl('w_up'),   size: c.d_model * c.d_ff, owner: L });
            pairs.push({ master: L.w_down, f16Key: 'w_down_f16', label: lbl('w_down'), size: c.d_ff * c.d_model, owner: L });
        } else {
            pairs.push({ master: L.w1, f16Key: 'w1_f16', label: lbl('w1'), size: c.d_model * c.d_ff, owner: L });
            pairs.push({ master: L.w2, f16Key: 'w2_f16', label: lbl('w2'), size: c.d_ff * c.d_model, owner: L });
        }
    }
    return pairs;
}

/**
 * Allocate one mega_w16 buffer (mirror of mega_w, half the bytes) and expose
 * each per-param f16 mirror as a sub-range view. Drops 110 standalone f16
 * buffers; collapses the post-step cast loop into a single dispatch fused into
 * adamw_update_f16 (see optim.js).
 *
 * Alignment: each sub-range byte offset must satisfy
 * minStorageBufferOffsetAlignment (256 B). entry.offset is in elements, so
 * fp16 byte offset = entry.offset × 2 → entry.offset must be a multiple of
 * 128. Layout naturally satisfies this when d_model % 128 == 0 (every config
 * we ship); we assert defensively to fail loudly on a future tiny config.
 */
export function _allocF16Weights() {
    const e = this.engine;
    const layout = this.paramLayout;
    const mega_w16 = e.storage(layout.total_size * 2, 'mega_w16');
    this._megaW16 = mega_w16;
    for (const p of this._weightPairs()) {
        const ent = layout.find(p.label);
        if ((ent.offset * 2) % 256 !== 0) {
            throw new Error(`f16 mirror alignment for ${p.label}: byte offset ${ent.offset * 2} is not 256-aligned. Mixed precision needs every param offset (in elements) divisible by 128 — usually means d_model must be a multiple of 128.`);
        }
        p.owner[p.f16Key] = subRangeF16(mega_w16, ent.offset, ent.size);
    }
}

/**
 * Cast f32 master into f16 mirror (mega_w → mega_w16) in a single dispatch.
 * Only used at allocate-time bootstrap; per-step refresh is fused into
 * adamw_update_f16.
 */
export function _refreshF16Weights() {
    const e = this.engine;
    const dev = e.device;
    const pl = e.pipelines;
    const U = this.uniforms ?? {};
    const N = this.paramLayout.total_size;

    const key = `_sz_${N}`;
    if (!U[key]) {
        const u = e.uniform(16, key);
        e.write(u, new Uint32Array([N]));
        U[key] = u;
    }

    const enc = dev.createCommandEncoder({ label: 'f16_refresh' });
    const pass = enc.beginComputePass({ label: 'f16_refresh' });
    pass.setPipeline(pl['cast_f32_to_f16']);
    pass.setBindGroup(0, e.bind('cast_f32_to_f16', [this._megaW, this._megaW16, U[key]]));
    dispatch1D(pass, Math.ceil(N / 256));
    pass.end();
    dev.queue.submit([enc.finish()]);

    // Persist size uniforms — allocBackward reuses them.
    if (!this.uniforms) this.uniforms = U;
    else for (const k of Object.keys(U)) this.uniforms[k] = U[k];
}

// ─── Activation buffers (for one forward pass at this seq_len) ──

export function allocActivations() {
    const c = this.cfg;
    const e = this.engine;
    const S = c.seq_len;
    const D = c.d_model;
    // attention forward + backward both stream K-blocks via online softmax;
    // workgroup memory is O(WG + head_dim), independent of seq_len. No cap.
    const KV = c.kv_dim;
    const F = c.d_ff;
    const V = c.vocab_size;
    const H = c.n_heads;

    // Activation checkpointing: when c.gradCheckpoint=true, allocate a single
    // shared scratch struct for per-layer intermediates (Q/K/V, attn_out,
    // x_norm_*, gate/up/hidden, etc.) and ALIAS every layer's slot to it.
    // Only x_post_ffn stays unique per layer — that's the layer-to-layer
    // link. Backward recomputes the layer forward into the scratch right
    // before reading it. Memory: ~83% activation reduction (S=512 / D=512
    // / F=2048 / 8 layers: 168 MB → 29 MB). Cost: backward dispatches +50%
    // (the recompute pass).
    const useGradCkpt = c.gradCheckpoint === true;
    // Per-layer activation cost (S × {D, KV, F} × 4B). Logged below so the
    // browser console makes it obvious whether gradCheckpoint actually
    // reduced the budget.
    const perLayerMB = (S * D * 4 * 6 + S * KV * 4 * 2 + S * c.d_ff * 4 * 3 + S * c.n_heads * 4) / (1024 * 1024);
    const totalActMB = useGradCkpt
        ? (perLayerMB + c.n_layers * (S * D * 4) / (1024 * 1024))   // shared scratch + per-layer x_post_ffn
        : (perLayerMB * c.n_layers);
    log(`[alloc] gradCheckpoint=${useGradCkpt} · activations≈${totalActMB.toFixed(1)} MB (per-layer=${perLayerMB.toFixed(1)} MB × ${useGradCkpt ? '1 shared' : c.n_layers + ' layers'})`);

    const a = {};
    a.tokens   = e.storage(S * 4, 'tokens');                  // u32
    a.targets  = e.storage(S * 4, 'targets');                 // u32
    a.seg      = e.storage(S * 4, 'seg');                     // u32: per-pos doc-start (cross-doc mask)
    a.x_emb    = e.storage(S * D * F32, 'x_emb');

    let scratch = null;
    if (useGradCkpt) {
        scratch = {
            x_norm_attn: e.storage(S * D * F32, 'sc.x_norm_attn'),
            rms_attn:    e.storage(S * F32,     'sc.rms_attn'),
            q:           e.storage(S * D  * F32, 'sc.q'),
            k:           e.storage(S * KV * F32, 'sc.k'),
            v:           e.storage(S * KV * F32, 'sc.v'),
            attn_out:    e.storage(S * D * F32, 'sc.attn_out'),
            lse:         e.storage(S * H * F32, 'sc.lse'),
            x_post_attn: e.storage(S * D * F32, 'sc.x_post_attn'),
            x_norm_ffn:  e.storage(S * D * F32, 'sc.x_norm_ffn'),
            rms_ffn:     e.storage(S * F32,     'sc.rms_ffn'),
        };
        if (c.activation === 'swiglu') {
            scratch.gate   = e.storage(S * F * F32, 'sc.gate');
            scratch.up     = e.storage(S * F * F32, 'sc.up');
            scratch.hidden = e.storage(S * F * F32, 'sc.hidden');
        } else {
            scratch.pre_gelu = e.storage(S * F * F32, 'sc.pre_gelu');
            scratch.hidden   = e.storage(S * F * F32, 'sc.hidden');
        }
        a.scratch = scratch;
    }

    a.layers = [];
    for (let l = 0; l < c.n_layers; l++) {
        const L = {};
        if (useGradCkpt) {
            // Aliases — all layers share the same scratch buffers.
            L.x_norm_attn = scratch.x_norm_attn;
            L.rms_attn    = scratch.rms_attn;
            L.q = scratch.q;
            L.k = scratch.k;
            L.v = scratch.v;
            L.attn_out = scratch.attn_out;
            L.lse      = scratch.lse;
            L.x_post_attn = scratch.x_post_attn;
            L.x_norm_ffn  = scratch.x_norm_ffn;
            L.rms_ffn     = scratch.rms_ffn;
            if (c.activation === 'swiglu') {
                L.gate   = scratch.gate;
                L.up     = scratch.up;
                L.hidden = scratch.hidden;
            } else {
                L.pre_gelu = scratch.pre_gelu;
                L.hidden   = scratch.hidden;
            }
        } else {
            L.x_norm_attn = e.storage(S * D * F32, `L${l}.x_norm_attn`);
            L.rms_attn    = e.storage(S * F32,     `L${l}.rms_attn`);
            L.q = e.storage(S * D  * F32, `L${l}.q`);
            L.k = e.storage(S * KV * F32, `L${l}.k`);
            L.v = e.storage(S * KV * F32, `L${l}.v`);
            L.attn_out = e.storage(S * D * F32, `L${l}.attn_out`); // softmax(QK^T)V
            L.lse      = e.storage(S * H * F32, `L${l}.lse`);
            L.x_post_attn = e.storage(S * D * F32, `L${l}.x_post_attn`);
            L.x_norm_ffn = e.storage(S * D * F32, `L${l}.x_norm_ffn`);
            L.rms_ffn    = e.storage(S * F32,     `L${l}.rms_ffn`);
            if (c.activation === 'swiglu') {
                L.gate   = e.storage(S * F * F32, `L${l}.gate`);
                L.up     = e.storage(S * F * F32, `L${l}.up`);
                L.hidden = e.storage(S * F * F32, `L${l}.hidden`);
            } else {
                L.pre_gelu = e.storage(S * F * F32, `L${l}.pre_gelu`);
                L.hidden   = e.storage(S * F * F32, `L${l}.hidden`);
            }
        }
        L.x_post_ffn = e.storage(S * D * F32, `L${l}.x_post_ffn`);
        a.layers.push(L);
    }

    a.x_final     = e.storage(S * D * F32, 'x_final');
    a.rms_final   = e.storage(S * F32,     'rms_final');
    // logits doubles as dLogits — cross_entropy writes in-place after the
    // softmax pass. Saves S*V*F32 (32 MB at S=512, V=16384).
    a.logits      = e.storage(S * V * F32, 'logits');
    a.losses      = e.storage(S * F32,     'losses');
    a.loss_sum    = e.storage(F32,         'loss_sum');

    this.activations = a;

    // ─── Pre-build uniform buffers we reuse every forward pass ──
    const U = {};
    U.embed_dims = e.uniform(16, 'embed_dims');
    e.write(U.embed_dims, u32buf(S, D, V, 0));

    U.norm_dims = e.uniform(16, 'norm_dims');
    e.write(U.norm_dims, u32buf(S, D, 0, 0));
    U.norm_params = e.uniform(16, 'norm_params');
    e.write(U.norm_params, f32buf(c.rms_eps, 0, 0, 0));

    U.matmul_q = e.uniform(16, 'mm_q');  e.write(U.matmul_q, u32buf(S, D, D, 0));
    U.matmul_k = e.uniform(16, 'mm_k');  e.write(U.matmul_k, u32buf(S, KV, D, 0));
    U.matmul_v = e.uniform(16, 'mm_v');  e.write(U.matmul_v, u32buf(S, KV, D, 0));
    U.matmul_o = e.uniform(16, 'mm_o');  e.write(U.matmul_o, u32buf(S, D, D, 0));

    if (c.activation === 'swiglu') {
        U.matmul_gate = e.uniform(16, 'mm_gate'); e.write(U.matmul_gate, u32buf(S, F, D, 0));
        U.matmul_up   = e.uniform(16, 'mm_up');   e.write(U.matmul_up,   u32buf(S, F, D, 0));
        U.matmul_down = e.uniform(16, 'mm_down'); e.write(U.matmul_down, u32buf(S, D, F, 0));
        U.act_n = e.uniform(16, 'act_n'); e.write(U.act_n, u32buf(S * F));
    } else {
        U.matmul_w1 = e.uniform(16, 'mm_w1'); e.write(U.matmul_w1, u32buf(S, F, D, 0));
        U.matmul_w2 = e.uniform(16, 'mm_w2'); e.write(U.matmul_w2, u32buf(S, D, F, 0));
        U.act_n = e.uniform(16, 'act_n'); e.write(U.act_n, u32buf(S * F));
    }

    U.rope_q_dims = e.uniform(16, 'rope_q_dims');
    e.write(U.rope_q_dims, u32buf(S, c.n_heads, c.head_dim, 0));   // pos_offset = 0
    U.rope_k_dims = e.uniform(16, 'rope_k_dims');
    e.write(U.rope_k_dims, u32buf(S, c.n_kv_heads, c.head_dim, 0));
    U.rope_params = e.uniform(16, 'rope_params');
    e.write(U.rope_params, f32buf(10000.0, 0, 0, 0));

    const inv_sqrt_hd = 1.0 / Math.sqrt(c.head_dim);
    U.attn_dims = e.uniform(16, 'attn_dims');
    e.write(U.attn_dims, u32buf(S, c.n_heads, c.n_kv_heads, c.head_dim));
    U.attn_params = e.uniform(16, 'attn_params');
    e.write(U.attn_params, f32buf(inv_sqrt_hd, 0, 0, 0));

    U.lm_head = e.uniform(16, 'mm_lmhead'); e.write(U.lm_head, u32buf(S, V, D, 0));

    U.ce_dims = e.uniform(16, 'ce_dims'); e.write(U.ce_dims, u32buf(S, V, 0, 0));
    U.ce_params = e.uniform(16, 'ce_params'); // inv_norm filled per step
    U.sum_n = e.uniform(16, 'sum_n'); e.write(U.sum_n, u32buf(S));

    U.add_n = e.uniform(16, 'add_n'); e.write(U.add_n, u32buf(S * D));
    U.add_alpha = e.uniform(16, 'add_alpha'); e.write(U.add_alpha, f32buf(1.0));

    this.uniforms = U;
    this.allocated = true;
}

// ─── Backward + optimizer state ─────────────────────────────

/**
 * Allocate gradient buffers (mirroring weights), AdamW state buffers
 * (m, v), activation gradient buffers, and the additional uniform
 * buffers needed by backward + step.
 */
export function allocBackward() {
    if (!this.allocated) throw new Error('allocActivations() must run before allocBackward()');
    if (this.bwdInit) return;

    const c = this.cfg;
    const e = this.engine;
    const S = c.seq_len;
    const D = c.d_model;
    const KV = c.kv_dim;
    const F = c.d_ff;
    const V = c.vocab_size;

    // ── Weight gradient + AdamW (m, v) buffers ──
    // Mega-buffer layout: g, m, v are sub-ranges into single contiguous
    // buffers. allocate() already laid out weights the same way, so
    // mega_g[offset..offset+size) corresponds to mega_w[offset..offset+size).
    // The wd=true block runs from offset 0 to wd_size; wd=false runs after.
    // Forward/backward bind sub-range descriptors as if they were
    // independent buffers — kernels are unchanged. The optimizer step
    // collapses 74 per-tensor dispatches into 2 sub-range dispatches.
    //
    // 8-bit optimizer keeps per-tensor packed state (m_packed/v_packed/
    // *_scale) as individual buffers — that path stays on the per-param
    // dispatch loop, since packing requires per-tensor block alignment.
    const layout = this.paramLayout;
    if (!layout) throw new Error('paramLayout missing — allocate() must run first');

    const totalBytes = layout.total_size * F32;
    const mega_g = e.storage(totalBytes, 'mega_g');
    const mega_m = e.storage(totalBytes, 'mega_m');
    const mega_v = e.storage(totalBytes, 'mega_v');
    const zeros  = new Float32Array(layout.total_size);
    e.write(mega_g, zeros);
    e.write(mega_m, zeros);
    e.write(mega_v, zeros);
    this._megaG = mega_g;
    this._megaM = mega_m;
    this._megaV = mega_v;

    const useInt8 = c.optimizer === '8bit';
    const BLOCK = 256;
    const params = [];
    const grads = { layers: [] };
    const adam  = { layers: [] };
    const W = this.weights;

    // Build params + grad/adam refs in storage order (this.params order
    // matches forward iteration so existing per-param code paths still
    // work; multi-tensor dispatch reads layout.{wd,no_wd}_{offset,size}).
    const sr = (megaBuf, ent) => subRange(megaBuf, ent.offset, ent.size);
    const find = (label) => layout.find(label);

    const register = (wRef, label) => {
        const ent = find(label);
        const g = sr(mega_g, ent);
        const m = sr(mega_m, ent);
        const v = sr(mega_v, ent);
        const entry = {
            w: wRef, g, m, v,
            size: ent.size,
            label,
            apply_wd: ent.apply_wd,
            offset: ent.offset,
        };
        if (useInt8) {
            const nBlocks  = Math.ceil(ent.size / BLOCK);
            const packedN  = nBlocks * (BLOCK / 4);
            const m_packed = e.storage(packedN * F32, `m8_${label}`);
            const v_packed = e.storage(packedN * F32, `v8_${label}`);
            const m_scale  = e.storage(nBlocks * F32, `ms_${label}`);
            const v_scale  = e.storage(nBlocks * F32, `vs_${label}`);
            e.write(m_packed, new Uint32Array(packedN));
            e.write(v_packed, new Uint32Array(packedN));
            const ones = new Float32Array(nBlocks).fill(1.0);
            e.write(m_scale, ones);
            e.write(v_scale, ones);
            entry.m_packed = m_packed;
            entry.v_packed = v_packed;
            entry.m_scale  = m_scale;
            entry.v_scale  = v_scale;
            entry.nBlocks  = nBlocks;
        }
        params.push(entry);
        return { g, m, v };
    };

    const tok = register(W.tok_emb, 'tok_emb');
    grads.tok_emb = tok.g; adam.tok_emb_m = tok.m; adam.tok_emb_v = tok.v;

    for (let l = 0; l < c.n_layers; l++) {
        const Wl = W.layers[l];
        const gL = {}; const aL = {};
        const add = (key) => {
            const p = register(Wl[key], `L${l}.${key}`);
            gL[key] = p.g; aL[`${key}_m`] = p.m; aL[`${key}_v`] = p.v;
        };
        add('attn_norm_w');
        add('wq');
        add('wk');
        add('wv');
        add('wo');
        add('ffn_norm_w');
        if (c.activation === 'swiglu') {
            add('w_gate');
            add('w_up');
            add('w_down');
        } else {
            add('w1');
            add('w2');
        }
        grads.layers.push(gL);
        adam.layers.push(aL);
    }
    const fn = register(W.final_norm_w, 'final_norm_w');
    grads.final_norm_w = fn.g;
    adam.final_norm_w_m = fn.m;
    adam.final_norm_w_v = fn.v;

    this.grads = grads;
    this.adam = adam;
    this.params = params;

    // ── Activation gradient buffers (shared across layers) ──
    // Note: dLogits lives inside a.logits — CE writes it in-place during
    // forward, backward reads it from a.logits directly.
    const ag = {};
    ag.dx_final     = e.storage(S * D * F32, 'dx_final');
    ag.dx_buf       = e.storage(S * D * F32, 'dx_buf');         // flows layer-to-layer
    ag.dx_pa_main   = e.storage(S * D * F32, 'dx_pa_main');
    ag.dx_norm_attn = e.storage(S * D * F32, 'dx_norm_attn');
    ag.dx_norm_ffn  = e.storage(S * D * F32, 'dx_norm_ffn');
    ag.dattn_out    = e.storage(S * D * F32, 'dattn_out');
    ag.dQ           = e.storage(S * D  * F32, 'dQ');
    ag.dK           = e.storage(S * KV * F32, 'dK');
    ag.dV           = e.storage(S * KV * F32, 'dV');
    // Attention backward (short path) scratch: P[s,h,j] and
    // dS[s,h,j] = scale·P·(dP−D), populated by attention_backward_short
    // and consumed by attention_backward_short_dKdV. Layout:
    // idx = s · n_heads · seq_len + h · seq_len + j. Shared across
    // layers (each layer's backward overwrites before dKdV reads).
    // 8 MB each at S=512, n_heads=8 — replaces the old atomic-CAS
    // dK/dV scatter, which was ~1024-way contended under GQA.
    ag.attn_P_scratch  = e.storage(S * c.n_heads * S * F32, 'attn_P_scratch');
    ag.attn_dS_scratch = e.storage(S * c.n_heads * S * F32, 'attn_dS_scratch');
    ag.dhidden      = e.storage(S * F * F32, 'dhidden');
    if (c.activation === 'swiglu') {
        ag.dgate = e.storage(S * F * F32, 'dgate');
        ag.dup   = e.storage(S * F * F32, 'dup');
    } else {
        ag.dpre_gelu = e.storage(S * F * F32, 'dpre_gelu');
    }
    // Optimizer scratch
    ag.norm_sq    = e.storage(F32, 'grad_norm_sq');
    ag.grad_stats = e.storage(2 * F32, 'grad_stats');

    this.actGrads = ag;

    // ── Additional uniforms for backward + optimizer ──
    const U = this.uniforms;

    // matmul / matmul_t dim triplets (M, N, K) used in backward:
    U.mm_t_s_d_d  = e.uniform(16, 'mm_t_s_d_d');  e.write(U.mm_t_s_d_d,  u32buf(S, D, D, 0));
    U.mm_t_s_d_f  = e.uniform(16, 'mm_t_s_d_f');  e.write(U.mm_t_s_d_f,  u32buf(S, D, F, 0));
    U.mm_t_s_f_d  = e.uniform(16, 'mm_t_s_f_d');  e.write(U.mm_t_s_f_d,  u32buf(S, F, D, 0));
    U.mm_t_s_d_kv = e.uniform(16, 'mm_t_s_d_kv'); e.write(U.mm_t_s_d_kv, u32buf(S, D, KV, 0));
    U.mm_t_s_d_v  = e.uniform(16, 'mm_t_s_d_v');  e.write(U.mm_t_s_d_v,  u32buf(S, D, V, 0));

    // matmul_at uniforms (dim layout = (K, N, M)):
    U.mm_at_d_d_s  = e.uniform(16, 'mm_at_d_d_s');  e.write(U.mm_at_d_d_s,  u32buf(D, D, S, 0));
    U.mm_at_d_kv_s = e.uniform(16, 'mm_at_d_kv_s'); e.write(U.mm_at_d_kv_s, u32buf(D, KV, S, 0));
    U.mm_at_v_d_s  = e.uniform(16, 'mm_at_v_d_s');  e.write(U.mm_at_v_d_s,  u32buf(V, D, S, 0));
    U.mm_at_d_f_s  = e.uniform(16, 'mm_at_d_f_s'); e.write(U.mm_at_d_f_s, u32buf(D, F, S, 0));
    U.mm_at_f_d_s  = e.uniform(16, 'mm_at_f_d_s'); e.write(U.mm_at_f_d_s, u32buf(F, D, S, 0));

    // Optimizer hyperparam uniforms — values written in step()
    // Two hp uniforms because a single buffer can't hold both wd=full and
    // wd=0 in the same command submission (queue ordering would clobber).
    U.adam_hp        = e.uniform(16, 'adam_hp');        // (lr, b1, b2, wd) — dense matrices
    U.adam_hp_no_wd  = e.uniform(16, 'adam_hp_no_wd');  // (lr, b1, b2, 0)  — RMSNorm γ
    U.adam_bias      = e.uniform(16, 'adam_bias');      // (b1_t, b2_t, eps, _)
    U.adam_size      = e.uniform(16, 'adam_size');      // u32 (per-param size)
    U.adam_clip      = e.uniform(16, 'adam_clip');      // f32 max_grad_norm
    U.accum_scale    = e.uniform(16, 'accum_scale');    // f32 1/accumSteps

    this.bwdInit = true;
}

/** Tiny helper: zero `nElems` floats of `buf` via the fill_zero kernel. */
export function _fillZero(pass, buf, nElems) {
    const e = this.engine;
    const pl = e.pipelines;
    // We need a uniform with `n`. Cache by size in this.uniforms via key `_fz_<n>`.
    if (!this.uniforms[`_fz_${nElems}`]) {
        const u = e.uniform(16, `_fz_${nElems}`);
        e.write(u, new Uint32Array([nElems]));
        this.uniforms[`_fz_${nElems}`] = u;
    }
    const u = this.uniforms[`_fz_${nElems}`];
    const pipeline = pl['fill_zero'];
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, e.bind('fill_zero', [buf, u]));
    dispatch1D(pass, Math.ceil(nElems / 256));
}
