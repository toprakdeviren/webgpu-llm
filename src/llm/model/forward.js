/**
 * model/forward.js — forward pass: per-layer encoder + full forward+CE.
 *
 *   _encodeLayerForward — one transformer layer's dispatches into an active pass.
 *                         Reused by both forwardLoss() and the backward path's
 *                         gradient-checkpoint recompute.
 *   forwardLoss         — full embed → layers → final norm → tied lm_head → CE.
 *                         Returns the scalar loss (Promise<number>).
 *
 * Mixed precision (cfg.precision === 'mixed'): forward kernels read f16
 * weight mirrors maintained by step()/cast_f32_to_f16; the master fp32
 * weights stay the source of truth for backward + optimizer.
 */

import { dispatch1D, wgCount } from '../engine.js';
import { F32, f32buf } from './layout.js';

/**
 * Encode one layer's forward dispatches into the active compute pass.
 * Reads layer's input from `x_in_buf`, writes intermediates into the
 * layer's slots (a.layers[l].*) — which alias to shared scratch when
 * gradCheckpoint=true — and produces a.layers[l].x_post_ffn.
 *
 * @param {number} l  layer index
 * @param {GPUBuffer} x_in_buf  layer input (prev layer's x_post_ffn or x_emb)
 * @param {object} h  helpers from caller: { setAndDispatch, K_MM, K_MMR,
 *   K_RMS, fW, tile } — captured at the start of the encoding context.
 */
export function _encodeLayerForward(l, x_in_buf, h) {
    const c = this.cfg;
    const a = this.activations;
    const w = this.weights;
    const U = this.uniforms;
    const L = a.layers[l];
    const W = w.layers[l];
    const { setAndDispatch, K_MM, K_MMR, K_MMR_SW, K_RMS, fW, tile } = h;

    // RMSNorm(x_in) → x_norm_attn ; saves rms_attn
    setAndDispatch(K_RMS,
        [x_in_buf, fW(W, 'attn_norm_w'), L.x_norm_attn, L.rms_attn, U.norm_dims, U.norm_params],
        0, c.seq_len);

    // Q = x_norm @ Wq  (M=S, K=D, N=D)
    setAndDispatch(K_MM,
        [L.x_norm_attn, fW(W, 'wq'), L.q, U.matmul_q],
        0, tile(c.d_model), tile(c.seq_len));
    // K = x_norm @ Wk  (M=S, K=D, N=KV)
    setAndDispatch(K_MM,
        [L.x_norm_attn, fW(W, 'wk'), L.k, U.matmul_k],
        0, tile(c.kv_dim), tile(c.seq_len));
    // V = x_norm @ Wv  (M=S, K=D, N=KV)
    setAndDispatch(K_MM,
        [L.x_norm_attn, fW(W, 'wv'), L.v, U.matmul_v],
        0, tile(c.kv_dim), tile(c.seq_len));

    // RoPE on Q and K
    const half_pairs_q = (c.head_dim / 2) * c.n_heads * c.seq_len;
    const half_pairs_k = (c.head_dim / 2) * c.n_kv_heads * c.seq_len;
    setAndDispatch('rope_q', [L.q, U.rope_q_dims, U.rope_params], wgCount(half_pairs_q));
    setAndDispatch('rope_k', [L.k, U.rope_k_dims, U.rope_params], wgCount(half_pairs_k));

    // Attention forward — one workgroup per (query position, head).
    setAndDispatch('attention_forward',
        [L.q, L.k, L.v, L.attn_out, L.lse, U.attn_dims, U.attn_params, a.seg],
        0, c.seq_len, c.n_heads);

    // x_post_attn = attn_out @ Wo + x_in   (fused: matmul + residual)
    setAndDispatch(K_MMR,
        [L.attn_out, fW(W, 'wo'), x_in_buf, L.x_post_attn, U.matmul_o],
        0, tile(c.d_model), tile(c.seq_len));

    // RMSNorm(x_post_attn) → x_norm_ffn
    setAndDispatch(K_RMS,
        [L.x_post_attn, fW(W, 'ffn_norm_w'), L.x_norm_ffn, L.rms_ffn, U.norm_dims, U.norm_params],
        0, c.seq_len);

    if (c.activation === 'swiglu') {
        // gate = x_norm_ffn @ W_gate
        setAndDispatch(K_MM,
            [L.x_norm_ffn, fW(W, 'w_gate'), L.gate, U.matmul_gate],
            0, tile(c.d_ff), tile(c.seq_len));
        // up = x_norm_ffn @ W_up
        setAndDispatch(K_MM,
            [L.x_norm_ffn, fW(W, 'w_up'), L.up, U.matmul_up],
            0, tile(c.d_ff), tile(c.seq_len));
        // x_post_ffn = (silu(gate) * up) @ W_down + x_post_attn
        // Fused: A-tile of W_down matmul reads gate/up directly and computes
        // silu*up on the fly. The S×F `hidden` tensor is never materialized
        // (-1 dispatch, -2*S*F bytes RT vs the swiglu_combine + matmul_residual
        // pair). Backward analogue lives in matmul_at_swiglu_a — gate, up are
        // already saved for ffn_swiglu_backward, so no recompute is needed.
        setAndDispatch(K_MMR_SW,
            [L.gate, L.up, fW(W, 'w_down'), L.x_post_attn, L.x_post_ffn, U.matmul_down],
            0, tile(c.d_model), tile(c.seq_len));
    } else {
        // pre_gelu (=hidden initial) = x_norm_ffn @ W1
        setAndDispatch(K_MM,
            [L.x_norm_ffn, fW(W, 'w1'), L.pre_gelu, U.matmul_w1],
            0, tile(c.d_ff), tile(c.seq_len));
        // copy pre_gelu → hidden, then gelu_inplace(hidden)
        setAndDispatch('copy',
            [L.hidden, L.pre_gelu, U.act_n],
            wgCount(c.seq_len * c.d_ff));
        setAndDispatch('gelu_inplace',
            [L.hidden, U.act_n],
            wgCount(c.seq_len * c.d_ff));
        // x_post_ffn = hidden @ W2 + x_post_attn   (fused)
        setAndDispatch(K_MMR,
            [L.hidden, fW(W, 'w2'), L.x_post_attn, L.x_post_ffn, U.matmul_w2],
            0, tile(c.d_model), tile(c.seq_len));
    }
}

/**
 * Encode the full forward pass into a single command buffer.
 * Returns a Promise that resolves with the loss scalar.
 *
 * @param {object} [timings] optional accumulator. If provided,
 *   `timings.fwd_cpu_ms += encode time` and
 *   `timings.fwd_gpu_ms += await (GPU sync) time`.
 */
export async function forwardLoss(tokensU32, targetsU32, segU32 = null, timings = null, opts = {}) {
    if (!this.allocated) throw new Error('Model not allocated — call allocate() + allocActivations()');
    const _t0 = (timings != null) ? performance.now() : 0;
    const c = this.cfg;
    const a = this.activations;
    const w = this.weights;
    const U = this.uniforms;
    const e = this.engine;
    const dev = e.device;
    const pl = e.pipelines;

    if (tokensU32.length !== c.seq_len) {
        throw new Error(`tokens length ${tokensU32.length} != seq_len ${c.seq_len}`);
    }
    if (targetsU32.length !== c.seq_len) {
        throw new Error(`targets length ${targetsU32.length} != seq_len ${c.seq_len}`);
    }

    // Upload tokens + targets + per-step uniforms
    e.write(a.tokens, tokensU32);
    e.write(a.targets, targetsU32);
    // Cross-doc mask segment ids (per-pos document-start index). When the
    // caller passes null (decode prefill / predictLogitsAt — single document)
    // we upload zeros, which makes attention_forward pure causal. Cached so
    // repeated null calls don't reallocate.
    if (segU32 != null) {
        e.write(a.seg, segU32);
    } else {
        if (!this._segZero || this._segZero.length !== c.seq_len) {
            this._segZero = new Uint32Array(c.seq_len);
        }
        e.write(a.seg, this._segZero);
    }
    // Count valid targets for inv_norm (skip ignore_index = vocab_size+)
    let valid = 0;
    for (let i = 0; i < c.seq_len; i++) {
        if (targetsU32[i] < c.vocab_size) valid++;
    }
    const inv_norm = valid > 0 ? (1.0 / valid) : 0.0;
    const alpha    = c.label_smoothing ?? 0;
    const beta_zl  = c.z_loss          ?? 0;
    const inv_V    = 1.0 / c.vocab_size;
    e.write(U.ce_params, f32buf(inv_norm, alpha, beta_zl, inv_V));

    // Profile mode: each setAndDispatch opens its own compute pass with
    // timestampWrites; results are aggregated by kernel name and surfaced
    // via opts._profileResults. ~95 dispatches in a typical 8-layer fwd.
    const profile = opts.profile === true;
    const tp = profile ? e.beginTimestamps(120) : null;

    const enc = dev.createCommandEncoder({ label: 'forward' });
    const sharedPass = profile ? null : enc.beginComputePass({ label: 'forward' });

    const setAndDispatch = (kernel, bufs, totalWg, x = null, y = null, z = null) => {
        const pipeline = pl[kernel];
        if (!pipeline) throw new Error(`pipeline ${kernel} missing`);
        let pass;
        if (profile) {
            const slots = tp.next(kernel);
            pass = enc.beginComputePass({
                label: kernel,
                timestampWrites: {
                    querySet: tp.querySet,
                    beginningOfPassWriteIndex: slots.begin,
                    endOfPassWriteIndex: slots.end,
                },
            });
        } else {
            pass = sharedPass;
        }
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, e.bind(kernel, bufs));
        if (x !== null) pass.dispatchWorkgroups(x, y ?? 1, z ?? 1);
        else dispatch1D(pass, totalWg);
        if (profile) pass.end();
    };

    // 64×64 matmul output tile → ceil(N/64), ceil(M/64) workgroups.
    // Bumped from 32×32 along with the kernel rewrite (4×4 sub-tile per
    // thread, 16 register accumulators) — fewer dispatches, 2× the
    // arithmetic intensity inside the inner loop.
    const tile = (n) => Math.ceil(n / 64);

    // Mixed precision: pick f16-weight kernel variants and bind w_f16
    // mirror buffers when cfg.precision === 'mixed'. Master weights stay
    // f32; backward path uses them directly (unchanged).
    const m16 = c.precision === 'mixed';
    const K_MM     = m16 ? 'matmul_w16'                   : 'matmul';
    const K_MMR    = m16 ? 'matmul_residual_w16'          : 'matmul_residual';
    const K_MMR_SW = m16 ? 'matmul_residual_swiglu_a_w16' : 'matmul_residual_swiglu_a';
    const K_RMS    = m16 ? 'rmsnorm_forward_w16'          : 'rmsnorm_forward';
    const K_EMB    = m16 ? 'embed_lookup_w16'             : 'embed_lookup';
    const fW = (obj, name) => m16 ? obj[`${name}_f16`] : obj[name];

    // 1) embed_lookup → x_emb
    setAndDispatch(K_EMB,
        [a.tokens, fW(w, 'tok_emb'), a.x_emb, U.embed_dims],
        wgCount(c.seq_len * c.d_model));

    let x_in = a.x_emb;

    // 2) Layers
    const layerHelpers = { setAndDispatch, K_MM, K_MMR, K_MMR_SW, K_RMS, fW, tile };
    for (let l = 0; l < c.n_layers; l++) {
        this._encodeLayerForward(l, x_in, layerHelpers);
        x_in = a.layers[l].x_post_ffn;
    }

    // Final RMSNorm
    setAndDispatch(K_RMS,
        [x_in, fW(w, 'final_norm_w'), a.x_final, a.rms_final, U.norm_dims, U.norm_params],
        0, c.seq_len);

    // logits = x_final @ tok_emb^T   (tied lm_head; W is [vocab, d])
    const K_MMT = m16 ? 'matmul_t_w16' : 'matmul_t';
    setAndDispatch(K_MMT,
        [a.x_final, fW(w, 'tok_emb'), a.logits, U.lm_head],
        0, tile(c.vocab_size), tile(c.seq_len));

    // Cross entropy → losses, dLogits (in-place over logits)
    setAndDispatch('cross_entropy',
        [a.logits, a.targets, a.losses, U.ce_dims, U.ce_params],
        0, c.seq_len);

    // Sum losses → loss_sum[0]
    setAndDispatch('sum_losses',
        [a.losses, a.loss_sum, U.sum_n],
        0, 1);

    if (sharedPass) sharedPass.end();
    if (profile) e.resolveTimestamps(enc, tp);
    dev.queue.submit([enc.finish()]);

    const _t_submit = (timings != null) ? performance.now() : 0;
    const buf = await e.read(a.loss_sum, F32);
    if (timings != null) {
        const _t_done = performance.now();
        timings.fwd_cpu_ms = (timings.fwd_cpu_ms || 0) + (_t_submit - _t0);
        timings.fwd_gpu_ms = (timings.fwd_gpu_ms || 0) + (_t_done - _t_submit);
    }
    if (profile) {
        opts._profileForward = await e.readTimestamps(tp);
    }
    const sum = new Float32Array(buf)[0];
    return sum / Math.max(valid, 1);
}
