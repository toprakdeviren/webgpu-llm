/**
 * model/decode.js — KV-cached single-token decode for generation.
 *
 *   allocKVCache     — per-layer K/V caches (S × kv_dim) + single-row
 *                      scratch buffers reused every decodeOne() call.
 *   prefillCache     — runs a full forward on the prompt, copies each
 *                      layer's K/V into the persistent cache, returns
 *                      logits at the last prompt position.
 *   decodeOne        — one autoregressive step: read cache, compute K/V
 *                      for new pos, append, attend against cache, FFN,
 *                      lm_head → return logits[V].
 *   predictLogitsAt  — full forward + read logits at a chosen position.
 *                      Convenience for callers that don't want the cache
 *                      machinery (eval / eval-while-training).
 *
 * decodeOne complexity is O(d_model²) per token for the matmuls and
 * O(L · d_model) for attention against the cache; total generation cost
 * goes from O(L³) (full forward per step) down to O(L²).
 */

import { dispatch1D } from '../engine.js';
import { F32, u32buf } from './layout.js';

/**
 * Allocate persistent K/V caches and the small single-row scratch buffers
 * that decodeOne() reuses each step. Idempotent. Adds the seq_len=1
 * uniform variants to this.uniforms.
 *
 * Per-token decode cost: O(d_model²) for matmul + O(L · d_model) for
 * attention against the cache. Total generation cost goes from
 * O(L³) (full forward per step) down to O(L²).
 */
export function allocKVCache() {
    if (!this.allocated) throw new Error('allocKVCache() before allocActivations()');
    if (this.kvCache) return;

    const c = this.cfg;
    const e = this.engine;
    const S = c.seq_len;
    const D = c.d_model;
    const KV = c.kv_dim;
    const F = c.d_ff;
    const V = c.vocab_size;

    const kv = { layers: [] };
    for (let l = 0; l < c.n_layers; l++) {
        kv.layers.push({
            K: e.storage(S * KV * F32, `kvcache_K_L${l}`),
            V: e.storage(S * KV * F32, `kvcache_V_L${l}`),
        });
    }

    // Single-row scratch buffers reused every decode step.
    kv.tokens_one  = e.storage(F32, 'tokens_one');             // [1] u32
    kv.x_stream    = e.storage(D * F32, 'x_stream');           // residual stream
    kv.x_norm      = e.storage(D * F32, 'x_norm_one');         // shared by attn/ffn norm
    kv.q_one       = e.storage(D  * F32, 'q_one');
    kv.k_one       = e.storage(KV * F32, 'k_one');
    kv.v_one       = e.storage(KV * F32, 'v_one');
    kv.attn_out    = e.storage(D * F32, 'attn_out_one');
    kv.attn_proj   = e.storage(D * F32, 'attn_proj_one');
    kv.x_post_attn = e.storage(D * F32, 'x_post_attn_one');
    if (c.activation === 'swiglu') {
        kv.gate    = e.storage(F * F32, 'gate_one');
        kv.up      = e.storage(F * F32, 'up_one');
    } else {
        kv.pre_gelu = e.storage(F * F32, 'pre_gelu_one');
    }
    kv.hidden     = e.storage(F * F32, 'hidden_one');
    kv.ffn_proj   = e.storage(D * F32, 'ffn_proj_one');
    kv.x_final    = e.storage(D * F32, 'x_final_one');
    kv.rms_one    = e.storage(F32, 'rms_one');
    kv.logits_one = e.storage(V * F32, 'logits_one');

    // ── seq_len=1 dim uniforms (mirror the training-time ones) ──
    const U = this.uniforms;
    U.embed_dims_one = e.uniform(16, 'embed_dims_one');
    e.write(U.embed_dims_one, u32buf(1, D, V, 0));

    U.norm_dims_one = e.uniform(16, 'norm_dims_one');
    e.write(U.norm_dims_one, u32buf(1, D, 0, 0));

    U.mm_q_one = e.uniform(16, 'mm_q_one'); e.write(U.mm_q_one, u32buf(1, D, D, 0));
    U.mm_k_one = e.uniform(16, 'mm_k_one'); e.write(U.mm_k_one, u32buf(1, KV, D, 0));
    U.mm_v_one = e.uniform(16, 'mm_v_one'); e.write(U.mm_v_one, u32buf(1, KV, D, 0));
    U.mm_o_one = e.uniform(16, 'mm_o_one'); e.write(U.mm_o_one, u32buf(1, D, D, 0));
    if (c.activation === 'swiglu') {
        U.mm_gate_one = e.uniform(16, 'mm_gate_one'); e.write(U.mm_gate_one, u32buf(1, F, D, 0));
        U.mm_up_one   = e.uniform(16, 'mm_up_one');   e.write(U.mm_up_one,   u32buf(1, F, D, 0));
        U.mm_down_one = e.uniform(16, 'mm_down_one'); e.write(U.mm_down_one, u32buf(1, D, F, 0));
    } else {
        U.mm_w1_one = e.uniform(16, 'mm_w1_one'); e.write(U.mm_w1_one, u32buf(1, F, D, 0));
        U.mm_w2_one = e.uniform(16, 'mm_w2_one'); e.write(U.mm_w2_one, u32buf(1, D, F, 0));
    }
    U.mm_lmhead_one = e.uniform(16, 'mm_lmhead_one');
    e.write(U.mm_lmhead_one, u32buf(1, V, D, 0));

    // Per-step (rewritten each decodeOne call): pos_offset for RoPE,
    // cache_len for attention_decode.
    U.rope_q_dims_one  = e.uniform(16, 'rope_q_dims_one');
    U.rope_k_dims_one  = e.uniform(16, 'rope_k_dims_one');
    U.attn_dims_decode = e.uniform(16, 'attn_dims_decode');

    // act_n / add_n for the decode path's element-wise ops.
    U.act_n_one_d  = e.uniform(16, 'act_n_one_d');  e.write(U.act_n_one_d,  u32buf(D));
    U.act_n_one_f  = e.uniform(16, 'act_n_one_f');  e.write(U.act_n_one_f,  u32buf(F));

    this.kvCache = kv;
}

/**
 * Run a full forward pass on `tokens` (the prompt) and copy each layer's
 * K/V activations into the persistent cache. Returns logits at the last
 * prompt position (Float32Array of length vocab_size) so the caller can
 * sample the first generated token.
 *
 * `tokens.length` must be in (0, seq_len].
 */
export async function prefillCache(tokens) {
    if (!this.kvCache) this.allocKVCache();
    const c = this.cfg;
    const e = this.engine;
    const dev = e.device;
    const a = this.activations;
    const cache = this.kvCache;

    const L = tokens.length;
    if (L <= 0 || L > c.seq_len) {
        throw new Error(`prefill needs 0 < tokens.length <= seq_len; got ${L}`);
    }

    // Pad to seq_len; positions ≥ L don't matter for predictions at L-1.
    const padded = new Uint32Array(c.seq_len);
    padded.set(tokens);
    const dummyTargets = new Uint32Array(c.seq_len);
    dummyTargets.fill(c.vocab_size); // ignore-index

    // Full forward populates a.layers[*].k, a.layers[*].v for [0..seq_len).
    await this.forwardLoss(padded, dummyTargets);

    // Copy the first L rows of each layer's K, V into the persistent cache.
    const enc = dev.createCommandEncoder({ label: 'prefill_kv_copy' });
    const copyBytes = L * c.kv_dim * F32;
    for (let l = 0; l < c.n_layers; l++) {
        enc.copyBufferToBuffer(a.layers[l].k, 0, cache.layers[l].K, 0, copyBytes);
        enc.copyBufferToBuffer(a.layers[l].v, 0, cache.layers[l].V, 0, copyBytes);
    }
    dev.queue.submit([enc.finish()]);

    // Return logits at the last prompt position.
    const buf = await e.read(a.logits, c.vocab_size * F32, (L - 1) * c.vocab_size * F32);
    return new Float32Array(buf);
}

/**
 * Single-token decode. Reads cache for K/V history, computes new K/V
 * for position `pos`, appends to cache, runs attention against the cache,
 * runs FFN, and returns logits[V] for predicting position pos+1.
 */
export async function decodeOne(token, pos) {
    if (!this.kvCache) throw new Error('decodeOne() before allocKVCache/prefillCache');
    const c = this.cfg;
    const e = this.engine;
    const dev = e.device;
    const pl = e.pipelines;
    const w = this.weights;
    const U = this.uniforms;
    const cache = this.kvCache;

    if (pos < 0 || pos >= c.seq_len) {
        throw new Error(`decode pos ${pos} out of range [0, ${c.seq_len})`);
    }
    // attention_decode is online-softmax (sh_p[256], K streamed in WG blocks) —
    // no per-sequence score scratch, so the only bound on cache_len is the KV
    // cache size, which is seq_len (checked above). The old 1024 cap came from
    // a since-removed sh_scores[1024] scratch and no longer applies.

    // Per-step uniforms.
    e.write(cache.tokens_one,   new Uint32Array([token]));
    e.write(U.rope_q_dims_one,  u32buf(1, c.n_heads,    c.head_dim, pos));
    e.write(U.rope_k_dims_one,  u32buf(1, c.n_kv_heads, c.head_dim, pos));
    e.write(U.attn_dims_decode, u32buf(pos + 1, c.n_heads, c.n_kv_heads, c.head_dim));

    const enc = dev.createCommandEncoder({ label: 'decode' });
    let pass = enc.beginComputePass({ label: 'decode' });
    const setAndDispatch = (kernel, bufs, totalWg, x = null, y = null, z = null) => {
        const pipeline = pl[kernel];
        if (!pipeline) throw new Error(`pipeline ${kernel} missing`);
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, e.bind(kernel, bufs));
        if (x !== null) pass.dispatchWorkgroups(x, y ?? 1, z ?? 1);
        else dispatch1D(pass, totalWg);
    };
    const wgN = (n, wg = 256) => Math.ceil(n / wg);
    const tile32 = (n) => Math.ceil(n / 64);   // 64×64 matmul output tile

    // Mixed precision: same kernel selection as forwardLoss.
    const m16 = c.precision === 'mixed';
    const K_MM  = m16 ? 'matmul_w16'          : 'matmul';
    const K_MMT = m16 ? 'matmul_t_w16'        : 'matmul_t';
    const K_RMS = m16 ? 'rmsnorm_forward_w16' : 'rmsnorm_forward';
    const K_EMB = m16 ? 'embed_lookup_w16'    : 'embed_lookup';
    const fW = (obj, name) => m16 ? obj[`${name}_f16`] : obj[name];

    // 1) embed_lookup → x_stream  (single row)
    setAndDispatch(K_EMB,
        [cache.tokens_one, fW(w, 'tok_emb'), cache.x_stream, U.embed_dims_one],
        wgN(c.d_model));

    // 2) Layers
    for (let l = 0; l < c.n_layers; l++) {
        const Wl = w.layers[l];
        const cacheL = cache.layers[l];

        // Attn norm
        setAndDispatch(K_RMS,
            [cache.x_stream, fW(Wl, 'attn_norm_w'), cache.x_norm, cache.rms_one,
             U.norm_dims_one, U.norm_params],
            0, 1);

        // Q/K/V projections (M=1)
        setAndDispatch(K_MM, [cache.x_norm, fW(Wl, 'wq'), cache.q_one, U.mm_q_one],
            0, tile32(c.d_model), 1);
        setAndDispatch(K_MM, [cache.x_norm, fW(Wl, 'wk'), cache.k_one, U.mm_k_one],
            0, tile32(c.kv_dim), 1);
        setAndDispatch(K_MM, [cache.x_norm, fW(Wl, 'wv'), cache.v_one, U.mm_v_one],
            0, tile32(c.kv_dim), 1);

        // RoPE on Q, K (in place, pos_offset = pos)
        setAndDispatch('rope_q', [cache.q_one, U.rope_q_dims_one, U.rope_params],
            wgN((c.head_dim / 2) * c.n_heads));
        setAndDispatch('rope_k', [cache.k_one, U.rope_k_dims_one, U.rope_params],
            wgN((c.head_dim / 2) * c.n_kv_heads));

        // Append K, V to the cache at slot `pos`. copyBufferToBuffer can't
        // run inside a compute pass, so end → copy → restart pass.
        pass.end();
        enc.copyBufferToBuffer(cache.k_one, 0, cacheL.K, pos * c.kv_dim * F32, c.kv_dim * F32);
        enc.copyBufferToBuffer(cache.v_one, 0, cacheL.V, pos * c.kv_dim * F32, c.kv_dim * F32);
        pass = enc.beginComputePass({ label: `decode_l${l}_attn` });

        // Attention against cache: dispatch (n_heads, 1, 1)
        setAndDispatch('attention_decode',
            [cache.q_one, cacheL.K, cacheL.V, cache.attn_out,
             U.attn_dims_decode, U.attn_params],
            0, c.n_heads, 1);

        // O projection
        setAndDispatch(K_MM,
            [cache.attn_out, fW(Wl, 'wo'), cache.attn_proj, U.mm_o_one],
            0, tile32(c.d_model), 1);

        // x_post_attn = attn_proj + x_stream (residual)
        setAndDispatch('copy', [cache.x_post_attn, cache.attn_proj, U.act_n_one_d],
            wgN(c.d_model));
        setAndDispatch('axpy', [cache.x_post_attn, cache.x_stream, U.act_n_one_d, U.add_alpha],
            wgN(c.d_model));

        // FFN norm
        setAndDispatch(K_RMS,
            [cache.x_post_attn, fW(Wl, 'ffn_norm_w'), cache.x_norm, cache.rms_one,
             U.norm_dims_one, U.norm_params],
            0, 1);

        // FFN
        if (c.activation === 'swiglu') {
            setAndDispatch(K_MM, [cache.x_norm, fW(Wl, 'w_gate'), cache.gate, U.mm_gate_one],
                0, tile32(c.d_ff), 1);
            setAndDispatch(K_MM, [cache.x_norm, fW(Wl, 'w_up'), cache.up, U.mm_up_one],
                0, tile32(c.d_ff), 1);
            setAndDispatch('swiglu_combine',
                [cache.gate, cache.up, cache.hidden, U.act_n_one_f],
                wgN(c.d_ff));
            setAndDispatch(K_MM, [cache.hidden, fW(Wl, 'w_down'), cache.ffn_proj, U.mm_down_one],
                0, tile32(c.d_model), 1);
        } else {
            setAndDispatch(K_MM, [cache.x_norm, fW(Wl, 'w1'), cache.pre_gelu, U.mm_w1_one],
                0, tile32(c.d_ff), 1);
            setAndDispatch('copy', [cache.hidden, cache.pre_gelu, U.act_n_one_f],
                wgN(c.d_ff));
            setAndDispatch('gelu_inplace', [cache.hidden, U.act_n_one_f],
                wgN(c.d_ff));
            setAndDispatch(K_MM, [cache.hidden, fW(Wl, 'w2'), cache.ffn_proj, U.mm_w2_one],
                0, tile32(c.d_model), 1);
        }

        // x_stream = ffn_proj + x_post_attn  (overwrite x_stream in place;
        // the previous read of x_stream already completed in the attn axpy)
        setAndDispatch('copy', [cache.x_stream, cache.ffn_proj, U.act_n_one_d],
            wgN(c.d_model));
        setAndDispatch('axpy', [cache.x_stream, cache.x_post_attn, U.act_n_one_d, U.add_alpha],
            wgN(c.d_model));
    }

    // Final norm + tied lm_head
    setAndDispatch(K_RMS,
        [cache.x_stream, fW(w, 'final_norm_w'), cache.x_final, cache.rms_one,
         U.norm_dims_one, U.norm_params],
        0, 1);
    setAndDispatch(K_MMT,
        [cache.x_final, fW(w, 'tok_emb'), cache.logits_one, U.mm_lmhead_one],
        0, tile32(c.vocab_size), 1);

    pass.end();
    dev.queue.submit([enc.finish()]);

    const buf = await e.read(cache.logits_one, c.vocab_size * F32);
    return new Float32Array(buf);
}

/**
 * Run forward pass and return logits at position `pos` as a Float32Array
 * of length vocab_size. Used by the generation loop to sample the next
 * token. `tokensU32` must have length seq_len (caller pads as needed).
 */
export async function predictLogitsAt(tokensU32, pos) {
    const c = this.cfg;
    const e = this.engine;
    const a = this.activations;
    if (!this.allocated) throw new Error('predictLogitsAt() before allocActivations()');
    if (pos >= c.seq_len) throw new Error(`pos ${pos} >= seq_len ${c.seq_len}`);
    if (tokensU32.length !== c.seq_len) {
        throw new Error(`tokens length ${tokensU32.length} != seq_len ${c.seq_len}`);
    }

    // Use ignore-index targets so cross_entropy short-circuits per row.
    // Loss read still happens once but is meaningless here.
    const dummyTargets = new Uint32Array(c.seq_len);
    dummyTargets.fill(c.vocab_size); // out-of-range → ignore in cross_entropy
    await this.forwardLoss(tokensU32, dummyTargets);

    const V = c.vocab_size;
    const buf = await e.read(a.logits, V * F32, pos * V * F32);
    return new Float32Array(buf);
}
