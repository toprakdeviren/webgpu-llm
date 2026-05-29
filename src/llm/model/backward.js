/**
 * model/backward.js — full backward pass.
 *
 * Encodes the gradient computation for one micro-batch into a single
 * command buffer. Assumes forwardLoss() has already populated activations
 * and dLogits (which lives in-place inside a.logits — cross_entropy
 * rewrites the logits buffer with gradient values).
 *
 * Walks layers in reverse: lm_head → final norm → for each layer FFN
 * → FFN-norm → attention output proj → attention (split short kernel
 * pair, see backward_attention.wgsl) → RoPE inverse → Q/K/V projections
 * → attention norm. Tied lm_head means tok_emb gradient receives both
 * the lm_head matmul_at contribution and the final embed_backward CAS.
 */

import { dispatch1D } from '../engine.js';

/**
 * Encode a backward pass into a single command buffer. Assumes a
 * forwardLoss() call already populated the activations + dLogits.
 *
 * @param {Uint32Array} tokensU32  input token ids (only used for shape).
 * @param {boolean} accumulate  if true, weight grads ACCUMULATE onto the
 *   existing buffers (uses matmul_at_acc, doesn't zero g.tok_emb).
 *   First micro-batch in a grad-accum window passes false; the rest pass
 *   true. Atomic-add paths (norm grads, embed_backward) are unaffected.
 */
export async function backward(tokensU32, accumulate = false, opts = {}) {
    if (!this.bwdInit) throw new Error('backward() called before allocBackward()');
    const c = this.cfg;
    const e = this.engine;
    const dev = e.device;
    const pl = e.pipelines;
    const a = this.activations;
    const ag = this.actGrads;
    const w = this.weights;
    const g = this.grads;
    const U = this.uniforms;

    // Profile mode: each dispatch in its own compute pass with timestamps.
    // ~140 dispatches in a typical 8-layer backward (matmul_t + matmul_at
    // pairs per layer, plus rmsnorm/rope/attention/fillZero).
    const profile = opts.profile === true;
    const tp = profile ? e.beginTimestamps(160) : null;

    const enc = dev.createCommandEncoder({ label: 'backward' });
    const sharedPass = profile ? null : enc.beginComputePass({ label: 'backward' });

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

    // fillZero: routes through setAndDispatch so profile-mode timestamps
    // capture it automatically. Replaces this._fillZero(pass, ...).
    const fillZero = (buf, nElems) => {
        const key = `_fz_${nElems}`;
        if (!this.uniforms[key]) {
            const u = e.uniform(16, key);
            e.write(u, new Uint32Array([nElems]));
            this.uniforms[key] = u;
        }
        setAndDispatch('fill_zero', [buf, this.uniforms[key]], Math.ceil(nElems / 256));
    };

    const wgN = (n, wg = 256) => Math.ceil(n / wg);
    const tile32 = (n) => Math.ceil(n / 64);   // 64×64 matmul output tile
    const SD = c.seq_len * c.d_model;
    // For weight gradients via X^T @ dY: pick overwrite vs accumulate.
    const mmAt = accumulate ? 'matmul_at_acc' : 'matmul_at';
    // Fused FFN-SwiGLU variant: dW_down = (silu(gate)*up)^T @ dffn_proj
    // without materializing `hidden` (paired with K_MMR_SW in forward).
    const mmAtSw = accumulate ? 'matmul_at_acc_swiglu_a' : 'matmul_at_swiglu_a';

    // ── Zero buffers that use accumulating semantics ──
    // Note: g.tok_emb does NOT need a fillZero on the first micro-batch.
    // The lm_head `matmul_at` (selected by `mmAt` when !accumulate) writes
    // every (V, D) position unconditionally; embed_backward then CAS-adds
    // its contribution. fillZero(g.tok_emb) was previously dispatched here
    // but ran into 30+ MB of pure write bandwidth per step at production
    // scale (24M model = ~5-7 ms). Dropped on 2026-05-10.
    // dQ/dK/dV are zeroed inline per layer below (always — they're
    // activation grads consumed within this single backward pass).

    // ── 1. lm_head backward ──
    // dx_final = dLogits @ tok_emb  (matmul: M=S, N=D, K=V)
    // a.logits buffer now holds dLogits values (CE wrote in-place).
    setAndDispatch('matmul',
        [a.logits, w.tok_emb, ag.dx_final, U.mm_t_s_d_v],
        0, tile32(c.d_model), tile32(c.seq_len));
    // grad_tok_emb (lm_head contribution) = dLogits^T @ x_final  (matmul_at: K=V, N=D, M=S)
    setAndDispatch(mmAt,
        [a.logits, a.x_final, g.tok_emb, U.mm_at_v_d_s],
        0, tile32(c.d_model), tile32(c.vocab_size));

    // ── 2. final RMSNorm backward ──
    // Find the layer-output buffer that fed final RMSNorm. Forward used
    // x_in = a.layers[n_layers-1].x_post_ffn at the very end.
    const last_x_in = a.layers[c.n_layers - 1].x_post_ffn;

    // Zero g.final_norm_w only on the first micro-batch — rmsnorm_backward
    // CAS-adds, so subsequent accumulating calls must keep prior values.
    if (!accumulate) {
        fillZero(g.final_norm_w, c.d_model);
    }

    setAndDispatch('rmsnorm_backward',
        [last_x_in, w.final_norm_w, ag.dx_final, a.rms_final,
         ag.dx_buf, g.final_norm_w, U.norm_dims],
        0, c.seq_len);

    // ── 3. Walk layers in reverse ──
    // When gradCheckpoint=true, the layer's per-step intermediates (Q/K/V,
    // attn_out, x_norm_*, gate/up/hidden, ...) are NOT saved by forward —
    // a.layers[l].* alias to a single shared scratch. Re-run the layer's
    // forward into that scratch right before backward reads it. The
    // recompute MUST match forward's kernels (mixed-precision included),
    // so set up the same kernel variant selectors used in forwardLoss.
    const useGradCkpt = c.gradCheckpoint === true;
    const m16 = c.precision === 'mixed';
    const rcK_MM  = m16 ? 'matmul_w16'          : 'matmul';
    const rcK_MMR = m16 ? 'matmul_residual_w16' : 'matmul_residual';
    const rcK_RMS = m16 ? 'rmsnorm_forward_w16' : 'rmsnorm_forward';
    const rcFW    = (obj, name) => m16 ? obj[`${name}_f16`] : obj[name];
    const rcTile  = (n) => Math.ceil(n / 64);   // 64×64 matmul output tile
    const rcHelpers = useGradCkpt
        ? { setAndDispatch, K_MM: rcK_MM, K_MMR: rcK_MMR, K_RMS: rcK_RMS,
            fW: rcFW, tile: rcTile }
        : null;

    // Adaptive attention backward.
    //   short path (seq_len ≤ 1024): split into (a) attention_backward_short
    //     which owns dQ and emits per-(s,h,j) P and dS scratch, and
    //     (b) attention_backward_short_dKdV which inverts the loop nest
    //     so each WG owns dK[j,kv_h,*] and dV[j,kv_h,*] — eliminates the
    //     atomic-CAS scatter that dominated the old kernel under GQA.
    //   streaming path (seq_len > 1024): falls back to the original
    //     attention_backward kernel (still atomic-CAS dK/dV).
    // MAX_SEQ in backward_attention.wgsl is 1024.
    const useShortAttnBwd = c.seq_len <= 1024;

    for (let l = c.n_layers - 1; l >= 0; l--) {
        const L  = a.layers[l];
        const Wl = w.layers[l];
        const gL = g.layers[l];

        // x_in for this layer
        const x_in = (l === 0) ? a.x_emb : a.layers[l - 1].x_post_ffn;

        // Checkpoint recompute: refill scratch (L.q, L.k, ..., L.hidden)
        // by re-running this layer's forward from its saved input x_in.
        // Reads from x_in (saved per-layer via x_post_ffn), writes to the
        // shared scratch buffers. The final matmul_residual rewrites
        // L.x_post_ffn with the same value it already had — wasted but
        // negligible, keeps the helper a single block.
        if (useGradCkpt) {
            this._encodeLayerForward(l, x_in, rcHelpers);
        }

        // dx_buf currently holds dx_post_ffn for this layer.
        // x_post_ffn = ffn_proj + x_post_attn → dffn_proj = dx_buf, dx_post_attn += dx_buf

        // ── 3a. FFN backward (down/W2) ──
        if (c.activation === 'swiglu') {
            // dhidden = dffn_proj @ W_down^T  (matmul_t: M=S, N=F, K=D)
            setAndDispatch('matmul_t',
                [ag.dx_buf, Wl.w_down, ag.dhidden, U.mm_t_s_f_d],
                0, tile32(c.d_ff), tile32(c.seq_len));
            // dW_down = (silu(gate)*up)^T @ dffn_proj  (fused: skips reading L.hidden)
            // Pairs with K_MMR_SW in forward; eliminates the [S, F] hidden RT
            // end-to-end. gate/up are already saved for ffn_swiglu_backward
            // below, so this fusion adds no extra reads of its own.
            setAndDispatch(mmAtSw,
                [L.gate, L.up, ag.dx_buf, gL.w_down, U.mm_at_f_d_s],
                0, tile32(c.d_model), tile32(c.d_ff));

            // dgate, dup = swiglu_backward(dhidden, gate, up)
            setAndDispatch('ffn_swiglu_backward',
                [ag.dhidden, L.gate, L.up, ag.dgate, ag.dup, U.act_n],
                wgN(c.seq_len * c.d_ff));

            // dx_norm_ffn = dgate @ W_gate^T  (matmul_t: M=S, N=D, K=F)
            setAndDispatch('matmul_t',
                [ag.dgate, Wl.w_gate, ag.dx_norm_ffn, U.mm_t_s_d_f],
                0, tile32(c.d_model), tile32(c.seq_len));
            // dx_norm_ffn += dup @ W_up^T  (fused into matmul_t_acc — no scratch + axpy)
            setAndDispatch('matmul_t_acc',
                [ag.dup, Wl.w_up, ag.dx_norm_ffn, U.mm_t_s_d_f],
                0, tile32(c.d_model), tile32(c.seq_len));
            // dW_gate, dW_up
            setAndDispatch(mmAt,
                [L.x_norm_ffn, ag.dgate, gL.w_gate, U.mm_at_d_f_s],
                0, tile32(c.d_ff), tile32(c.d_model));
            setAndDispatch(mmAt,
                [L.x_norm_ffn, ag.dup, gL.w_up, U.mm_at_d_f_s],
                0, tile32(c.d_ff), tile32(c.d_model));
        } else {
            // gelu path
            // dhidden = dffn_proj @ W2^T  (matmul_t: M=S, N=F, K=D)
            setAndDispatch('matmul_t',
                [ag.dx_buf, Wl.w2, ag.dhidden, U.mm_t_s_f_d],
                0, tile32(c.d_ff), tile32(c.seq_len));
            // dW2 = hidden^T @ dffn_proj  (matmul_at: K=F, N=D, M=S)
            setAndDispatch(mmAt,
                [L.hidden, ag.dx_buf, gL.w2, U.mm_at_f_d_s],
                0, tile32(c.d_model), tile32(c.d_ff));

            // dpre_gelu = dhidden * gelu'(pre_gelu)
            setAndDispatch('ffn_gelu_backward',
                [ag.dhidden, L.pre_gelu, ag.dpre_gelu, U.act_n],
                wgN(c.seq_len * c.d_ff));

            // dx_norm_ffn = dpre_gelu @ W1^T  (matmul_t: M=S, N=D, K=F)
            setAndDispatch('matmul_t',
                [ag.dpre_gelu, Wl.w1, ag.dx_norm_ffn, U.mm_t_s_d_f],
                0, tile32(c.d_model), tile32(c.seq_len));
            // dW1 = x_norm_ffn^T @ dpre_gelu
            setAndDispatch(mmAt,
                [L.x_norm_ffn, ag.dpre_gelu, gL.w1, U.mm_at_d_f_s],
                0, tile32(c.d_ff), tile32(c.d_model));
        }

        // ── 3b. FFN RMSNorm backward ──
        if (!accumulate) { fillZero(gL.ffn_norm_w, c.d_model); }
        // rmsnorm_backward writes dx into dx_pa_main and CAS-adds dw into gL.ffn_norm_w
        setAndDispatch('rmsnorm_backward',
            [L.x_post_attn, Wl.ffn_norm_w, ag.dx_norm_ffn, L.rms_ffn,
             ag.dx_pa_main, gL.ffn_norm_w, U.norm_dims],
            0, c.seq_len);
        // dx_pa_main += dx_buf  (residual through x_post_ffn = ffn_proj + x_post_attn)
        setAndDispatch('axpy',
            [ag.dx_pa_main, ag.dx_buf, U.add_n, U.add_alpha],
            wgN(SD));

        // ── 3c. Attention output projection backward ──
        // dattn_proj = dx_pa_main
        // dattn_out = dattn_proj @ Wo^T  (matmul_t: M=S, N=D, K=D)
        setAndDispatch('matmul_t',
            [ag.dx_pa_main, Wl.wo, ag.dattn_out, U.mm_t_s_d_d],
            0, tile32(c.d_model), tile32(c.seq_len));
        // dWo = attn_out^T @ dattn_proj  (matmul_at: K=D, N=D, M=S)
        setAndDispatch(mmAt,
            [L.attn_out, ag.dx_pa_main, gL.wo, U.mm_at_d_d_s],
            0, tile32(c.d_model), tile32(c.d_model));

        // ── 3d. Attention backward ──
        // Short path: attention_backward_short overwrites dQ (one writer per
        // (s, h, d_local), one dispatch per layer) — no fillZero(dQ) needed.
        // dKdV companion writes dK/dV owned (one writer per (j, kv_h, d)) —
        // no fillZero either. Long-path streaming uses atomic CAS for all
        // three, so it still needs the zeros.
        if (useShortAttnBwd) {
            // a.seg carries the cross-doc mask (per-query doc-start), populated
            // by the preceding forwardLoss. attention_backward_short zeroes
            // masked j in its P/dS scratch, so the dKdV companion inherits the
            // mask from that scratch and needs no seg binding of its own.
            setAndDispatch('attention_backward_short',
                [L.q, L.k, L.v, ag.dattn_out, L.lse,
                 ag.dQ, ag.attn_P_scratch, ag.attn_dS_scratch,
                 U.attn_dims, U.attn_params, a.seg],
                0, c.seq_len, c.n_heads);
            setAndDispatch('attention_backward_short_dKdV',
                [L.q, ag.dattn_out, ag.attn_P_scratch, ag.attn_dS_scratch,
                 ag.dK, ag.dV,
                 U.attn_dims],
                0, c.seq_len, c.n_kv_heads);
        } else {
            fillZero(ag.dQ, c.seq_len * c.d_model);
            fillZero(ag.dK, c.seq_len * c.kv_dim);
            fillZero(ag.dV, c.seq_len * c.kv_dim);
            setAndDispatch('attention_backward',
                [L.q, L.k, L.v, ag.dattn_out, L.lse,
                 ag.dQ, ag.dK, ag.dV,
                 U.attn_dims, U.attn_params, a.seg],
                0, c.seq_len, c.n_heads);
        }

        // ── 3e. RoPE backward (in-place on dQ, dK; saved Q/K were post-RoPE) ──
        const half_pairs_q = (c.head_dim / 2) * c.n_heads * c.seq_len;
        const half_pairs_k = (c.head_dim / 2) * c.n_kv_heads * c.seq_len;
        setAndDispatch('rope_q_backward', [ag.dQ, U.rope_q_dims, U.rope_params], wgN(half_pairs_q));
        setAndDispatch('rope_k_backward', [ag.dK, U.rope_k_dims, U.rope_params], wgN(half_pairs_k));

        // ── 3f. Q/K/V projection backward → dx_norm_attn ──
        // dx_norm_attn = dQ @ Wq^T  (matmul_t: M=S, N=D, K=D)
        setAndDispatch('matmul_t',
            [ag.dQ, Wl.wq, ag.dx_norm_attn, U.mm_t_s_d_d],
            0, tile32(c.d_model), tile32(c.seq_len));
        // dWq
        setAndDispatch(mmAt,
            [L.x_norm_attn, ag.dQ, gL.wq, U.mm_at_d_d_s],
            0, tile32(c.d_model), tile32(c.d_model));

        // dx_norm_attn += dK @ Wk^T  (matmul_t_acc — fused accumulate)
        setAndDispatch('matmul_t_acc',
            [ag.dK, Wl.wk, ag.dx_norm_attn, U.mm_t_s_d_kv],
            0, tile32(c.d_model), tile32(c.seq_len));
        setAndDispatch(mmAt,
            [L.x_norm_attn, ag.dK, gL.wk, U.mm_at_d_kv_s],
            0, tile32(c.kv_dim), tile32(c.d_model));

        // dx_norm_attn += dV @ Wv^T  (matmul_t_acc — fused accumulate)
        setAndDispatch('matmul_t_acc',
            [ag.dV, Wl.wv, ag.dx_norm_attn, U.mm_t_s_d_kv],
            0, tile32(c.d_model), tile32(c.seq_len));
        setAndDispatch(mmAt,
            [L.x_norm_attn, ag.dV, gL.wv, U.mm_at_d_kv_s],
            0, tile32(c.kv_dim), tile32(c.d_model));

        // ── 3g. Attention RMSNorm backward ──
        // Writes directly into dx_buf (last-read of dx_buf for this iter
        // was the 3b axpy above; intervening 3c-3f dispatches don't touch
        // it). Then axpy dx_buf += dx_pa_main folds in the residual path.
        // dx_buf now holds dx_in for this layer = dx_post_ffn for the
        // next deeper layer (or dx_emb at l=0, consumed by embed_backward).
        if (!accumulate) { fillZero(gL.attn_norm_w, c.d_model); }
        setAndDispatch('rmsnorm_backward',
            [x_in, Wl.attn_norm_w, ag.dx_norm_attn, L.rms_attn,
             ag.dx_buf, gL.attn_norm_w, U.norm_dims],
            0, c.seq_len);
        // dx_buf += dx_pa_main (residual through x_post_attn = attn_proj + x_in)
        setAndDispatch('axpy',
            [ag.dx_buf, ag.dx_pa_main, U.add_n, U.add_alpha],
            wgN(SD));
    }

    // ── 4. Embedding backward (CAS-adds into grad_tok_emb) ──
    setAndDispatch('embed_backward',
        [a.tokens, ag.dx_buf, g.tok_emb, U.embed_dims],
        wgN(c.seq_len * c.d_model));

    if (sharedPass) sharedPass.end();
    if (profile) e.resolveTimestamps(enc, tp);
    dev.queue.submit([enc.finish()]);

    if (profile) {
        opts._profileBackward = await e.readTimestamps(tp);
    }
}
