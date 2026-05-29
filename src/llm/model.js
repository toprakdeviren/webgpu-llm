/**
 * model.js — tiny LLaMA-ish transformer on top of LLMEngine.
 *
 *   forward path:
 *     embed → [RMSNorm → Q/K/V proj → RoPE → attention → O proj → +residual
 *              → RMSNorm → SwiGLU(or GeLU) → +residual] × n_layers
 *           → RMSNorm → tied lm_head → cross-entropy
 *
 *   backward path: reverse of forward, producing gradients for every weight.
 *     - dQ/dK/dV from the split attention_backward_short (+ _dKdV) kernels
 *     - dW computed via matmul_at (X^T @ dY)
 *     - dx_norm accumulates contributions from Q, K, V (and gate, up) paths
 *
 *   optimizer: multi-tensor AdamW (2 dispatches: wd block + no-wd block)
 *     with global grad-norm clip. AdamW state (m, v) persists across steps;
 *     grads zero out as part of adamw_update.
 *
 * Storage: all fp32 weights, grads, m, v live in 4 mega GPUBuffers; per-param
 * "weights" are sub-range descriptors so forward/backward kernels still bind
 * each tensor independently while the optimizer can update the whole block
 * in one dispatch. Mixed-precision adds f16 mirrors of the master weights;
 * forward reads the f16 mirror, optimizer refreshes it after each step.
 *
 * Implementation is split across model/{layout,alloc,forward,backward,optim,
 * decode,checkpoint}.js. The Model class here is the thin orchestrator —
 * methods are attached to its prototype via Object.assign so call sites can
 * keep using `model.forwardLoss(...)` / `this.forwardLoss(...)` unchanged.
 */

import * as alloc      from './model/alloc.js';
import * as forward    from './model/forward.js';
import * as backward   from './model/backward.js';
import * as optim      from './model/optim.js';
import * as decode     from './model/decode.js';
import * as ckpt       from './model/checkpoint.js';
import { computeParamLayout, subRange, bufOf, offsetOf } from './model/layout.js';

export class Model {
    /**
     * @param {LLMEngine} engine
     * @param {object} cfg  model config: { d_model, n_heads, n_kv_heads, n_layers,
     *                       d_ff_mult, activation, vocab_size, seq_len, ... }
     */
    constructor(engine, cfg) {
        this.engine = engine;
        this.cfg = cfg;
        this.weights = null;       // { tok_emb, layers: [...], final_norm_w }
        this.grads = null;         // gradient buffers (parallel to weights)
        this.adam = null;          // { m, v } AdamW state (parallel to weights)
        this.params = null;        // flat list [{w, g, m, v, size, label}] for step()
        this.activations = null;   // current scratch + saved-for-backward tensors
        this.actGrads = null;      // dx-style activation gradients
        this.kvCache = null;       // generation-time K/V cache + decode scratch
        this.uniforms = null;      // reusable uniform buffers
        this.paramLayout = null;   // contiguous mega-buffer layout (built in allocate)
        this._megaW = null;        // master fp32 weights mega-buffer
        this._megaW16 = null;      // f16 mirror mega-buffer (mixed precision only)
        this._megaG = null;        // grads mega-buffer (allocBackward)
        this._megaM = null;        // AdamW first-moment mega-buffer
        this._megaV = null;        // AdamW second-moment mega-buffer
        this.bwdInit = false;
        this.allocated = false;
        this._stepCount = 0;
    }

    /**
     * Build the param layout used by allocate() and allocBackward().
     * Thin wrapper so existing `this._computeParamLayout()` callers keep
     * working — actual logic lives in model/layout.js.
     */
    _computeParamLayout() { return computeParamLayout(this.cfg); }

    /** Sub-range descriptor (byte offsets) into a mega-buffer. */
    _subRange(megaBuf, offsetElems, sizeElems) {
        return subRange(megaBuf, offsetElems, sizeElems);
    }

    /** GPUBuffer underlying a weight ref (raw GPUBuffer or sub-range descriptor). */
    static _bufOf(ref)    { return bufOf(ref); }
    static _offsetOf(ref) { return offsetOf(ref); }

    /** Current optimizer step counter. Used by the LR schedule + bias correction. */
    get stepCount() { return this._stepCount; }
}

// ─── Method wiring ──────────────────────────────────────────
//
// Every imported module exports plain functions that use `this` (the
// Model instance). Object.assign(prototype, ...) attaches them as
// methods so call sites (and `this.x()` calls between methods across
// modules) work unchanged. Any duplicate method name across modules
// would silently override, so keep modules disjoint.

Object.assign(
    Model.prototype,
    alloc,
    forward,
    backward,
    optim,
    decode,
    ckpt,
);
