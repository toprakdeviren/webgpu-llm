/**
 * model/optim.js — multi-tensor AdamW step.
 *
 * Pre-multi-tensor this issued 74 reduce_norm_sq + 74 adamw_update +
 * (mixed) 74 cast dispatches per step. Now the fp32 path is:
 *   - 1 (or chunked) reduce_norm_sq over mega_g
 *   - 1 finalize_grad_stats
 *   - 2 (or chunked) adamw_update — wd block, then no-wd block
 *
 * Mixed precision (fp32 master + f16 forward mirror): the cast is fused
 * into adamw_update_f16, which writes mega_w16 inline (no separate cast
 * sweep). 8-bit AdamW keeps the per-tensor cast loop until that kernel
 * grows a fused variant.
 *
 * Chunking: each sub-range binding stays under the adapter's
 * `maxStorageBufferBindingSize`. Modern desktops (≥256 MB) fit the wd
 * block in one chunk; older adapters get 2-3 chunks instead of 74
 * dispatches — still a big win.
 */

import { dispatch1D } from '../engine.js';
import { F32, f32buf, subRange, subRangeF16 } from './layout.js';

/**
 * Run one optimizer step for every parameter. Computes a global gradient
 * norm across all params, derives a clip scale, then runs adamw_update on
 * each (which also zeroes the grad buffer in-kernel).
 *
 * @param {object} trainCfg     lr, beta1, beta2, weight_decay, grad_clip
 * @param {number} accumSteps   if >1, all gradients are pre-scaled by
 *   1/accumSteps before the norm reduction so clipping operates on the
 *   averaged gradient and AdamW's 2nd moment matches single-step magnitudes.
 */
export async function step(trainCfg, accumSteps = 1, opts = {}) {
    if (!this.bwdInit) throw new Error('step() called before allocBackward()');
    const e = this.engine;
    const dev = e.device;
    const pl = e.pipelines;
    const U = this.uniforms;
    const ag = this.actGrads;

    this._stepCount += 1;
    const t = this._stepCount;
    const lr = trainCfg.lr;
    const b1 = trainCfg.beta1 ?? 0.9;
    const b2 = trainCfg.beta2 ?? 0.95;
    const wd = trainCfg.weight_decay ?? 0.1;
    const eps = trainCfg.adam_eps ?? 1e-8;
    const max_grad_norm = trainCfg.grad_clip ?? 1.0;
    const b1_t = Math.pow(b1, t);
    const b2_t = Math.pow(b2, t);

    // Hyperparam uniforms — written ONCE per step (no in-pass rewrites,
    // queue ordering would make later writes leak into earlier dispatches).
    // Two hp variants pre-populated; per-param dispatch picks the right one.
    e.write(U.adam_hp,       f32buf(lr, b1, b2, wd));
    e.write(U.adam_hp_no_wd, f32buf(lr, b1, b2, 0.0));
    e.write(U.adam_bias,     f32buf(b1_t, b2_t, eps, 0));
    e.write(U.adam_clip,     f32buf(max_grad_norm));
    if (accumSteps > 1) e.write(U.accum_scale, f32buf(1 / accumSteps));

    // Ensure norm_sq accumulator is zero, then sum ||g||² across all params.
    e.write(ag.norm_sq, new Float32Array([0]));

    // Profile mode: dispatches ≈ 1 + 1 + 2 + (8-bit ? n_params + n_pairs : 0)
    // — ~120 in 8-bit mixed, ~10 in fp32 mixed. Slot pool grows on demand
    // so initial estimate is just a hint.
    const profile = opts.profile === true;
    const tp = profile ? e.beginTimestamps(280) : null;

    const enc = dev.createCommandEncoder({ label: 'optim' });
    const sharedPass = profile ? null : enc.beginComputePass({ label: 'optim' });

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

    const sizeUniform = (size) => {
        const key = `_sz_${size}`;
        if (!U[key]) {
            const u = e.uniform(16, key);
            e.write(u, new Uint32Array([size]));
            U[key] = u;
        }
        return U[key];
    };

    // Multi-tensor dispatch helper. Splits a contiguous param range into
    // chunks of at most `maxElemsPerBinding` so the per-binding storage
    // size stays under the adapter's limit. Most modern adapters expose
    // ≥256 MB, so the wd block (~148 MB at 38M params) fits in one chunk;
    // the chunking falls back gracefully on adapters limited to 128 MB.
    // Chunk sizes are rounded down to multiples of 128 floats so each
    // sub-range offset satisfies minStorageBufferOffsetAlignment (256 B)
    // for both fp32 (256/4=64-aligned, 128≥64 ✓) and fp16-mirror chunks
    // (256/2=128-aligned, exactly the requirement).
    const layout = this.paramLayout;
    const use8bit = this.cfg.optimizer === '8bit';
    const maxBindingElems = Math.max(128,
        Math.floor((e.limits?.maxStorageBuffer ?? (128 * 1024 * 1024)) / F32 / 128) * 128);

    const forEachChunk = (offset, size, fn) => {
        let cursor = offset, left = size;
        while (left > 0) {
            const chunk = Math.min(left, maxBindingElems);
            fn(cursor, chunk);
            cursor += chunk;
            left   -= chunk;
        }
    };

    // 0) (Optional) pre-scale grads by 1/accumSteps so the norm reduce and
    //    AdamW's 2nd moment match single-step magnitudes. Single dispatch
    //    over mega_g (chunked if needed) — all grads are contiguous.
    if (accumSteps > 1) {
        forEachChunk(0, layout.total_size, (off, n) => {
            setAndDispatch('scale',
                [subRange(this._megaG, off, n), sizeUniform(n), U.accum_scale],
                Math.ceil(n / 256));
        });
    }

    // 1) Reduce ||g||² → norm_sq (atomic-add over chunks of mega_g).
    forEachChunk(0, layout.total_size, (off, n) => {
        setAndDispatch('reduce_norm_sq',
            [subRange(this._megaG, off, n), ag.norm_sq, sizeUniform(n)],
            Math.min(Math.ceil(n / 256), 4096));
    });

    // 2) Compute gradNorm + clipScale
    setAndDispatch('finalize_grad_stats',
        [ag.norm_sq, ag.grad_stats, U.adam_clip],
        0, 1);

    // 3) AdamW update.
    //   fp32 path: 2 sub-range dispatch sequences — wd block (dense
    //     matrices, adam_hp) then no-wd block (RMSNorm γ, adam_hp_no_wd).
    //     Each block is one dispatch unless it exceeds the adapter's
    //     binding limit, in which case it splits into 64-float-aligned
    //     chunks. Down from 74 per-tensor dispatches.
    //   8-bit path: per-tensor as before (packed state isn't contiguous
    //     across params; fusing it would need a separate restructure).
    // Mixed-precision fp32 path uses the fused adamw_update_f16 kernel which
    // writes the f16 mirror inline (mega_w → mega_w16 sub-range). 8-bit path
    // has no fused variant yet — it falls back to the post-loop cast.
    const fp32Mixed = !use8bit && this.cfg.precision === 'mixed';
    if (use8bit) {
        for (const p of this.params) {
            const hpUniform = p.apply_wd ? U.adam_hp : U.adam_hp_no_wd;
            setAndDispatch('adamw_8bit_update',
                [p.w, p.g, p.m_packed, p.v_packed, p.m_scale, p.v_scale,
                 ag.grad_stats, sizeUniform(p.size), hpUniform, U.adam_bias],
                p.nBlocks);
        }
    } else {
        const kernelName = fp32Mixed ? 'adamw_update_f16' : 'adamw_update';
        const dispatchBlock = (blockOffset, blockSize, hpUniform) => {
            forEachChunk(blockOffset, blockSize, (off, n) => {
                const bufs = [
                    subRange(this._megaW, off, n),
                    subRange(this._megaG, off, n),
                    subRange(this._megaM, off, n),
                    subRange(this._megaV, off, n),
                    ag.grad_stats,
                    sizeUniform(n), hpUniform, U.adam_bias,
                ];
                if (fp32Mixed) bufs.push(subRangeF16(this._megaW16, off, n));
                setAndDispatch(kernelName, bufs, Math.ceil(n / 256));
            });
        };
        dispatchBlock(layout.wd_offset,    layout.wd_size,    U.adam_hp);
        dispatchBlock(layout.no_wd_offset, layout.no_wd_size, U.adam_hp_no_wd);
    }

    // 4) Mixed precision (8-bit only): per-tensor cast_f32_to_f16 → mega_w16
    //    sub-range. fp32 mixed-precision path skips this loop because the
    //    cast is fused into adamw_update_f16 above.
    if (this.cfg.precision === 'mixed' && use8bit) {
        for (const p of this._weightPairs()) {
            setAndDispatch('cast_f32_to_f16',
                [p.master, p.owner[p.f16Key], sizeUniform(p.size)],
                Math.ceil(p.size / 256));
        }
    }

    if (sharedPass) sharedPass.end();
    if (profile) e.resolveTimestamps(enc, tp);
    dev.queue.submit([enc.finish()]);

    if (profile) {
        opts._profileStep = await e.readTimestamps(tp);
    }
}
