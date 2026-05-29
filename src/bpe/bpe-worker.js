/**
 * BPE Training Worker
 *
 * Runs the entire BPE training pipeline off the main thread:
 *   1. Sets up its own GPUDevice (WebGPU is available in workers)
 *   2. Compiles pipelines from bpe.wgsl
 *   3. Runs the merge loop with zero main-thread blocking
 *   4. Posts progress + final result back via postMessage
 *
 * Messages IN:
 *   { cmd: 'train', corpus: ArrayBuffer, vocabSize: number, preTokenize: bool }
 *   { cmd: 'setProfileMode', mode: 'off' | 'once' | 'continuous' }
 *
 * Messages OUT:
 *   { type: 'progress', ... }
 *   { type: 'done', result: TrainingResult }
 *   { type: 'error', message: string }
 *   { type: 'log', text: string }
 *   { type: 'profile', snap: ProfileSnapshot }
 */

// We import the pure-logic modules (no DOM dependencies)
import { BPEEngine } from './engine.js';
import { BPETrainer } from './trainer.js';

let engine = null;
let activeTrainer = null;

// Latest profile mode requested by the main thread. Buffered here because
// setProfileMode can arrive during handleTrain's async setup (between
// `await ensureEngine()` and the `activeTrainer = trainer` line); without
// the buffer the message would no-op and the trainer would start with
// the stale 'off' default.
let pendingProfileMode = 'off';

/**
 * Initialize GPU device + compile pipelines (once per worker lifetime)
 */
async function ensureEngine() {
    if (engine) return engine;
    engine = new BPEEngine();
    await engine.init();
    postMessage({ type: 'log', text: `[worker] GPU engine ready (${Object.keys(engine.pipelines).length} kernels)` });
    return engine;
}

/**
 * Handle training request from main thread
 */
async function handleTrain({ corpus, vocabSize, preTokenized, wordStarts, profileMode }) {
    // Seed pendingProfileMode with whatever the train command bundled. A
    // setProfileMode that arrives DURING ensureEngine() will overwrite this
    // before we read it again below.
    if (profileMode) pendingProfileMode = profileMode;

    const eng = await ensureEngine();
    const trainer = new BPETrainer(eng);
    activeTrainer = trainer;

    // Apply the most recent profile mode signal — either the bundled one
    // from the train command, or a setProfileMode that arrived during the
    // ensureEngine() await above (which updated pendingProfileMode but
    // couldn't reach a trainer yet).
    if (pendingProfileMode !== 'off' && eng.hasTimestampQuery) {
        try { trainer.setProfileMode(pendingProfileMode); } catch (_) {}
    }

    // Surface per-batch profile snapshots to the main thread. Worker does
    // no aggregation — the consumer owns the snapshot list and rendering.
    trainer.onProfileSnapshot((snap) => {
        postMessage({ type: 'profile', snap });
    });

    // corpus arrives as ArrayBuffer — wrap as Uint8Array
    const corpusBytes = new Uint8Array(corpus);

    postMessage({ type: 'log', text: `[worker] Training: ${corpusBytes.length} bytes → ${vocabSize} vocab` });

    try {
        const result = await trainer.train(corpusBytes, {
            targetVocabSize: vocabSize,
            preTokenizer: null,  // pre-tokenize before sending to the worker; null = byte-level
            onProgress: (progress) => {
                postMessage({ type: 'progress', ...progress });
            },
        });

        // Transfer result back
        postMessage({
            type: 'done',
            result: {
                vocab: result.vocab,
                vocabStrings: result.vocabStrings,
                vocabSize: result.vocabSize,
                merges: result.merges,
                trainingTime: result.trainingTime,
            },
        });
    } finally {
        activeTrainer = null;
    }
}

// ─── Message Handler ────────────────────────────────────────

// Guard against re-entrant 'train' commands. JS workers are single-threaded
// but async handlers interleave on await — concurrent trainings would corrupt
// the shared engine's ping-pong buffers.
let trainingBusy = false;

self.onmessage = async (e) => {
    const { cmd } = e.data;

    try {
        switch (cmd) {
            case 'train':
                if (trainingBusy) {
                    postMessage({ type: 'error', message: 'Training already in progress' });
                    return;
                }
                trainingBusy = true;
                try {
                    await handleTrain(e.data);
                } finally {
                    trainingBusy = false;
                }
                break;

            case 'setProfileMode':
                // Always update the buffer so handleTrain can read it after
                // it finishes ensureEngine(). Also live-update if a trainer
                // is already running.
                pendingProfileMode = e.data.mode;
                if (activeTrainer) {
                    try {
                        activeTrainer.setProfileMode(e.data.mode);
                    } catch (err) {
                        postMessage({ type: 'log', text: `[worker] profile mode error: ${err.message}` });
                    }
                }
                break;

            case 'ping':
                postMessage({ type: 'pong' });
                break;

            default:
                postMessage({ type: 'error', message: `Unknown command: ${cmd}` });
        }
    } catch (err) {
        trainingBusy = false;
        postMessage({ type: 'error', message: err.message, stack: err.stack });
    }
};

postMessage({ type: 'log', text: '[worker] BPE worker loaded' });
