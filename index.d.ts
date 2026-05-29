// Hand-written types for webgpu-llm. GPU objects are typed loosely (any) to stay
// dependency-free; install @webgpu/types in your project for full WebGPU typing.

declare module 'webgpu-llm/bpe' {
  export class BPEEngine {
    init(): Promise<this>;
    readonly device: any;        // GPUDevice
    readonly pipelines: Record<string, any>;
    readonly limits: any;
    readonly hasTimestampQuery: boolean;
    beginTimestamps(): { querySet: any; entries: any[]; cursor: number; next(name: string): void };
    resolveTimestamps(encoder: any, tp: any): void;
    readTimestamps(tp: any): Promise<Record<string, { count: number; totalNs: number; samplesNs: number[] }>>;
  }

  export class Vocab {
    constructor();
    addMerge(symbolA: number, symbolB: number): number;
    export(): string;
  }

  export interface TrainOptions {
    targetVocabSize?: number;
    /** Optional pre-tokenizer (see 'webgpu-llm/pretokenizer'); falls back to byte-level. */
    preTokenizer?: any;
    onProgress?: (progress: any) => void;
  }

  export class BPETrainer {
    constructor(engine: BPEEngine);
    train(input: Uint8Array | string, options?: TrainOptions): Promise<any>;
    setProfileMode(mode: 'off' | 'once' | 'continuous'): void;
    onProfileSnapshot(callback: (snapshot: any) => void): void;
    exportVocab(): string;
  }

  export class TrieTokenizer {
    constructor(engine: BPEEngine, trieData: ArrayBuffer, vocab: Vocab, options?: any);
    static fromVocab(engine: BPEEngine, vocab: Vocab, options?: any): TrieTokenizer;
    encodeBytes(bytes: Uint8Array): Promise<Uint32Array>;
    decode(tokens: ArrayLike<number>): Uint8Array;
    destroy(): void;
  }

  export function compileVocabToTrie(vocab: Vocab): ArrayBuffer;
  export function parseHeader(data: Uint8Array): any;
  export function parseTrieBuffers(data: Uint8Array, header: any): { nodes: any; edges: any };

  /** Info logging is off by default. Enable it to the console, or route it elsewhere. */
  export function setVerbose(on: boolean): void;
  export function setLogger(fn: ((...args: any[]) => void) | null): void;
}

declare module 'webgpu-llm/llm' {
  export class LLMEngine {
    init(): Promise<this>;
    readonly device: any;        // GPUDevice
    readonly pipelines: Record<string, any>;
    readonly limits: any;
  }

  /** Model config: d_model, n_heads, n_kv_heads, n_layers, d_ff_mult, activation, vocab_size, ... */
  export type ModelConfig = Record<string, any>;

  export class Model {
    constructor(engine: LLMEngine, cfg: ModelConfig);
    readonly cfg: ModelConfig;
    alloc(...args: any[]): any;
    forward(...args: any[]): any;
    backward(...args: any[]): any;
    step(cfg: Record<string, any>, accumSteps?: number): any;
  }

  export const MAX_WG_DIM: number;
  export function dispatch1D(pass: any, totalWorkgroups: number): void;
  export function wgCount(n: number, wg?: number): number;

  /** Info logging is off by default. Enable it to the console, or route it elsewhere. */
  export function setVerbose(on: boolean): void;
  export function setLogger(fn: ((...args: any[]) => void) | null): void;
}

declare module 'webgpu-llm' {
  export * from 'webgpu-llm/bpe';
  export * from 'webgpu-llm/llm';
  export function setVerbose(on: boolean): void;
  export function setLogger(fn: ((...args: any[]) => void) | null): void;
}
