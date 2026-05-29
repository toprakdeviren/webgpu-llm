// webgpu-llm — train BPE tokenizers and small transformer LLMs in the browser on WebGPU.
// Subpath imports ('webgpu-llm/bpe', 'webgpu-llm/llm') are recommended for tree-shaking.
export * from './src/bpe/index.js';
export * from './src/llm/index.js';
export { setVerbose, setLogger } from './src/log.js';   // explicit: avoids star-export ambiguity
