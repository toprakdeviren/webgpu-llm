// webgpu-llm/llm — WebGPU transformer training + inference engine
export { LLMEngine, MAX_WG_DIM, dispatch1D, wgCount } from './engine.js';
export { Model } from './model.js';
export { setVerbose, setLogger } from '../log.js';   // info logs are off by default
