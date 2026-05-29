// Tiny opt-in logger. The library is SILENT by default so it never spams a
// consumer's console. Progress/info goes through log(); warnings and errors
// keep using console.warn/console.error directly (always surfaced).
//
//   import { setVerbose } from 'webgpu-llm/bpe';   // or 'webgpu-llm/llm'
//   setVerbose(true);                               // route info logs to the console
//   setLogger((...a) => myPanel.push(a));           // or capture them yourself

let _log = () => {};

/** Internal: info/progress logging. No-op unless enabled via setVerbose/setLogger. */
export function log(...args) { _log(...args); }

/** Enable (true) or disable (false) info logging to the console. Off by default. */
export function setVerbose(on) { _log = on ? console.log.bind(console) : () => {}; }

/** Route info logs to your own sink. Pass a function, or null/undefined to silence. */
export function setLogger(fn) { _log = typeof fn === 'function' ? fn : () => {}; }
