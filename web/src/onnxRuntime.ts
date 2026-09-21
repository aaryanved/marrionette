import * as ort from 'onnxruntime-web/wasm';
// The runtime's own loader is handed explicit asset URLs, so the bundler
// emits both files and they are served from this origin in dev and in
// production alike.
import ortWasmUrl from './vendor/onnx/ort-wasm-simd-threaded.wasm?url';
import ortLoaderUrl from './vendor/onnx/ort-wasm-simd-threaded.mjs?url';

/**
 * Configure ONNX Runtime Web, once per JavaScript context.
 *
 * `ort.env` is module-global, and a worker is a different context from the
 * main thread, so both have to do this. Forgetting it in one of them does
 * not fail loudly: the runtime falls back to fetching its WASM from a
 * default path, that 404s, and the model simply never loads. The lifting
 * model and the balance policy each load in a different context, and that
 * is exactly how it went wrong the first time.
 */
export function configureOnnxRuntime(): void {
  ort.env.wasm.wasmPaths = { wasm: ortWasmUrl, mjs: ortLoaderUrl };
  // Single-threaded: the threaded build needs cross-origin isolation
  // headers we deliberately do not set.
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
}

export { ort };
