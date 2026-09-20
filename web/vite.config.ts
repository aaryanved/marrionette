import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [react()],
  resolve: {
    // Pick ONNX Runtime's externally-loaded wasm build rather than the one
    // with the binary inlined as base64; see src/pose/lifting.ts.
    conditions: ['onnxruntime-web-use-extern-wasm'],
  },
  server: {
    port: 5173,
    // getUserMedia needs a secure context; localhost qualifies.
    host: '127.0.0.1',
  },
  build: {
    target: 'es2022',
    sourcemap: true,
  },
  worker: {
    format: 'es',
  },
});
