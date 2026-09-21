import { configureOnnxRuntime, ort } from '../onnxRuntime.js';
import { OBSERVATION_SIZE } from '@marionette/control';

/**
 * The residual balance policy.
 *
 * Runs inside the retargeting worker, alongside the lifting model. That is
 * partly architectural — inference is off the render thread — and mostly
 * mundane: ONNX Runtime's WASM payload is 14 MB, and a second instance on
 * the main thread doubled the cold-load transfer for the sake of two small
 * matrix multiplies.
 *
 * Inference is asynchronous and the physics loop is not, so the controller
 * uses the most recent residual rather than waiting for a fresh one. That
 * costs a frame or so of lag against a robot whose falling time constant is
 * 0.31 s.
 *
 * Normalization is inside the exported graph, so there is nothing to keep in
 * sync here beyond the observation layout itself, which
 * `control/tests/observation.test.ts` pins to the training environment.
 */

const MODEL_URL = '/models/balance.onnx';

export class BalancePolicy {
  private disposed = false;

  private constructor(
    private readonly session: ort.InferenceSession,
    private readonly input: Float32Array,
    private readonly tensor: ort.Tensor,
  ) {}

  static async load(): Promise<BalancePolicy> {
    configureOnnxRuntime();
    const session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    const input = new Float32Array(OBSERVATION_SIZE);
    return new BalancePolicy(
      session,
      input,
      new ort.Tensor('float32', input, [1, OBSERVATION_SIZE]),
    );
  }

  /** One inference. Returns null if the session has been disposed. */
  async infer(observation: Float32Array): Promise<Float32Array | null> {
    if (this.disposed) return null;
    this.input.set(observation);
    const outputs = await this.session.run({ observation: this.tensor });
    const values = outputs.residual?.data as Float32Array | undefined;
    return values ?? null;
  }

  async dispose(): Promise<void> {
    this.disposed = true;
    await this.session.release();
  }
}
