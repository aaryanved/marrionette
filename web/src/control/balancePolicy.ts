import { configureOnnxRuntime, ort } from '../onnxRuntime.js';
import { OBSERVATION_SIZE } from '@marionette/control';
import { ROBOT } from '@marionette/retarget';

/**
 * The residual balance policy, running in the browser.
 *
 * ONNX Runtime's inference is asynchronous and the physics loop is not, so
 * the policy cannot be called from inside a step. Instead it runs once per
 * animation frame against the latest simulator state, and the controller
 * uses the most recent residual it produced. That costs up to one frame of
 * lag — about 16 ms against a 20 ms control period — which is small next to
 * the 0.31 s time constant of the robot falling over.
 *
 * Normalization is inside the exported graph, so there is nothing to keep in
 * sync here beyond the observation layout itself, which
 * `control/tests/observation.test.ts` pins to the training environment.
 */

const MODEL_URL = '/models/balance.onnx';

export class BalancePolicy {
  /** Latest residual, in [-1, 1] per joint. Zero until the first inference. */
  readonly residual = new Float32Array(ROBOT.joints.length);

  private inFlight = false;
  private disposed = false;
  private inferences = 0;
  private totalMs = 0;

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

  get averageMs(): number {
    return this.inferences ? this.totalMs / this.inferences : 0;
  }

  /**
   * Run one inference against `observation`, if the previous one has
   * finished. Dropping a request is the right behaviour: a queue of stale
   * observations would make the lag worse, not better.
   */
  update(observation: Float32Array): void {
    if (this.inFlight || this.disposed) return;
    this.inFlight = true;
    this.input.set(observation);

    const started = performance.now();
    this.session
      .run({ observation: this.tensor })
      .then((outputs) => {
        const values = outputs.residual?.data as Float32Array | undefined;
        if (values && !this.disposed) this.residual.set(values);
        this.totalMs += performance.now() - started;
        this.inferences += 1;
      })
      .catch(() => {
        // A failed inference leaves the last residual in place, which is the
        // safe thing: the controller keeps doing what it was doing.
      })
      .finally(() => {
        this.inFlight = false;
      });
  }

  /** Forget the last residual, so a reset does not carry a stale correction. */
  clear(): void {
    this.residual.fill(0);
  }

  async dispose(): Promise<void> {
    this.disposed = true;
    await this.session.release();
  }
}
