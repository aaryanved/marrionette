import { useCallback, useRef, useState } from 'react';
import { usePoseStream } from './hooks/usePoseStream.js';
import type { SimulationRuntime, RuntimeStats } from './runtime.js';
import { CameraGate } from './ui/CameraGate.js';
import { CameraPanel } from './ui/CameraPanel.js';
import { Stage } from './ui/Stage.js';
import { Telemetry } from './ui/Telemetry.js';

export function App() {
  const { stream, status, source } = usePoseStream();
  const runtimeRef = useRef<SimulationRuntime | null>(null);
  const [simStats, setSimStats] = useState<RuntimeStats | null>(null);

  const onRuntime = useCallback((runtime: SimulationRuntime | null) => {
    runtimeRef.current = runtime;
  }, []);

  return (
    <main className="app">
      <section className="stage">
        <Stage onStats={setSimStats} onRuntime={onRuntime} />
        <div className="stage__hud">
          <h1 className="wordmark">Marionette</h1>
          <Telemetry stream={stream} source={source} sim={simStats} />
        </div>
        <div className="stage__controls">
          <CameraPanel stream={stream} status={status} />
          <div className="stage__actions">
            <CameraGate
              status={status}
              onRequest={() => void stream.requestCamera()}
              onRelease={() => void stream.releaseCamera()}
            />
            <button
              type="button"
              className="button button--quiet"
              onClick={() => runtimeRef.current?.reset()}
            >
              Reset
            </button>
          </div>
        </div>
      </section>
    </main>
  );
}
