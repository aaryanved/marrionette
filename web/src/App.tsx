import { useCallback, useEffect, useRef, useState } from 'react';
import { usePoseStream } from './hooks/usePoseStream.js';
import type { RetargetStatus } from './retarget/client.js';
import type { SimulationRuntime, RuntimeStats } from './runtime.js';
import { CameraGate } from './ui/CameraGate.js';
import { PushControl } from './ui/PushControl.js';
import { CameraPanel } from './ui/CameraPanel.js';
import { Stage } from './ui/Stage.js';
import { Telemetry } from './ui/Telemetry.js';

export function App() {
  const { stream, status, source } = usePoseStream();
  const runtimeRef = useRef<SimulationRuntime | null>(null);
  const [simStats, setSimStats] = useState<RuntimeStats | null>(null);
  const [retargetStatus, setRetargetStatus] = useState<RetargetStatus | null>(null);
  const [runtime, setRuntime] = useState<SimulationRuntime | null>(null);

  const onRuntime = useCallback((next: SimulationRuntime | null) => {
    runtimeRef.current = next;
    setRuntime(next);
  }, []);

  useEffect(() => {
    if (!runtime) return;
    return runtime.onRetargetStatus(setRetargetStatus);
  }, [runtime]);

  return (
    <main className="app">
      <section className="stage">
        <Stage stream={stream} onStats={setSimStats} onRuntime={onRuntime} />
        <div className="stage__hud">
          <h1 className="wordmark">Marionette</h1>
          <Telemetry
            stream={stream}
            source={source}
            sim={simStats}
            retarget={retargetStatus}
          />
        </div>
        <div className="stage__controls">
          <CameraPanel stream={stream} status={status} />
          <PushControl runtime={runtime} disabled={simStats?.drive !== 'dynamic'} />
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
