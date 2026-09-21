import { useCallback, useEffect, useRef, useState } from 'react';
import { usePoseStream } from './hooks/usePoseStream.js';
import type { RetargetStatus } from './retarget/client.js';
import type { SimulationRuntime, RuntimeStats } from './runtime.js';
import { CameraPanel } from './ui/CameraPanel.js';
import { CameraPicker } from './ui/CameraPicker.js';
import { Masthead } from './ui/Masthead.js';
import { PushControl } from './ui/PushControl.js';
import { Stage } from './ui/Stage.js';
import { StatusBanner } from './ui/StatusBanner.js';
import { SystemControls } from './ui/SystemControls.js';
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

        <div className="stage__overlay stage__overlay--top">
          <Masthead />
          <Telemetry
            stream={stream}
            source={source}
            sim={simStats}
            retarget={retargetStatus}
          />
        </div>

        <div className="stage__overlay stage__overlay--banner">
          <StatusBanner sim={simStats} />
        </div>

        <div className="stage__overlay stage__overlay--bottom">
          <div className="dock">
            <div className="dock__group dock__group--camera">
              <CameraPanel stream={stream} status={status} />
              <CameraPicker stream={stream} status={status} />
            </div>

            <div className="dock__group">
              <PushControl runtime={runtime} disabled={simStats?.drive !== 'dynamic'} />
            </div>

            <div className="dock__group dock__group--system">
              <SystemControls runtime={runtime} sim={simStats} />
            </div>
          </div>
        </div>
      </section>
    </main>
  );
}
