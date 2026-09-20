import { usePoseStream } from './hooks/usePoseStream.js';
import { CameraGate } from './ui/CameraGate.js';
import { CameraPanel } from './ui/CameraPanel.js';
import { Stage } from './ui/Stage.js';
import { Telemetry } from './ui/Telemetry.js';

export function App() {
  const { stream, status, source } = usePoseStream();

  return (
    <main className="app">
      <section className="stage">
        <Stage stream={stream} />
        <div className="stage__hud">
          <h1 className="wordmark">Marionette</h1>
          <Telemetry stream={stream} source={source} />
        </div>
        <div className="stage__controls">
          <CameraPanel stream={stream} status={status} />
          <CameraGate
            status={status}
            onRequest={() => void stream.requestCamera()}
            onRelease={() => void stream.releaseCamera()}
          />
        </div>
      </section>
    </main>
  );
}
