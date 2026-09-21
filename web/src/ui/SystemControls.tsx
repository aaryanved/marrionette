import type { SimulationRuntime, RuntimeStats } from '../runtime.js';

interface Props {
  runtime: SimulationRuntime | null;
  sim: RuntimeStats | null;
}

/**
 * The two switches that make this an experiment rather than a video.
 *
 * Both default on. Turning either off shows what the robot does without it,
 * which is the whole argument for having built them.
 */
export function SystemControls({ runtime, sim }: Props) {
  const rigOn = sim?.support.enabled ?? true;
  const policyOn = sim?.policy === 'residual';

  return (
    <div className="switches">
      <Switch
        label="Support rig"
        detail={rigOn ? 'holding' : 'unassisted'}
        checked={rigOn}
        disabled={!runtime}
        onChange={(next) => runtime?.setSupportEnabled(next)}
      />
      <Switch
        label="Balance policy"
        detail={policyOn ? 'residual' : 'PD only'}
        checked={policyOn}
        disabled={!runtime}
        onChange={(next) => runtime?.setPolicyEnabled(next)}
      />
      <button type="button" className="button button--quiet" onClick={() => runtime?.reset()}>
        Reset
      </button>
    </div>
  );
}

function Switch({
  label,
  detail,
  checked,
  disabled,
  onChange,
}: {
  label: string;
  detail: string;
  checked: boolean;
  disabled: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className="switch" data-on={checked}>
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(event) => onChange(event.target.checked)}
      />
      <span className="switch__track" aria-hidden="true">
        <span className="switch__thumb" />
      </span>
      <span className="switch__text">
        <span className="switch__label">{label}</span>
        <span className="switch__detail">{detail}</span>
      </span>
    </label>
  );
}
