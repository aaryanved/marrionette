/**
 * Choosing a camera.
 *
 * `getUserMedia({ video: true })` takes whatever the system calls the
 * default, and on a Mac that is very often an iPhone over Continuity Camera
 * rather than the laptop's own lens — a camera that may be in a pocket, in
 * another room, or about to ring. So the choice is made explicitly: built-in
 * cameras are preferred, the list is shown, and the selection is remembered.
 */

const STORAGE_KEY = 'marionette.camera';

export interface CameraDevice {
  deviceId: string;
  label: string;
  /** True for a camera physically part of this machine. */
  builtIn: boolean;
  /** True for an iPhone or iPad attached over Continuity Camera. */
  continuity: boolean;
}

/**
 * Labels macOS gives Continuity Camera devices. Matching on the label is
 * inelegant, but the platform exposes no other way to tell a phone on the
 * far side of the room from the lens above the screen.
 */
const CONTINUITY_PATTERNS = [/iphone/i, /ipad/i, /continuity/i];
const BUILT_IN_PATTERNS = [/facetime/i, /built-?in/i, /internal/i, /integrated/i];

function classify(label: string): Pick<CameraDevice, 'builtIn' | 'continuity'> {
  const continuity = CONTINUITY_PATTERNS.some((pattern) => pattern.test(label));
  return {
    continuity,
    builtIn: !continuity && BUILT_IN_PATTERNS.some((pattern) => pattern.test(label)),
  };
}

/**
 * List the cameras this browser will admit to.
 *
 * Labels are empty until camera permission has been granted at least once,
 * which is a privacy feature and not a bug: before then the list is
 * positional only.
 */
export async function listCameras(): Promise<CameraDevice[]> {
  if (!navigator.mediaDevices?.enumerateDevices) return [];

  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices
    .filter((device) => device.kind === 'videoinput')
    .map((device, index) => {
      const label = device.label || `Camera ${index + 1}`;
      return { deviceId: device.deviceId, label, ...classify(label) };
    });
}

/**
 * Pick a sensible default: a built-in camera if there is one, anything that
 * is not a phone otherwise, and only then a phone.
 */
export function preferredCamera(cameras: readonly CameraDevice[]): CameraDevice | null {
  if (cameras.length === 0) return null;
  return (
    cameras.find((camera) => camera.builtIn) ??
    cameras.find((camera) => !camera.continuity) ??
    cameras[0]!
  );
}

/** The camera chosen last time, if it is still attached. */
export function rememberedCamera(cameras: readonly CameraDevice[]): CameraDevice | null {
  let saved: string | null = null;
  try {
    saved = localStorage.getItem(STORAGE_KEY);
  } catch {
    // Private browsing, or storage disabled. Fall through to the default.
  }
  if (!saved) return null;
  return cameras.find((camera) => camera.deviceId === saved) ?? null;
}

export function rememberCamera(deviceId: string): void {
  try {
    localStorage.setItem(STORAGE_KEY, deviceId);
  } catch {
    // Not remembering a camera is a small loss; failing to start is not.
  }
}

/** Constraints for one specific camera, or for the best guess available. */
export function constraintsFor(deviceId: string | null): MediaStreamConstraints {
  return {
    video: deviceId
      ? { deviceId: { exact: deviceId }, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } }
      : { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
    audio: false,
  };
}
