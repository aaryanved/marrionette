import { describe, expect, it } from 'vitest';
import { constraintsFor, preferredCamera, type CameraDevice } from '../src/pose/cameras.js';

function device(label: string, deviceId = label): CameraDevice {
  const continuity = /iphone|ipad|continuity/i.test(label);
  return {
    deviceId,
    label,
    continuity,
    builtIn: !continuity && /facetime|built-?in|internal|integrated/i.test(label),
  };
}

/**
 * The whole reason this code exists: a Mac with a phone nearby will hand you
 * the phone. Picking a camera that might be in someone's pocket is not a
 * sensible default for a motion capture demo.
 */
describe('preferredCamera', () => {
  it('prefers the laptop lens over an iPhone', () => {
    const cameras = [device("Aaryan's iPhone Camera"), device('FaceTime HD Camera')];
    expect(preferredCamera(cameras)?.label).toBe('FaceTime HD Camera');
  });

  it('prefers an external webcam over a phone', () => {
    const cameras = [device('iPad Camera'), device('Logitech BRIO')];
    expect(preferredCamera(cameras)?.label).toBe('Logitech BRIO');
  });

  it('takes the phone rather than nothing', () => {
    const cameras = [device('iPhone Camera')];
    expect(preferredCamera(cameras)?.label).toBe('iPhone Camera');
  });

  it('handles having no cameras at all', () => {
    expect(preferredCamera([])).toBeNull();
  });

  it('does not mistake a normal camera for a phone', () => {
    // "Integrated Camera" is what most Windows laptops report.
    const cameras = [device('Integrated Camera')];
    expect(cameras[0]!.continuity).toBe(false);
    expect(preferredCamera(cameras)?.label).toBe('Integrated Camera');
  });
});

describe('constraintsFor', () => {
  it('pins an exact device when one is chosen', () => {
    const video = constraintsFor('abc123').video as MediaTrackConstraints;
    expect(video.deviceId).toEqual({ exact: 'abc123' });
  });

  it('asks for anything when no device is chosen', () => {
    const video = constraintsFor(null).video as MediaTrackConstraints;
    expect(video.deviceId).toBeUndefined();
    expect(video.width).toEqual({ ideal: 640 });
  });

  it('never asks for audio', () => {
    expect(constraintsFor(null).audio).toBe(false);
    expect(constraintsFor('abc').audio).toBe(false);
  });
});
