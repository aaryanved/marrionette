import { useEffect, useRef } from 'react';
import { drawSkeleton } from '../pose/overlay.js';
import type { PoseStream } from '../pose/poseStream.js';
import type { CameraStatus } from '../types.js';

interface Props {
  stream: PoseStream;
  status: CameraStatus;
}

/**
 * The camera preview with the landmark overlay drawn on top.
 *
 * Deliberately small: the robot is the subject, this is the instrument.
 */
export function CameraPanel({ stream, status }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const video = videoRef.current;
    if (video) stream.attachVideo(video);
  }, [stream]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    return stream.onFrame((frame) => {
      const { clientWidth, clientHeight } = canvas;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.round(clientWidth * dpr);
      const height = Math.round(clientHeight * dpr);
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      drawSkeleton(ctx, frame.landmarks, {
        state: frame.quality.state,
        mirrored: frame.source === 'camera',
        sourceAspect: frame.aspect,
      });
    });
  }, [stream]);

  const live = status.state === 'live';

  return (
    <div className="camera-panel" data-live={live}>
      <video ref={videoRef} playsInline muted autoPlay className="camera-panel__video" />
      <canvas ref={canvasRef} className="camera-panel__overlay" />
      <span className="camera-panel__badge">{live ? 'camera' : 'sample clip'}</span>
    </div>
  );
}
