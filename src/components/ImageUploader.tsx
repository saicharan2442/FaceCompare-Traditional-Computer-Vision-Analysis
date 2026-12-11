"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, CameraOff, FileImage, Upload, X } from "lucide-react";
import ImagePreview from "@/components/ImagePreview";
import AnalysisDetails from "@/components/AnalysisDetails";
import { formatBytes } from "@/services/api";
import type { ValidationReport } from "@/types/comparison";

export type SlotStatus = "idle" | "validating" | "valid" | "invalid";

export interface SlotState {
  file: File | null;
  previewUrl: string | null;
  report: ValidationReport | null;
  error: { code: string; message: string } | null;
  status: SlotStatus;
  timingMs: number | null;
}

export const EMPTY_SLOT: SlotState = {
  file: null,
  previewUrl: null,
  report: null,
  error: null,
  status: "idle",
  timingMs: null,
};

const ACCEPTED = [".jpg", ".jpeg", ".png", ".webp"];
const MAX_BYTES = 10 * 1024 * 1024;

interface Props {
  index: 1 | 2;
  state: SlotState;
  onChange: (state: SlotState) => void;
  disabled?: boolean;
}

/** One specimen plate: drag-and-drop, file picker, preview, live validation. */
export default function ImageUploader({ index, state, onChange, disabled }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const cameraRequest = useRef(0);
  const [dragging, setDragging] = useState(false);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraLoading, setCameraLoading] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const slotId = `specimen-0-${index}`;
  const imageRole = index === 1 ? "reference image" : "new capture";

  const accept = useCallback(
    (file: File) => {
      const ext = file.name.toLowerCase().slice(file.name.lastIndexOf("."));
      if (file.size === 0) {
        onChange({
          ...EMPTY_SLOT,
          file,
          status: "invalid",
          error: { code: "EMPTY_UPLOAD", message: "The selected file is empty (0 bytes)." },
        });
        return;
      }
      if (!ACCEPTED.includes(ext)) {
        onChange({
          ...EMPTY_SLOT,
          file,
          status: "invalid",
          error: {
            code: "UNSUPPORTED_FORMAT",
            message: `'.${ext.replace(".", "")}' is not supported. Use JPG, JPEG, PNG or WEBP.`,
          },
        });
        return;
      }
      if (file.size > MAX_BYTES) {
        onChange({
          ...EMPTY_SLOT,
          file,
          status: "invalid",
          error: {
            code: "PAYLOAD_TOO_LARGE",
            message: `${formatBytes(file.size)} exceeds the 10 MB per-image limit.`,
          },
        });
        return;
      }
      const previous = state.previewUrl;
      const previewUrl = URL.createObjectURL(file);
      if (previous) URL.revokeObjectURL(previous);
      onChange({
        file,
        previewUrl,
        report: null,
        error: null,
        status: "idle",
        timingMs: null,
      });
    },
    [onChange, state.previewUrl],
  );

  const stopCamera = useCallback(() => {
    cameraRequest.current += 1;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    setCameraActive(false);
    setCameraLoading(false);
    setCameraError(null);
  }, []);

  const startCamera = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError("Live camera access requires HTTPS or localhost in a supported browser.");
      return;
    }

    const requestId = ++cameraRequest.current;
    setCameraError(null);
    setCameraLoading(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "user" } },
        audio: false,
      });
      if (cameraRequest.current !== requestId) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;
      setCameraActive(true);
    } catch (error: unknown) {
      if (cameraRequest.current !== requestId) return;
      const errorName = error instanceof DOMException ? error.name : "";
      setCameraError(
        errorName === "NotAllowedError" || errorName === "SecurityError"
          ? "Camera permission was denied. Allow camera access in your browser and try again."
          : errorName === "NotFoundError"
            ? "No camera was found on this device."
            : "Could not open the camera. Check that it is connected and not in use.",
      );
    } finally {
      if (cameraRequest.current === requestId) setCameraLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!cameraActive) return;
    const stream = streamRef.current;
    const video = videoRef.current;
    if (!stream || !video) return;

    video.srcObject = stream;
    void video.play().catch(() => {
      if (streamRef.current !== stream) return;
      setCameraError("The camera opened, but its live preview could not start.");
      setCameraActive(false);
    });

    return () => {
      video.srcObject = null;
      if (streamRef.current === stream) {
        stream.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }
    };
  }, [cameraActive]);

  useEffect(
    () => () => {
      cameraRequest.current += 1;
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    },
    [],
  );

  const captureImage = useCallback(() => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0 || video.videoHeight === 0) {
      setCameraError("The camera preview is not ready yet. Wait a moment and try again.");
      return;
    }

    const requestId = cameraRequest.current;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    if (!context) {
      setCameraError("Could not capture an image from the camera.");
      return;
    }
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (cameraRequest.current !== requestId) return;
        if (!blob) {
          setCameraError("The camera image could not be encoded.");
          return;
        }
        const capturedAt = Date.now();
        const file = new File([blob], `facecompare-capture-${capturedAt}.jpg`, {
          type: "image/jpeg",
          lastModified: capturedAt,
        });
        stopCamera();
        accept(file);
      },
      "image/jpeg",
      0.92,
    );
  }, [accept, stopCamera]);

  const clear = useCallback(() => {
    stopCamera();
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    onChange(EMPTY_SLOT);
    if (inputRef.current) inputRef.current.value = "";
  }, [onChange, state.previewUrl, stopCamera]);

  const statusTag =
    state.status === "validating" ? (
      <span className="fc-tag fc-tag--accent fc-blink">validating</span>
    ) : state.status === "valid" ? (
      <span className="fc-tag fc-tag--ok">validated</span>
    ) : state.status === "invalid" ? (
      <span className="fc-tag fc-tag--warn">rejected</span>
    ) : (
      <span className="fc-tag fc-tag--idle">empty</span>
    );

  return (
    <section
      className={`fc-plate ${
        state.status === "invalid" ? "fc-plate--error" : state.file ? "fc-plate--active" : ""
      }`}
      aria-label={imageRole}
    >
      <header className="flex items-center gap-3 border-b border-rule px-4 py-3">
        <span className="fc-micro-strong">{imageRole}</span>
        <span className="h-3 w-px bg-rule-2" />
        {statusTag}
        <div className="ml-auto flex items-center gap-2">
          {state.file && !cameraActive ? (
            <>
              <button
                type="button"
                className="fc-icon-btn"
                onClick={() => inputRef.current?.click()}
                disabled={disabled}
                title="Replace image"
                aria-label={`Replace ${imageRole}`}
              >
                <FileImage size={14} strokeWidth={1.8} />
              </button>
              <button
                type="button"
                className="fc-icon-btn"
                onClick={clear}
                disabled={disabled}
                title="Remove image"
                aria-label={`Remove ${imageRole}`}
              >
                <X size={14} strokeWidth={1.8} />
              </button>
            </>
          ) : null}
          {index === 2 ? (
            <button
              type="button"
              className="fc-icon-btn"
              onClick={() => {
                if (cameraActive) stopCamera();
                else void startCamera();
              }}
              disabled={disabled || cameraLoading}
              title={cameraActive ? "Close live camera" : "Use live camera"}
              aria-label={cameraActive ? "Close live camera" : "Start live camera"}
              aria-pressed={cameraActive}
            >
              {cameraActive ? (
                <CameraOff size={14} strokeWidth={1.8} />
              ) : (
                <Camera size={14} strokeWidth={1.8} />
              )}
            </button>
          ) : null}
        </div>
      </header>

      <div className="p-4">
        {cameraActive ? (
          <div className="space-y-2">
            <div className="fc-frame relative aspect-[4/3] overflow-hidden bg-ink">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                aria-label="Live camera preview"
                className="h-full w-full object-cover"
              />
              <span className="fc-callout left-2 top-2">live preview</span>
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                className="fc-btn"
                onClick={captureImage}
                disabled={disabled}
              >
                <Camera size={14} strokeWidth={2} />
                capture and compare
              </button>
              <button
                type="button"
                className="fc-btn fc-btn--ghost"
                onClick={stopCamera}
                disabled={disabled}
              >
                cancel
              </button>
            </div>
          </div>
        ) : (
          <div
            role="button"
            tabIndex={0}
            aria-label={`Upload ${imageRole}`}
            className={`fc-slot ${dragging ? "fc-slot--over" : ""} block w-full cursor-pointer text-left`}
            onClick={() => inputRef.current?.click()}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                inputRef.current?.click();
              }
            }}
            onDragOver={(event) => {
              event.preventDefault();
              if (!disabled) setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              if (disabled) return;
              const dropped = event.dataTransfer.files?.[0];
              if (dropped) accept(dropped);
            }}
          >
            <ImagePreview
              src={state.previewUrl}
              alt={`Preview of ${imageRole}`}
              width={state.report?.width}
              height={state.report?.height}
              scanning={state.status === "validating"}
              emptyHint={
                index === 1
                  ? "Upload the enrolled/reference face photograph."
                  : "Upload a new face capture or use the live camera."
              }
            />
          </div>
        )}

        {cameraLoading ? (
          <p className="fc-micro mt-2 fc-blink">requesting camera permission…</p>
        ) : null}
        {cameraError ? (
          <p className="mt-2 border-l-2 border-warn bg-warn-soft px-3 py-2 text-[12.5px] text-warn">
            {cameraError}
          </p>
        ) : null}

        <input
          ref={inputRef}
          id={slotId}
          type="file"
          className="sr-only"
          accept={ACCEPTED.join(",")}
          disabled={disabled}
          onChange={(event) => {
            const picked = event.target.files?.[0];
            if (picked) accept(picked);
          }}
        />

        <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1.5 border-t border-rule pt-3">
          <div className="col-span-2 flex items-center gap-2">
            <Upload size={12} strokeWidth={2} className="shrink-0 text-ink-3" />
            <dt className="sr-only">File</dt>
            <dd className="fc-num truncate text-[12.5px] text-ink">
              {state.file?.name ?? "—"}
            </dd>
          </div>
          <div>
            <dt className="fc-micro">bytes</dt>
            <dd className="fc-num text-[12.5px] text-ink-2">
              {state.file ? formatBytes(state.file.size) : "—"}
            </dd>
          </div>
          <div>
            <dt className="fc-micro">decoded</dt>
            <dd className="fc-num text-[12.5px] text-ink-2">
              {state.report?.width && state.report?.height
                ? `${state.report.width}×${state.report.height}`
                : "—"}
            </dd>
          </div>
          <div>
            <dt className="fc-micro">format</dt>
            <dd className="fc-num text-[12.5px] text-ink-2">
              {state.report?.detected_format ?? "—"}
            </dd>
          </div>
          <div>
            <dt className="fc-micro">exif</dt>
            <dd className="fc-num text-[12.5px] text-ink-2">
              {state.report
                ? `${state.report.exif_orientation}${state.report.exif_orientation_applied ? " applied" : ""}`
                : "—"}
            </dd>
          </div>
        </dl>

        <details
          className="mt-3 border-t border-rule pt-3"
          open={Boolean(state.error)}
        >
          <summary className="fc-micro cursor-pointer">image validation details</summary>
          <AnalysisDetails
            report={state.report}
            error={state.error}
            timingMs={state.timingMs}
            sideLabel={imageRole}
          />
        </details>
      </div>
    </section>
  );
}
