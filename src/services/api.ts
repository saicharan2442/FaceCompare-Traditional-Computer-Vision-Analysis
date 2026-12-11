import { ApiError } from "@/types/comparison";
import type {
  ComparisonResponse,
  HealthResponse,
  InfoResponse,
  ValidateResponse,
} from "@/types/comparison";

async function toApiError(response: Response): Promise<ApiError> {
  let code = "INTERNAL_ERROR";
  let message = `Request failed with status ${response.status}`;
  let details: Record<string, unknown> = {};
  try {
    const body = (await response.json()) as {
      error?: { code?: string; message?: string; details?: Record<string, unknown> };
      message?: string;
    };
    code = body.error?.code ?? code;
    message = body.error?.message ?? body.message ?? message;
    details = body.error?.details ?? {};
  } catch {
    /* non-JSON body: keep the generic message */
  }
  return new ApiError(code, message, response.status, details);
}

/** POST one image to the local Python engine for validation. */
export async function validateImage(file: File): Promise<ValidateResponse> {
  const form = new FormData();
  form.append("image", file, file.name);
  const started = performance.now();
  const response = await fetch("/api/v1/validate", { method: "POST", body: form });
  if (!response.ok) throw await toApiError(response);
  const payload = (await response.json()) as ValidateResponse;
  // Both transports are contractually required to report timing; fill in from
  // the client clock if a transport omits it rather than crashing the UI.
  payload.performance = payload.performance ?? {
    processing_time_ms: Number((performance.now() - started).toFixed(2)),
  };
  payload.warnings = payload.warnings ?? [];
  return payload;
}

/** Compare two images through the local Python engine. */
export async function compareImages(
  image1: File,
  image2: File,
): Promise<ComparisonResponse> {
  const form = new FormData();
  form.append("image1", image1, image1.name);
  form.append("image2", image2, image2.name);
  const response = await fetch("/api/v1/compare", {
    method: "POST",
    body: form,
  });
  if (!response.ok) throw await toApiError(response);
  return (await response.json()) as ComparisonResponse;
}

/** GET service metadata (formats, limits, methods, privacy flags). */
export async function fetchInfo(): Promise<InfoResponse> {
  const response = await fetch("/api/v1/info", { cache: "no-store" });
  if (!response.ok) throw await toApiError(response);
  return (await response.json()) as InfoResponse;
}

/** GET web-tier health plus Python engine reachability. */
export async function fetchHealth(): Promise<{
  ok: boolean;
  service: string;
  engine: { reachable: boolean; transport: string; latency_ms: number };
}> {
  const response = await fetch("/api/health", { cache: "no-store" });
  if (!response.ok) throw await toApiError(response);
  return (await response.json()) as {
    ok: boolean;
    service: string;
    engine: { reachable: boolean; transport: string; latency_ms: number };
  };
}

export type { HealthResponse };

/** Trigger a real browser download of a JSON payload (no template content). */
export function downloadJson(payload: unknown, filename: string): void {
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
