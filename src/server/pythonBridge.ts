/**
 * Server-side bridge to the local Python engine (decision D-005).
 *
 * Two transports, tried in order:
 *   1. the standalone FastAPI server at FACECOMPARE_API_URL (default :8000);
 *   2. `python3 -m app.cli …` spawned from `facecompare/backend`.
 *
 * Both run on this machine — uploaded bytes never leave the host. The temp
 * directory created for a subprocess call is always deleted, success or not.
 */

import { spawn } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

export const BACKEND_DIR = path.join(process.cwd(), "facecompare", "backend");

/**
 * Project-local dependency directory (decision D-008): the sandbox has no
 * working `venv`, and `pip --user` installs were wiped by an environment reset,
 * which took the engine offline. Dependencies therefore live inside the project
 * and are put on `PYTHONPATH` for every spawned interpreter.
 */
const LOCAL_SITE_PACKAGES = path.join(BACKEND_DIR, ".pypkgs");
const PYTHONPATH = [LOCAL_SITE_PACKAGES, process.env.PYTHONPATH]
  .filter((entry): entry is string => Boolean(entry))
  .join(path.delimiter);

const API_URL = (process.env.FACECOMPARE_API_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
const PYTHON_BIN = process.env.FACECOMPARE_PYTHON ?? "python3";

/** Mirrors `STATUS_BY_CODE` in backend/app/utils/errors.py. */
export function statusForCode(code: string): number {
  const map: Record<string, number> = {
    BAD_REQUEST: 400,
    EMPTY_UPLOAD: 400,
    MISSING_FILE: 400,
    INVALID_FIELD: 422,
    PAYLOAD_TOO_LARGE: 413,
    UNSUPPORTED_FORMAT: 415,
    CORRUPT_IMAGE: 422,
    IMAGE_TOO_LARGE: 422,
    IMAGE_TOO_MANY_PIXELS: 422,
    IMAGE_MEMORY_LIMIT: 422,
    FACE_NOT_FOUND: 422,
    MULTIPLE_FACES: 422,
    TIMEOUT: 504,
    CONCURRENCY_LIMIT: 503,
    SERVICE_UNAVAILABLE: 503,
    NOT_FOUND: 404,
    INTERNAL_ERROR: 500,
  };
  return map[code] ?? 422;
}

export interface TransportResult {
  source: "fastapi" | "cli";
  status: number;
  body: unknown;
}

/** Try the running FastAPI server; return `null` when it is not reachable. */
async function proxy(
  pathname: string,
  form: FormData,
  timeoutMs = 3500,
): Promise<TransportResult | null> {
  try {
    const response = await fetch(`${API_URL}${pathname}`, {
      method: "POST",
      body: form,
      signal: AbortSignal.timeout(timeoutMs),
    });
    const text = await response.text();
    return { source: "fastapi", status: response.status, body: JSON.parse(text) };
  } catch {
    return null;
  }
}

interface CliRun {
  code: number;
  stdout: string;
  stderr: string;
}

function runCli(args: string[], cwd: string, timeoutMs: number): Promise<CliRun> {
  return new Promise((resolve, reject) => {
    const child = spawn(/* turbopackIgnore: true */ PYTHON_BIN, ["-m", "app.cli", ...args], {
      cwd,
      env: { ...process.env, PYTHONUNBUFFERED: "1", PYTHONPATH },
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      reject(new Error(`python pipeline exceeded ${timeoutMs}ms`));
    }, timeoutMs);

    child.stdout.on("data", (chunk: Buffer) => {
      if (stdout.length < 4_000_000) stdout += chunk.toString("utf8");
    });
    child.stderr.on("data", (chunk: Buffer) => {
      if (stderr.length < 200_000) stderr += chunk.toString("utf8");
    });
    child.on("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      resolve({ code: code ?? 1, stdout, stderr });
    });
  });
}

const SAFE_EXT = new Set([".jpg", ".jpeg", ".png", ".webp"]);

function safeSuffix(filename: string): string {
  const ext = path.extname(filename || "").toLowerCase();
  return SAFE_EXT.has(ext) ? ext : ".bin";
}

interface ImagePayload {
  success?: boolean;
  error?: { code?: string };
  performance?: { processing_time_ms: number };
  warnings?: string[];
}

function engineError(run: CliRun): Error & { status: number } {
  const missing = run.stderr.includes("No module named");
  const message = missing
    ? "Missing Python dependencies — run `python3 -m pip install --target facecompare/backend/.pypkgs -r facecompare/backend/requirements.txt`."
    : `The local Python pipeline produced no output${run.stderr ? `: ${run.stderr.slice(0, 300)}` : ""}`;
  const error = new Error(message) as Error & { status: number };
  error.status = missing ? 503 : 503;
  return error;
}

/**
 * Run an image command against the engine: FastAPI first, local CLI fallback.
 * Both transports are normalised to one response shape (including
 * `performance.processing_time_ms`) before they reach the client.
 */
async function runImageCommand(
  pathname: string,
  cliCommand: "validate" | "detect",
  bytes: Uint8Array,
  filename: string,
): Promise<TransportResult> {
  const form = new FormData();
  form.append(
    "image",
    new Blob([new Uint8Array(bytes)], { type: "application/octet-stream" }),
    filename || "upload.bin",
  );

  const proxied = await proxy(pathname, form);
  if (proxied) return proxied;

  const dir = await mkdtemp(path.join(tmpdir(), "facecompare-web-"));
  const file = path.join(dir, `upload${safeSuffix(filename)}`);
  try {
    await writeFile(file, bytes);
    const started = Date.now();
    const run = await runCli(
      [cliCommand, "--file", file, ...(cliCommand === "validate" ? ["--field", "image"] : []), "--filename", filename || "upload"],
      BACKEND_DIR,
      60_000,
    );
    const elapsed = Date.now() - started;
    if (!run.stdout.trim()) throw engineError(run);

    const body = JSON.parse(run.stdout) as ImagePayload;
    if (body.success && !body.performance) {
      body.performance = { processing_time_ms: Number(elapsed.toFixed(2)) };
    }
    body.warnings = body.warnings ?? [];
    const status = body.success ? 200 : statusForCode(body.error?.code ?? "INTERNAL_ERROR");
    return { source: "cli", status, body };
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

/** Validate one image and return its full check report. */
export function validateImage(bytes: Uint8Array, filename: string): Promise<TransportResult> {
  return runImageCommand("/api/v1/validate", "validate", bytes, filename);
}

/** Detect the face in one image and return detection + quality analysis. */
export function detectFace(bytes: Uint8Array, filename: string): Promise<TransportResult> {
  return runImageCommand("/api/v1/detect", "detect", bytes, filename);
}

/** Compare two uploaded face regions through FastAPI or the local CLI. */
export async function compareImages(
  image1: File,
  image2: File,
): Promise<TransportResult> {
  const form = new FormData();
  form.append("image1", image1, image1.name);
  form.append("image2", image2, image2.name);

  const proxied = await proxy("/api/v1/compare", form, 60_000);
  if (proxied) return proxied;

  const dir = await mkdtemp(path.join(tmpdir(), "facecompare-web-"));
  const file1 = path.join(dir, `image1${safeSuffix(image1.name)}`);
  const file2 = path.join(dir, `image2${safeSuffix(image2.name)}`);
  try {
    const [bytes1, bytes2] = await Promise.all([
      image1.arrayBuffer(),
      image2.arrayBuffer(),
    ]);
    await Promise.all([
      writeFile(file1, new Uint8Array(bytes1)),
      writeFile(file2, new Uint8Array(bytes2)),
    ]);
    const run = await runCli(
      [
        "compare",
        "--file1",
        file1,
        "--file2",
        file2,
        "--filename1",
        image1.name,
        "--filename2",
        image2.name,
      ],
      BACKEND_DIR,
      60_000,
    );
    if (!run.stdout.trim()) throw engineError(run);
    const body = JSON.parse(run.stdout) as ImagePayload;
    const code = body.error?.code ?? "INTERNAL_ERROR";
    return {
      source: "cli",
      status: body.success ? 200 : statusForCode(code),
      body,
    };
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

/** Fetch service metadata (FastAPI first, CLI fallback). */
export async function fetchInfo(): Promise<TransportResult> {
  try {
    const response = await fetch(`${API_URL}/api/v1/info`, {
      signal: AbortSignal.timeout(2500),
    });
    return {
      source: "fastapi",
      status: response.status,
      body: JSON.parse(await response.text()),
    };
  } catch {
    const run = await runCli(["info"], BACKEND_DIR, 45_000);
    if (!run.stdout.trim()) {
      const error = engineError(run) as Error & { status: number };
      error.message =
        "The local Python engine is not reachable. Start it with `PYTHONPATH=.pypkgs python3 -m uvicorn app.main:app --reload` from facecompare/backend.";
      throw error;
    }
    return { source: "cli", status: 200, body: JSON.parse(run.stdout) };
  }
}

/** Cheap reachability probe used by the health endpoint (never throws). */
export async function probeEngine(): Promise<{
  reachable: boolean;
  transport: "fastapi" | "cli" | "none";
  latency_ms: number;
}> {
  const started = Date.now();
  try {
    await fetch(`${API_URL}/health`, { signal: AbortSignal.timeout(1200) });
    return { reachable: true, transport: "fastapi", latency_ms: Date.now() - started };
  } catch {
    /* fall through to the CLI probe */
  }
  try {
    const run = await runCli(["info"], BACKEND_DIR, 20_000);
    return {
      reachable: run.code === 0 && Boolean(run.stdout.trim()),
      transport: "cli",
      latency_ms: Date.now() - started,
    };
  } catch {
    return { reachable: false, transport: "none", latency_ms: Date.now() - started };
  }
}
