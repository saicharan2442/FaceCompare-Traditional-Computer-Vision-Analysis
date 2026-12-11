import { validateImage } from "@/server/pythonBridge";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

function errorBody(code: string, message: string, details: Record<string, unknown> = {}) {
  return { success: false, error: { code, message, details } };
}

/**
 * POST /api/v1/validate — forwards a single image to the local Python engine.
 * Enforces the 10 MB cap in the web tier as well, so an oversized upload is
 * rejected before any transport is attempted.
 */
export async function POST(request: Request): Promise<Response> {
  let form: FormData;
  try {
    form = await request.formData();
  } catch {
    return Response.json(errorBody("BAD_REQUEST", "Expected multipart/form-data."), {
      status: 400,
    });
  }

  const file = form.get("image");
  if (!(file instanceof File)) {
    return Response.json(
      errorBody("MISSING_FILE", "Field 'image' is required.", { field: "image" }),
      { status: 400 },
    );
  }
  if (file.size === 0) {
    return Response.json(
      errorBody("EMPTY_UPLOAD", "The uploaded file is empty (0 bytes).", { field: "image" }),
      { status: 400 },
    );
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return Response.json(
      errorBody("PAYLOAD_TOO_LARGE", `Upload exceeds the ${MAX_UPLOAD_BYTES} byte limit.`, {
        byte_size: file.size,
        max_upload_bytes: MAX_UPLOAD_BYTES,
      }),
      { status: 413 },
    );
  }

  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const result = await validateImage(bytes, file.name || "upload.bin");
    return Response.json(result.body, { status: result.status });
  } catch (error) {
    const status = (error as { status?: number }).status ?? 503;
    return Response.json(
      errorBody(
        status === 503 ? "SERVICE_UNAVAILABLE" : "INTERNAL_ERROR",
        error instanceof Error ? error.message : "The comparison engine failed.",
      ),
      { status },
    );
  }
}


