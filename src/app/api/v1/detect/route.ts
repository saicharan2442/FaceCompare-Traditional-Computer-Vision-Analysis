import { detectFace } from "@/server/pythonBridge";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

/**
 * POST /api/v1/detect — face detection + image-quality analysis (Phase 2).
 *
 * Same contract as the backend endpoint: `FACE_NOT_FOUND` / `MULTIPLE_FACES`
 * come back as structured 422 responses with the rejected boxes, never as a
 * silently chosen face.
 */
export async function POST(request: Request): Promise<Response> {
  let form: FormData;
  try {
    form = await request.formData();
  } catch {
    return Response.json(
      { success: false, error: { code: "BAD_REQUEST", message: "Expected multipart/form-data." } },
      { status: 400 },
    );
  }

  const file = form.get("image");
  if (!(file instanceof File)) {
    return Response.json(
      {
        success: false,
        error: { code: "MISSING_FILE", message: "Field 'image' is required.", details: { field: "image" } },
      },
      { status: 400 },
    );
  }
  if (file.size === 0) {
    return Response.json(
      {
        success: false,
        error: { code: "EMPTY_UPLOAD", message: "The uploaded file is empty (0 bytes).", details: { field: "image" } },
      },
      { status: 400 },
    );
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return Response.json(
      {
        success: false,
        error: {
          code: "PAYLOAD_TOO_LARGE",
          message: `Upload exceeds the ${MAX_UPLOAD_BYTES} byte limit.`,
          details: { byte_size: file.size, max_upload_bytes: MAX_UPLOAD_BYTES },
        },
      },
      { status: 413 },
    );
  }

  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const result = await detectFace(bytes, file.name || "upload.bin");
    return Response.json(result.body, { status: result.status });
  } catch (error) {
    const status = (error as { status?: number }).status ?? 503;
    return Response.json(
      {
        success: false,
        error: {
          code: status === 503 ? "SERVICE_UNAVAILABLE" : "INTERNAL_ERROR",
          message: error instanceof Error ? error.message : "The detection engine failed.",
        },
      },
      { status },
    );
  }
}
