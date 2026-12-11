import { compareImages } from "@/server/pythonBridge";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

function errorBody(code: string, message: string) {
  return { success: false, error: { code, message } };
}

/** POST /api/v1/compare — compares two images using the local Python engine. */
export async function POST(request: Request): Promise<Response> {
  let form: FormData;
  try {
    form = await request.formData();
  } catch {
    return Response.json(
      errorBody("BAD_REQUEST", "Expected multipart/form-data."),
      { status: 400 },
    );
  }

  const image1 = form.get("image1");
  const image2 = form.get("image2");
  if (!(image1 instanceof File) || !(image2 instanceof File)) {
    return Response.json(
      errorBody("MISSING_FILE", "Fields 'image1' and 'image2' are required."),
      { status: 400 },
    );
  }
  for (const [field, file] of [
    ["image1", image1],
    ["image2", image2],
  ] as const) {
    if (file.size === 0) {
      return Response.json(
        errorBody("EMPTY_UPLOAD", `Field '${field}' is empty.`),
        { status: 400 },
      );
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      return Response.json(
        errorBody("PAYLOAD_TOO_LARGE", `Field '${field}' exceeds the 10 MB limit.`),
        { status: 413 },
      );
    }
  }

  try {
    const result = await compareImages(image1, image2);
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
