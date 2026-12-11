import { fetchInfo } from "@/server/pythonBridge";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/** GET /api/v1/info — service metadata proxied from the local Python engine. */
export async function GET(): Promise<Response> {
  try {
    const result = await fetchInfo();
    return Response.json(result.body, { status: result.status });
  } catch (error) {
    return Response.json(
      {
        success: false,
        error: {
          code: "SERVICE_UNAVAILABLE",
          message: error instanceof Error ? error.message : "Engine unavailable.",
        },
      },
      { status: 503 },
    );
  }
}
