import { probeEngine } from "@/server/pythonBridge";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/**
 * GET /api/health — platform health check.
 *
 * Always 200 while the web tier is alive; engine reachability is reported as
 * an informational field so a cold Python process never takes the site down.
 */
export async function GET(): Promise<Response> {
  const engine = await probeEngine();
  return Response.json({
    ok: true,
    service: "FaceCompare",
    web: "nextjs",
    engine: {
      reachable: engine.reachable,
      transport: engine.transport,
      latency_ms: engine.latency_ms,
      external_ai_apis: false,
      neural_face_models: false,
    },
  });
}
