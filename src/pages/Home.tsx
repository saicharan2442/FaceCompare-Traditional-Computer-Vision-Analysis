"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Cpu,
  Download,
  FlaskConical,
  RotateCcw,
  ScanLine,
  ShieldCheck,
} from "lucide-react";
import ImageUploader, { EMPTY_SLOT } from "@/components/ImageUploader";
import type { SlotState } from "@/components/ImageUploader";
import StatusRail from "@/components/StatusRail";
import {
  compareImages,
  downloadJson,
  fetchHealth,
  fetchInfo,
  validateImage,
} from "@/services/api";
import { ApiError } from "@/types/comparison";
import type {
  ComparisonResponse,
  InfoResponse,
} from "@/types/comparison";

const DISCLAIMER =
  "The same/different label is a provisional heuristic, not verified identity or calibrated accuracy. Do not use it by itself to grant access, record attendance, or establish identity.";

export default function Home() {
  const [one, setOne] = useState<SlotState>(EMPTY_SLOT);
  const [two, setTwo] = useState<SlotState>(EMPTY_SLOT);
  const [slotGeneration, setSlotGeneration] = useState(0);
  const [running, setRunning] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [info, setInfo] = useState<InfoResponse | null>(null);
  const [comparisonRun, setComparisonRun] = useState<{
    image1: File;
    image2: File;
    status: "running" | "complete" | "error";
    response?: ComparisonResponse;
    error?: { code: string; message: string };
  } | null>(null);
  const [engine, setEngine] = useState<{
    reachable: boolean;
    transport: string;
    latency_ms: number;
  } | null>(null);
  const mounted = useRef(false);
  const comparisonRequest = useRef(0);

  useEffect(() => {
    if (mounted.current) return;
    mounted.current = true;
    void (async () => {
      try {
        setInfo(await fetchInfo());
      } catch {
        setInfo(null);
      }
      try {
        const health = await fetchHealth();
        setEngine(health.engine);
      } catch {
        setEngine({ reachable: false, transport: "none", latency_ms: 0 });
      }
    })();
  }, []);

  const runSlot = useCallback(async (slot: SlotState, setter: (s: SlotState) => void) => {
    if (!slot.file) return;
    setter({ ...slot, status: "validating", error: null, report: null });
    const started = performance.now();
    try {
      const response = await validateImage(slot.file);
      setter({
        ...slot,
        status: response.image.valid ? "valid" : "invalid",
        report: response.image,
        timingMs:
          response.performance?.processing_time_ms ?? performance.now() - started,
        error: response.image.valid
          ? null
          : {
              code: response.image.error?.code ?? "INVALID_FIELD",
              message: response.image.error?.message ?? "The image failed validation.",
            },
      });
    } catch (error) {
      const apiError =
        error instanceof ApiError
          ? error
          : new ApiError("INTERNAL_ERROR", "The validation request failed.", 0);
      setter({
        ...slot,
        status: "invalid",
        error: { code: apiError.code, message: apiError.message },
      });
    }
  }, []);

  const runValidation = useCallback(async () => {
    if (running || !one.file || !two.file) return;
    setRunning(true);
    setNotice(null);
    await Promise.all([
      runSlot(one, setOne),
      runSlot(two, setTwo),
    ]);
    setRunning(false);
  }, [one, two, running, runSlot]);

  const validateSingle = useCallback(
    (slot: SlotState, setter: (s: SlotState) => void) => {
      if (slot.file && slot.status === "idle") void runSlot(slot, setter);
    },
    [runSlot],
  );

  const bothReady = Boolean(one.file && two.file);
  const bothValid = one.status === "valid" && two.status === "valid";
  const anyValidating = one.status === "validating" || two.status === "validating";
  const currentComparison =
    bothValid &&
    one.file &&
    two.file &&
    comparisonRun?.image1 === one.file &&
    comparisonRun.image2 === two.file
      ? comparisonRun
      : null;
  const comparison =
    currentComparison?.status === "complete"
      ? currentComparison.response ?? null
      : null;
  const comparisonError =
    currentComparison?.status === "error" ? currentComparison.error ?? null : null;
  const comparing = currentComparison?.status === "running";
  const anyRunning = running || anyValidating || comparing;

  useEffect(() => {
    if (!bothValid || !one.file || !two.file) {
      comparisonRequest.current += 1;
      return;
    }

    const requestId = ++comparisonRequest.current;
    let cancelled = false;
    const image1 = one.file;
    const image2 = two.file;
    void Promise.resolve().then(async () => {
      if (cancelled || comparisonRequest.current !== requestId) return;
      setComparisonRun({ image1, image2, status: "running" });
      try {
        const response = await compareImages(image1, image2);
        if (!cancelled && comparisonRequest.current === requestId) {
          setComparisonRun({ image1, image2, status: "complete", response });
        }
      } catch (error: unknown) {
        if (cancelled || comparisonRequest.current !== requestId) return;
        const apiError =
          error instanceof ApiError
            ? error
            : new ApiError("INTERNAL_ERROR", "The comparison request failed.", 0);
        setComparisonRun({
          image1,
          image2,
          status: "error",
          error: { code: apiError.code, message: apiError.message },
        });
      }
    });

    return () => {
      cancelled = true;
    };
  }, [bothValid, one.file, two.file]);

  const pipelineStages = useMemo(() => {
    const backendStages = info?.pipeline ?? [];
    const completed = new Set(comparison?.completed_stages ?? []);
    const failedStage = comparisonError
      ? backendStages.find((stage) => stage !== "validate") ?? null
      : one.status === "invalid" || two.status === "invalid"
        ? "validate"
        : null;
    const activeStage = anyValidating
      ? "validate"
      : comparing
        ? backendStages.find((stage) => stage !== "validate") ?? null
        : null;

    return backendStages.map((key) => {
      const state: "done" | "active" | "pending" | "failed" = comparison
        ? completed.has(key)
          ? "done"
          : "pending"
        : failedStage === key
          ? "failed"
          : activeStage === key
            ? "active"
            : key === "validate" && bothValid
              ? "done"
              : "pending";
      const labels: Record<string, string> = {
        validate: "image validation",
        detect_faces: "face detection",
        normalize_face_regions: "face-region normalization",
        compare_structure: "structural similarity",
        compare_color_distribution: "color distribution",
        fuse_scores: "score fusion",
        report: "structured report",
      };
      return {
        key,
        label: labels[key] ?? key.replaceAll("_", " "),
        state,
      };
    });
  }, [
    info,
    comparison,
    comparisonError,
    anyValidating,
    comparing,
    bothValid,
    one.status,
    two.status,
  ]);

  const reportPayload = useMemo(() => {
    if (!comparison) return null;
    return {
      service: info?.service ?? "FaceCompare",
      engine_version: info?.version ?? null,
      transport: engine?.transport ?? "unknown",
      generated_at: new Date().toISOString(),
      scope: "visual_similarity_comparison",
      identity_probability: null,
      identity_verified: false,
      interpretation: comparison.comparison.interpretation,
      comparison: comparison.comparison,
      completed_stages: comparison.completed_stages,
      specimens: {
        image1: one.report,
        image2: two.report,
      },
      warnings: [...(one.report?.warnings ?? []), ...(two.report?.warnings ?? [])],
    };
  }, [one.report, two.report, comparison, info, engine]);

  const samePersonThreshold =
    comparison?.comparison.same_person_assessment?.thresholds
      .likely_same_at_or_above ?? 75;
  const samePersonAssessment =
    comparison?.comparison.same_person_assessment?.label ??
    (comparison
      ? comparison.comparison.visual_similarity_score >= samePersonThreshold
        ? "LIKELY_SAME_PERSON"
        : "LIKELY_DIFFERENT_PERSON"
      : null);

  const resetAll = () => {
    if (one.previewUrl) URL.revokeObjectURL(one.previewUrl);
    if (two.previewUrl) URL.revokeObjectURL(two.previewUrl);
    setOne(EMPTY_SLOT);
    setTwo(EMPTY_SLOT);
    setSlotGeneration((generation) => generation + 1);
    setNotice(null);
  };

  return (
    <div className="min-h-screen lg:flex">
      <StatusRail stages={pipelineStages} />

      <div className="min-w-0 flex-1">
        {/* ---------------------------------------------------------------- header */}
        <header className="relative isolate overflow-hidden border-b border-ink bg-ink">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src="images/optics-bench.jpg"
            alt=""
            aria-hidden
            className="absolute inset-0 h-full w-full object-cover object-[30%_60%] opacity-55"
          />
          <div
            aria-hidden
            className="absolute inset-0"
            style={{
              background:
                "linear-gradient(90deg, #14161a 0%, rgba(20,22,26,0.94) 38%, rgba(20,22,26,0.55) 100%)",
            }}
          />
          <div
            aria-hidden
            className="absolute inset-0"
            style={{
              background:
                "linear-gradient(0deg, rgba(20,22,26,0.9) 0%, rgba(20,22,26,0.15) 55%, rgba(20,22,26,0.55) 100%)",
            }}
          />

          <div className="relative mx-auto w-full max-w-[1400px] px-5 py-12 sm:px-8 lg:px-10 lg:py-16">
            <div className="flex flex-wrap items-center gap-3">
              <span className="fc-micro text-paper/60">fc / 01</span>
              <span className="h-px w-12 bg-paper/40" />
              <span className="fc-micro text-paper/60">traditional computer vision</span>
              <span className="ml-auto flex items-center gap-2 border border-paper/30 px-2 py-1">
                <span
                  className={`h-1.5 w-1.5 ${
                    engine?.reachable ? "bg-ok fc-blink" : "bg-warn"
                  }`}
                />
                <span className="fc-micro text-paper/75">
                  {engine === null
                    ? "probing engine"
                    : engine.reachable
                      ? `engine online · ${engine.transport} · ${engine.latency_ms} ms`
                      : "engine offline"}
                </span>
              </span>
            </div>

            <h1 className="fc-display mt-7 text-[clamp(2.6rem,9vw,7rem)] text-paper">
              FaceCompare
            </h1>
            <p className="mt-3 font-mono text-[13px] uppercase tracking-[0.28em] text-paper/70">
              Traditional Computer Vision Analysis
            </p>
            <p className="mt-6 max-w-[58ch] text-[15px] leading-relaxed text-paper/75">
              Compare a reference face with a new capture. The local backend checks
              each image, detects one face per image, then reports a visual score
              and provisional same/different assessment. No cloud processing.
            </p>

            <div className="mt-8 flex flex-wrap gap-2">
              {(info?.limits.supported_formats ?? ["JPEG", "PNG", "WEBP"]).map((fmt) => (
                <span key={fmt} className="fc-tag text-paper/70">
                  {fmt}
                </span>
              ))}
              <span className="fc-tag text-paper/70">
                ≤ {Math.round((info?.limits.max_upload_bytes ?? 10485760) / 1048576)} mb each
              </span>
              <span className="fc-tag text-paper/70">
                ≤ {info?.limits.max_dimension ?? 8000} px side
              </span>
            </div>
          </div>
        </header>

        {/* ----------------------------------------------------------------- main */}
        <main className="mx-auto w-full max-w-[1400px] px-5 py-8 sm:px-8 lg:px-10 lg:py-12">
          {/* control strip */}
          <div className="flex flex-col gap-4 border border-ink bg-paper-2 px-4 py-4 md:flex-row md:items-center">
            <div className="min-w-0">
              <p className="fc-micro-strong">face comparison</p>
              <p className="fc-micro mt-1">
                {bothReady
                  ? bothValid
                    ? comparing
                      ? "backend comparison running…"
                      : comparison
                        ? "comparison complete — report ready"
                        : comparisonError
                          ? "comparison failed — review the backend message"
                          : "both faces validated — starting comparison"
                    : "both images loaded — waiting for validation"
                  : "load two images to begin"}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 md:ml-auto">
              <button
                type="button"
                className="fc-btn"
                onClick={() => void runValidation()}
                disabled={!bothReady || anyRunning}
              >
                <ScanLine size={14} strokeWidth={2} />
                {anyRunning ? "processing…" : bothValid ? "compare again" : "compare faces"}
              </button>
              <button
                type="button"
                className="fc-btn fc-btn--ghost"
                onClick={() => {
                  if (reportPayload) {
                    downloadJson(
                      reportPayload,
                      `facecompare-comparison-${Date.now()}.json`,
                    );
                    setNotice("Comparison report downloaded from the live API response.");
                  }
                }}
                disabled={!reportPayload}
              >
                <Download size={14} strokeWidth={2} />
                json report
              </button>
              <button
                type="button"
                className="fc-btn fc-btn--ghost"
                onClick={resetAll}
                disabled={!one.file && !two.file}
              >
                <RotateCcw size={14} strokeWidth={2} />
                reset
              </button>
            </div>
          </div>

          {bothValid ? (
            <section
              className="fc-plate mt-6 p-5"
              aria-live="polite"
              aria-label="Comparison result"
            >
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <p className="fc-micro-strong">comparison result</p>
                  <p className="fc-micro mt-1">
                    processed by the local backend · no identity probability
                  </p>
                </div>
                {comparing ? (
                  <span className="fc-tag fc-tag--accent fc-blink">processing</span>
                ) : null}
              </div>

              {comparisonError ? (
                <div className="mt-4 border-l-2 border-warn bg-warn-soft px-3 py-2.5">
                  <p className="fc-micro-strong text-warn">{comparisonError.code}</p>
                  <p className="mt-1.5 text-[13px] leading-snug text-ink-2">
                    {comparisonError.message}
                  </p>
                </div>
              ) : null}

              {comparison ? (
                <>
                  <div className="mt-5 border border-ink bg-paper-2 p-4">
                    <p className="fc-micro">provisional same-person assessment</p>
                    <p className="fc-display mt-2 text-2xl text-ink">
                      {samePersonAssessment === "LIKELY_SAME_PERSON"
                        ? "likely same person"
                        : samePersonAssessment === "LIKELY_DIFFERENT_PERSON"
                          ? "likely not the same person"
                          : ""}
                    </p>
                    <p className="fc-micro mt-2">
                      heuristic threshold: ≥ {samePersonThreshold}% likely same · below likely different · not calibrated
                    </p>
                  </div>
                  <div className="mt-5 grid gap-5 md:grid-cols-[minmax(0,1fr)_2fr]">
                    <div className="border border-ink p-4">
                      <p className="fc-micro">visual similarity percentage · uncalibrated</p>
                      <p className="fc-num mt-2 text-4xl text-ink">
                        {comparison.comparison.visual_similarity_score.toFixed(1)}
                        <span className="ml-1 text-base text-ink-3">%</span>
                      </p>
                      <p className="mt-2 text-[12.5px] leading-snug text-ink-3">
                        {comparison.comparison.interpretation}
                      </p>
                    </div>
                    <div>
                      <p className="fc-micro">backend measurements</p>
                      <div className="mt-2 grid gap-2 sm:grid-cols-2">
                        {comparison.comparison.methods.map((method) => (
                          <div key={method.key} className="fc-plate p-3">
                            <p className="fc-micro">
                              {method.key.replaceAll("_", " ")}
                            </p>
                            <p className="fc-num mt-1 text-lg">
                              {method.score.toFixed(1)}%
                            </p>
                          </div>
                        ))}
                      </div>
                      <p className="fc-micro mt-3">
                        backend time · {comparison.performance.processing_time_ms.toFixed(1)} ms
                      </p>
                    </div>
                  </div>
                  <div className="mt-4 grid gap-2 border-t border-rule pt-3 sm:grid-cols-2">
                    {comparison.comparison.images.map((image, index) => (
                      <div key={`${image.filename}-${index}`} className="fc-plate p-3">
                        <p className="fc-micro">
                          {index === 0 ? "reference face" : "new capture"}
                        </p>
                        <p className="fc-num mt-1 truncate text-[12.5px] text-ink">
                          {image.filename}
                        </p>
                        <p className="fc-num mt-1 text-[11.5px] text-ink-3">
                          {image.width}×{image.height} px · detected face{" "}
                          {image.face_bbox.width}×{image.face_bbox.height} px · quality{" "}
                          {image.quality_passed ? "passed" : "review"}
                        </p>
                      </div>
                    ))}
                  </div>
                  {comparison.warnings.length > 0 ? (
                    <ul className="mt-4 space-y-1 border-l-2 border-warn pl-3">
                      {comparison.warnings.map((warning) => (
                        <li key={warning} className="text-[12.5px] text-warn">
                          {warning}
                        </li>
                      ))}
                    </ul>
                  ) : null}
                </>
              ) : null}
            </section>
          ) : null}

          {notice ? (
            <p className="fc-micro mt-3 border-l-2 border-accent bg-accent-soft px-3 py-2 text-accent">
              {notice}
            </p>
          ) : null}

          {/* two specimens + centre ruler */}
          <div className="mt-6 grid gap-5 lg:grid-cols-[1fr_34px_1fr]">
            <ImageUploader
              key={slotGeneration}
              index={1}
              state={one}
              onChange={(next) => {
                setOne(next);
                validateSingle(next, setOne);
              }}
              disabled={anyRunning}
            />

            <div className="hidden flex-col items-center justify-center lg:flex" aria-hidden>
              <span className="fc-rule-tick w-full" />
              <span className="fc-rail-label my-3 fc-micro whitespace-nowrap">
                reference ↔ capture
              </span>
              <span className="h-px w-full bg-rule" />
            </div>
            <ImageUploader
              key={slotGeneration}
              index={2}
              state={two}
              onChange={(next) => {
                setTwo(next);
                validateSingle(next, setTwo);
              }}
              disabled={anyRunning}
            />
          </div>

          {/* engine + privacy readout */}
          <div className="mt-6 grid gap-5 md:grid-cols-3">
            <section className="fc-plate p-4">
              <p className="fc-micro flex items-center gap-1.5">
                <Cpu size={12} strokeWidth={2} /> local engine
              </p>
              <p className="fc-num mt-2 text-[13px] text-ink">
                {engine === null
                  ? "probing…"
                  : engine.reachable
                    ? `${engine.transport === "fastapi" ? "FastAPI :8000" : "python subprocess"}`
                    : "not reachable"}
              </p>
              <p className="mt-1.5 text-[12.5px] leading-snug text-ink-3">
                {info?.description ??
                  "Start the backend with `uvicorn app.main:app --reload` from facecompare/backend."}
              </p>
            </section>

            <section className="fc-plate p-4">
              <p className="fc-micro flex items-center gap-1.5">
                <ShieldCheck size={12} strokeWidth={2} /> privacy
              </p>
              <ul className="mt-2 space-y-1">
                {(info
                  ? [
                      ["images leave machine", info.privacy.images_leave_machine ? "yes" : "no"],
                      ["stored on disk", info.privacy.persisted_by_default ? "yes" : "no"],
                      ["neural face models", info.privacy.neural_face_models ? "yes" : "no"],
                    ]
                  : [
                      ["images leave machine", "no"],
                      ["stored on disk", "no"],
                      ["neural face models", "no"],
                    ]
                ).map(([label, value]) => (
                  <li key={label} className="flex items-baseline justify-between gap-3">
                    <span className="fc-num text-[12.5px] text-ink-2">{label}</span>
                    <span
                      className={`fc-num text-[12.5px] ${value === "no" ? "text-ok" : "text-warn"}`}
                    >
                      {value}
                    </span>
                  </li>
                ))}
              </ul>
            </section>

            <section className="fc-plate p-4">
              <p className="fc-micro flex items-center gap-1.5">
                <FlaskConical size={12} strokeWidth={2} /> backend pipeline
              </p>
              <p className="fc-num mt-2 text-[13px] text-ink">
                {info ? `${info.pipeline.length} stages configured` : "reading pipeline…"}
              </p>
              <p className="mt-1.5 text-[12.5px] leading-snug text-ink-3">
                {info
                  ? info.pipeline.slice(0, 4).join(" → ") + " → …"
                  : "Stage list is served by GET /api/v1/info."}
              </p>
            </section>
          </div>

          {/* disclaimer */}
          <p className="mt-8 border-t-2 border-ink pt-4 text-[13px] leading-relaxed text-ink-2">
            <span className="fc-micro-strong mr-2">notice</span>
            {DISCLAIMER}
          </p>
        </main>

        <footer className="border-t border-rule bg-paper-2/60">
          <div className="mx-auto flex w-full max-w-[1400px] flex-col gap-2 px-5 py-5 sm:flex-row sm:items-center sm:px-8 lg:px-10">
            <span className="fc-micro">
              facecompare {info?.version ? `v${info.version}` : ""} · local cpu pipeline
            </span>
            <span className="fc-micro sm:ml-auto">
              <Activity size={11} strokeWidth={2} className="mr-1 inline" />
              no external services · uploads discarded after processing
            </span>
          </div>
        </footer>
      </div>
    </div>
  );
}
