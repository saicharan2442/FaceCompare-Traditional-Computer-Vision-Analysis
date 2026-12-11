"use client";

import { AlertTriangle, Check, X } from "lucide-react";
import type { ValidationReport } from "@/types/comparison";
import { formatBytes } from "@/services/api";

const CHECK_LABELS: Record<string, string> = {
  field_present: "field present",
  non_empty: "non-empty payload",
  size_limit: "size ≤ 10 MB",
  extension_whitelist: "extension whitelist",
  content_signature: "content signature",
  extension_matches_content: "extension = content",
  content_decode: "decoded image",
  dimension_limit: "side ≤ 8000 px",
  pixel_limit: "pixel ceiling",
  decode_memory: "decoded memory",
  exif_orientation: "EXIF orientation",
};

interface Props {
  report: ValidationReport | null;
  error: { code: string; message: string } | null;
  timingMs?: number | null;
  sideLabel: string;
}

/**
 * The technical validation report for one specimen: every check the Python
 * backend actually executed, in the order it executed them.
 */
export default function AnalysisDetails({ report, error, timingMs, sideLabel }: Props) {
  if (error) {
    return (
      <div className="border-l-2 border-warn bg-warn-soft px-3 py-2.5">
        <p className="fc-micro-strong flex items-center gap-1.5 text-warn">
          <AlertTriangle size={12} strokeWidth={2.2} /> {error.code}
        </p>
        <p className="mt-1.5 text-[13px] leading-snug text-ink-2">{error.message}</p>
      </div>
    );
  }

  if (!report) {
    return (
      <p className="fc-micro border border-dashed border-rule-2 px-3 py-3">
        awaiting {sideLabel} validation — the python engine reports each check as it runs
      </p>
    );
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className={`fc-tag ${report.valid ? "fc-tag--ok" : "fc-tag--warn"}`}>
          {report.valid ? <Check size={11} strokeWidth={3} /> : <X size={11} strokeWidth={3} />}
          {report.valid ? "valid" : "rejected"}
        </span>
        <span className="fc-micro">
          {report.detected_format ?? "—"} · {report.width ?? "—"}×{report.height ?? "—"} ·{" "}
          {formatBytes(report.byte_size)}
        </span>
        {timingMs != null ? (
          <span className="fc-micro ml-auto">{timingMs.toFixed(1)} ms</span>
        ) : null}
      </div>

      <div className="fc-scroll-x">
        <table className="fc-table">
          <thead>
            <tr>
              <th>check</th>
              <th className="w-[52px]">result</th>
              <th>measurement</th>
            </tr>
          </thead>
          <tbody>
            {report.checks.map((check) => (
              <tr key={check.check}>
                <td>{CHECK_LABELS[check.check] ?? check.check}</td>
                <td>
                  <span className={check.passed ? "text-ok" : "text-warn"}>
                    {check.passed ? "PASS" : "FAIL"}
                  </span>
                </td>
                <td className="text-ink-3">{check.detail}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {report.warnings.length > 0 ? (
        <ul className="space-y-1 border-l-2 border-warn pl-3">
          {report.warnings.map((warning) => (
            <li key={warning} className="text-[12.5px] leading-snug text-warn">
              {warning}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
