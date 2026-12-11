/**
 * FaceCompare API contracts (Phase 1: intake + validation).
 *
 * These types mirror `facecompare/backend/app/schemas/response.py` exactly.
 * Comparison types are added in Phase 4-6 alongside the corresponding
 * backend schemas — nothing here is speculative.
 */

export interface ValidationCheck {
  check: string;
  passed: boolean;
  detail: string;
}

export interface ValidationReport {
  field: string;
  filename: string;
  valid: boolean;
  byte_size: number;
  declared_extension: string;
  detected_format: string | null;
  width: number | null;
  height: number | null;
  megapixels: number | null;
  exif_orientation: number;
  exif_orientation_applied: boolean;
  decoded_bytes: number | null;
  checks: ValidationCheck[];
  warnings: string[];
  error: { code: string; message: string; details?: Record<string, unknown> } | null;
}

export interface ValidateResponse {
  success: boolean;
  status: string;
  image: ValidationReport;
  performance: { processing_time_ms: number };
  warnings: string[];
}

export interface ComparisonMethod {
  key: string;
  score: number;
  weight: number;
}

export interface ComparisonResponse {
  success: boolean;
  status: string;
  comparison: {
    visual_similarity_score: number;
    score_scale: string;
    score_is_calibrated: false;
    same_person_assessment?: {
      label:
        | "LIKELY_SAME_PERSON"
        | "LIKELY_DIFFERENT_PERSON";
      calibrated: false;
      thresholds: {
        likely_same_at_or_above: number;
      };
    };
    identity_probability: null;
    interpretation: string;
    methods: ComparisonMethod[];
    images: Array<{
      filename: string;
      width: number;
      height: number;
      face_bbox: { x: number; y: number; width: number; height: number };
      quality_passed: boolean;
    }>;
  };
  completed_stages: string[];
  performance: { processing_time_ms: number; request_time_ms?: number };
  warnings: string[];
}

export interface ApiErrorBody {
  code: string;
  message: string;
  details?: Record<string, unknown>;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  detection_available: boolean;
  uptime_s?: number | null;
}

export interface MethodInfo {
  key: string;
  name: string;
  stage: "primary" | "supporting" | string;
  description: string;
}

export interface InfoResponse {
  service: string;
  version: string;
  description: string;
  methods: MethodInfo[];
  limits: {
    max_upload_bytes: number;
    max_dimension: number;
    max_pixels: number;
    max_decoded_mb: number;
    supported_formats: string[];
    accepted_extensions: string[];
  };
  default_options: Record<string, unknown>;
  privacy: Record<string, boolean>;
  pipeline: string[];
}

/** Thrown by the API client for every non-2xx or unreachable response. */
export class ApiError extends Error {
  readonly code: string;
  readonly status: number;
  readonly details: Record<string, unknown>;

  constructor(code: string, message: string, status: number, details: Record<string, unknown> = {}) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}
