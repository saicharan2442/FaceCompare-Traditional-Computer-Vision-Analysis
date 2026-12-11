# PROCESS.md — FaceCompare Development Roadmap

> **This file is the single source of truth for the FaceCompare project.**
> It is the development roadmap, progress tracker, technical decision log and
> recovery checkpoint. Every execution **must** read this file first, continue
> from the next incomplete phase, run that phase's tests, update this file, and
> stop. Never restart completed phases. Never mark unfinished work as COMPLETED.

---

## 1. Project objective

FaceCompare is a **local, CPU-only** application that compares two uploaded
facial images using **traditional computer vision**: classical detectors,
geometric measurements, texture statistics and feature correspondence. It
returns a *visual similarity* report only.

Hard rules:

- No external AI APIs, no cloud recognition services, no DeepFace / FaceNet /
  ArcFace / InsightFace / any neural embedding, no pretrained network weights.
- Haar and LBP cascades are allowed (classical cascade detectors, not neural
  identity models).
- All image processing happens locally in the Python backend; images are never
  transmitted outside the process and are never persisted by default.
- Never invent landmark coordinates, detection confidences, scores or
  benchmark accuracy. Missing evidence → `null` / `INCONCLUSIVE`.
- Visual similarity is never presented as identity probability.

## 2. Technology stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11.2 (see decision D-001) |
| Web framework | FastAPI 0.166 + Uvicorn |
| Validation | Pydantic v2 |
| Imaging | Pillow 12, OpenCV (opencv-python-headless **4.12.0.88**), NumPy, SciPy, scikit-image |
| Tests | Pytest + httpx (FastAPI `TestClient`) |
| Frontend | React 19 + TypeScript, built with the workspace's Next.js 16 App Router (decision D-004), Tailwind CSS 4, lucide-react icons |
| Storage | None. In-memory processing + auto-deleted temp files only |
| GPU | Not required. CPU only |

## 3. Final project architecture

```
facecompare/
├── PROCESS.md                     ← this file
├── README.md
├── .gitignore
├── backend/
│   ├── app/
│   │   ├── main.py                FastAPI app factory, handlers, lifespan
│   │   ├── config.py              Settings (env-driven, documented defaults)
│   │   ├── cli.py                 subprocess entry point used by the web layer
│   │   ├── api/routes.py          /health /api/v1/info /api/v1/validate /api/v1/compare
│   │   ├── core/
│   │   │   ├── image_loader.py    bytes → decoded RGB ndarray (+ EXIF)
│   │   │   ├── image_validator.py signature/size/dimension/bomb checks
│   │   │   ├── face_detector.py   Haar (+ optional LBP) detection, quality gates
│   │   │   ├── landmark_detector.py eye/nose/mouth/jaw region estimation
│   │   │   ├── face_aligner.py    cropping, normalisation, eye-based rotation
│   │   │   ├── preprocessing.py   CLAHE / blur / contrast / illumination
│   │   │   ├── geometric_analysis.py normalized facial measurements
│   │   │   ├── feature_analysis.py  LBP grid histograms
│   │   │   ├── image_similarity.py  ORB correspondence + SSIM/NCC/edges/grad/hist
│   │   │   ├── comparison_engine.py orchestrates the three primary methods
│   │   │   ├── score_calibration.py weights, fusion, classification
│   │   │   └── report_generator.py   final structured report
│   │   ├── schemas/request.py     upload / option schemas
│   │   ├── schemas/response.py    health, info, validate, compare schemas
│   │   └── utils/
│   │       ├── image_utils.py     format sniffing, decode helpers, EXIF
│   │       ├── security.py        random temp paths, atomic cleanup, limits
│   │       └── errors.py          typed error hierarchy + HTTP mapping
│   ├── tests/
│   │   ├── conftest.py
│   │   ├── test_image_loader.py
│   │   ├── test_validation.py
│   │   ├── test_api.py
│   │   ├── test_face_detection.py   (Phase 2)
│   │   └── test_comparison.py        (Phase 4+)
│   ├── requirements.txt
│   └── .env.example
├── frontend/                      React sources mirrored by the workspace web app
│   └── src/{components,pages,services,types,styles}
├── benchmark/{evaluate.py,metrics.py,README.md}   (Phase 5)
└── Dockerfile                     (Phase 9)
```

Request flow:

```
browser (React) ──multipart──▶ web layer /api/v1/compare
                                   │  (1) proxy to FastAPI on :8000 if running
                                   ▼  (2) otherwise spawn `python3 -m app.cli`
                             Python pipeline (all local)
        validate → detect → align → geometry / LBP / ORB / structural → fuse → report
                                   │
                                   ▼
                        structured JSON (no image bytes, no identity claims)
```

## 4. Progress table

| Phase | Description | Status |
| --- | --- | --- |
| 0 | Workspace inspection and PROCESS.md creation | COMPLETED |
| 1 | Backend foundation and image validation | COMPLETED |
| 2 | Face detection and image quality analysis | COMPLETED |
| 3 | Face alignment and geometric feature extraction | PENDING |
| 4 | Three mathematical comparison methods | PENDING |
| 5 | Score fusion, calibration, benchmark framework | PENDING |
| 6 | API, security, and performance | IN_PROGRESS |
| 7 | React frontend | IN_PROGRESS |
| 8 | Automated and integration testing | PENDING |
| 9 | Documentation and deployment | PENDING |
| 10 | Final verification and acceptance | PENDING |

Statuses used: `PENDING` · `IN_PROGRESS` · `COMPLETED` · `BLOCKED`

---

## 5. Phase details, tasks, acceptance criteria, test commands

### Phase 0 — Workspace inspection and development plan
Tasks:
- [x] Inspect workspace, Python/Node versions, existing files and dependencies.
- [x] Confirm OpenCV cascade resources.
- [x] Create the `facecompare/` directory structure.
- [x] Create and populate PROCESS.md with all acceptance criteria.

Acceptance criteria: workspace understood; PROCESS.md exists before any
application code; environment constraints recorded.
Test command: `python3 --version && node --version` (recorded below).

### Phase 1 — Backend foundation and image validation
Tasks:
- [x] FastAPI app initialisation, CORS, structured exception handlers, logging.
- [x] `config.py` settings with documented, env-overridable defaults.
- [x] Typed error hierarchy mapped to HTTP status codes.
- [x] Pydantic request/response schemas (health, info, validate, error).
- [x] `requirements.txt` + `.env.example`.
- [x] `GET /health`, `GET /api/v1/info`.
- [x] `POST /api/v1/validate` (single image) and image upload handling.
- [x] Content sniffing (magic bytes), format whitelist JPG/JPEG/PNG/WEBP.
- [x] 10 MB size limit, empty-file rejection, corrupted-image rejection.
- [x] EXIF orientation correction, decompression-bomb guard, dimension and
      decoded-memory limits, safe decode via Pillow → NumPy.
- [x] Random temp filenames, no path traversal, no persistence by default,
      cleanup on success and failure.
- [x] Tests: valid upload, empty file, wrong extension, corrupted image,
      oversized dimensions, unsupported format, size limit.

Acceptance criteria: `pytest backend/tests` green; no image is written to disk
outside a per-request temp dir that is always removed.
Test command: `cd facecompare/backend && python3 -m pytest -q`

### Phase 2 — Face detection and image quality analysis — COMPLETED
- [x] Replaceable `BaseDetector` interface with `HaarCascadeDetector` (primary)
      and `LBPCascadeDetector` (used only when the LBP cascade file exists;
      otherwise an explicit fallback note is emitted — never a silent lie).
- [x] Grayscale → auto-enhance (CLAHE when contrast is flat, gamma when the
      image is dark/bright) → bounded 900 px detection pyramid → boxes mapped
      back to full resolution.
- [x] Five documented presets across three cascade files, greedy IoU
      clustering, and a three-rule acceptance policy with a face-size gate to
      suppress small, low-support JPEG artifacts
      (`two_cascades_agree` / `three_presets_and_large` / `single_cascade_fallback`).
- [x] 0 / 1 / many rules: `FACE_NOT_FOUND` (422) and `MULTIPLE_FACES` (422 with
      every rejected box) — the detector never picks a face silently.
- [x] Detection payload: bbox, face width/height, relative position, method,
      cascades, selection rule, quality report, and `confidence_probability: null`
      plus `preset_agreement` / `distinct_cascades` / `preset_hits` (reproducibility
      counters, **not** a probability).
- [x] Image-quality analysis with formulas and heuristic thresholds:
      variance of Laplacian (blur), mean luma (brightness), std luma (contrast),
      face px + face-size ratio (resolution), 8×8 blockiness ratio (compression),
      dark-pixel fraction (shadow/occlusion), eye-centre pose proxy
      (roll + normalised offsets, `reliable=false` when eyes are missing).
- [x] `POST /api/v1/detect` endpoint + `python3 -m app.cli detect`.
- [x] Tests: single face, multi-face, no-face, low-light, blurry, overexposed,
      three resolutions, ±12° rotation, 30° profile, pose available/unavailable,
      LBP fallback, metric unit tests, small-candidate suppression, and API tests.

Acceptance criteria: `PYTHONPATH=.pypkgs python3 -m pytest -q` green including `test_face_detection.py`.
Test command: `cd facecompare/backend && PYTHONPATH=.pypkgs python3 -m pytest -q tests/test_face_detection.py`

### Phase 3 — Face alignment and geometric feature extraction
Tasks: region detection (eyes, nose, mouth, jaw, face boundary) that labels each
point as *detected*, *estimated centre*, or *unavailable*; inter-eye distance,
eye alignment, eye-to-nose, nose-to-mouth, mouth width, face width/height,
ratios, jaw width, symmetry, normalized positions; cropping with margins,
canonical output size, eye-based alignment with safe fallback; tests.
Acceptance criteria: no fabricated coordinates; unavailable features reported
as such; alignment produces identical output dimensions.
Test command: `cd facecompare/backend && python3 -m pytest -q`

### Phase 4 — Three primary mathematical comparison methods
Tasks: geometric shape comparison (normalized Euclidean + weighted feature
differences + Procrustes when reliable); LBP grid histograms with chi-square
and Hellinger; ORB + BFMatcher(Hamming) + ratio test + duplicate filtering +
RANSAC affine verification; plus SSIM, NCC, edge-map, gradient and histogram
similarity; every method returns raw measurements, normalized score, quality,
availability, limitations, explanation.
Acceptance criteria: three independent results in the payload; unavailable
methods reported as `null` with a reason, never as 0.
Test command: `cd facecompare/backend && python3 -m pytest -q tests/test_comparison.py`

### Phase 5 — Score fusion, calibration and benchmark framework
Tasks: documented 0–100 transforms; configurable non-negative weights,
renormalised; unavailable metrics excluded from the denominator; effective
weights and contribution list reported; `score_status` CALIBRATED/PROVISIONAL;
configurable thresholds; `INCONCLUSIVE` rules; mandatory fields
(`identity_probability: null`, `identity_verified: false`, interpretation);
`benchmark/` with identity-disjoint splits, accuracy/precision/recall/F1/FAR/
FRR/confusion matrix/ROC/AUC, CSV+JSON reports; if no labelled dataset is
supplied, report measured accuracy as **NOT EVALUATED**.
Test command: `cd facecompare/backend && python3 -m pytest -q && python3 ../benchmark/evaluate.py --help`

### Phase 6 — FastAPI comparison API
Tasks: `POST /api/v1/compare` (multipart `image1`,`image2`), timeouts,
concurrency semaphore, structured logging without image data, cleanup, status
codes, `warnings[]`, `performance.processing_time_ms`.
Test command: `cd facecompare/backend && python3 -m pytest -q tests/test_api.py`

Progress: comparison endpoint and CLI fallback are implemented. The current
result uses normalized face-region structural similarity and color-histogram
intersection; the score and 75% same/different threshold are uncalibrated
engineering heuristics, not measured accuracy. Landmark alignment, LBP/ORB
methods, calibration and benchmark evidence remain pending in Phases 3–5.

### Phase 7 — React frontend
Tasks: two drag-and-drop upload cards (preview, name, dimensions, size,
validation status, remove, errors), Compare Faces button with disabled/loading
states, results screen (score, classification, calibration status, identity
fields, detection, geometry, LBP, ORB, SSIM, edge, quality, timing, report),
per-metric bars, explicit unavailable states, real JSON download, disclaimer,
responsive/mobile.
Test command: `npm run build` and manual end-to-end run.

Progress: valid image pairs now compare automatically, the result and JSON
report are shown in the UI, and the status rail uses the pipeline returned by
`GET /api/v1/info` plus completed stages from the comparison response.

### Phase 8 — Automated and end-to-end testing
Tasks: full backend suite (uploads, corrupt, no-face, multi-face, resolutions,
low light, blur, angles, expressions, self-comparison, insufficient ORB/LBP,
INCONCLUSIVE, temp cleanup, concurrency, timeouts), frontend tests, and a real
browser→FastAPI end-to-end verification with no mocks.
Test command: `cd facecompare/backend && python3 -m pytest -q` + `npm run build`.

### Phase 9 — Security, performance, documentation
Tasks: cached singletons for cascades, no needless copies, concurrency limit,
CPU-only, memory limits, README (overview, architecture, install, Windows
PowerShell commands, API docs, formats, detection methodology, landmark
limits, three methods, formulas, calibration, benchmark, privacy, limitations,
troubleshooting), optional Dockerfile.
Test command: `npm run build` + `python3 -m pytest -q`.

### Phase 10 — Final acceptance audit
Checklist in section 9 below, executed and recorded.

---

## 6. Completed tasks

### Phase 0 — COMPLETED
- Inspected workspace: `/app` is a Next.js 16 + React 19 + Tailwind 4 template
  (`src/app`, `src/db`, no pre-existing FaceCompare code). Python **3.11.2**,
  Node **v22.23.4**, npm **10.9.9**. No Python packages installed initially.
- Bootstrap obstacle resolved: `python3 -m venv` fails (`ensurepip` missing,
  `python3.11-venv` has no install candidate) → dependencies installed with
  `python3 -m pip install --user --break-system-packages` (D-002).
- OpenCV **5.1.0** was installed first and **has no cascade XML files and no
  `cv2.CascadeClassifier`** → downgraded to `opencv-python-headless==4.12.0.88`
  (D-003/D-007). Verified 19 cascade files including
  `haarcascade_frontalface_default.xml`, `haarcascade_frontalface_alt*.xml`,
  `haarcascade_eye.xml`, `haarcascade_lefteye_2splits.xml`,
  `haarcascade_righteye_2splits.xml`; `cv2.ORB_create` available;
  `skimage.feature.local_binary_pattern` available.
- Created the `facecompare/` tree (backend app/api/core/schemas/utils, tests,
  frontend src, benchmark) and wrote this file **before** any application code.

### Phase 1 — COMPLETED
Files delivered:
- `backend/app/config.py` — env-driven `Settings` (10 MB, 8000 px, 40 M pixel,
  256 MB decoded ceilings, concurrency, timeout, temp dir, detector choice).
- `backend/app/utils/errors.py` — `AppError` hierarchy, stable error codes and
  `STATUS_BY_CODE` → HTTP mapping (400/413/415/422/404/503/504/500).
- `backend/app/utils/security.py` — `TempImageStore` (random `secrets.token_hex`
  names, resolved-path containment check, idempotent cleanup), `sanitize_filename`,
  `count_temp_dirs` for cleanup assertions.
- `backend/app/utils/image_utils.py` — magic-byte `sniff_format`, EXIF orientation
  read/apply, Pillow decode with header-only dimension checks before pixel
  allocation, RGBA/alpha flattening, `DecodedImage` metadata.
- `backend/app/core/image_loader.py` — `load_image_bytes()` single validated entry point.
- `backend/app/core/image_validator.py` — `validate_upload()` returning a
  `ValidationReport` with ordered `checks[]`, `warnings[]` and structured `error`.
- `backend/app/schemas/{request,response}.py` — `ComparisonOptions` (non-negative
  weights + normalisation, detector whitelist, threshold validation) and the
  health/info/validate/error response models.
- `backend/app/api/routes.py` — `GET /health`, `GET /api/v1/health`,
  `GET /api/v1/info`, `POST /api/v1/validate`, concurrency gate + timeout wrapper,
  capped upload reading.
- `backend/app/main.py` — app factory, local-only CORS, AppError /
  RequestValidationError / unhandled-exception handlers (tracebacks never reach
  the client), `X-Process-Time-Ms` timing middleware, lifespan logging without
  image content.
- `backend/app/cli.py` — `validate` / `info` subprocess JSON entry point used by
  the web tier when FastAPI is not running (D-005).
- `backend/requirements.txt`, `backend/.env.example`, `backend/pytest.ini`.
- **Post-run fix (contract bug found by live testing):** the CLI transport
  returned no `performance` block, so `response.performance.processing_time_ms`
  threw in the UI. Fixed in `src/server/pythonBridge.ts` (measure + inject
  `performance.processing_time_ms`), `src/services/api.ts` (defensive default)
  and `src/pages/Home.tsx` (optional chaining). Re-verified: the CLI response
  now has keys `['engine','image','performance','status','success','warnings']`.
- Web tier (D-004): `src/server/pythonBridge.ts`, `src/app/api/v1/validate/route.ts`,
  `src/app/api/v1/info/route.ts`, `src/app/api/health/route.ts`,
  `src/types/comparison.ts`, `src/services/api.ts`,
  `src/components/{ImageUploader,ImagePreview,AnalysisDetails,StatusRail}.tsx`,
  `src/pages/Home.tsx`, `src/app/{page,layout,globals}.tsx/css`,
  `src/styles/global.css`, `public/images/{optics-bench,plate-empty}.jpg`.

### Phase 2 — COMPLETED
- `backend/app/core/preprocessing.py` — grayscale, CLAHE, gamma, auto-enhance,
  variance-of-Laplacian blur, mean-luma brightness, std-luma contrast, 8×8
  blockiness ratio, dark-pixel shadow fraction, edge density, eye-centre pose
  proxy, and `ImageQualityReport` with documented heuristic thresholds.
- `backend/app/core/face_detector.py` — `BaseDetector` / `HaarCascadeDetector` /
  `LBPCascadeDetector`, cascade discovery, bounded detection pyramid, five
  presets, IoU clustering, three-rule acceptance, `DetectionResult.to_dict()`,
  `FaceDetector.detect()` (0/1/many enforcement) and `detect_all()`.
- `backend/app/utils/errors.py` — added `FaceNotFoundError` (422) and
  `MultipleFacesError` (422 with every rejected box).
- `backend/app/schemas/response.py` — `DetectResponse`.
- `backend/app/api/routes.py` — `POST /api/v1/detect`.
- `backend/app/cli.py` — `detect` subcommand (web-tier fallback transport).
- `backend/conftest.py` — injects the project-local `.pypkgs` on `sys.path`.
- `backend/tests/fixtures/{face-single,face-double}.jpg` — generated portraits
  used **only** as detection fixtures, never as accuracy evidence.
- `backend/tests/test_face_detection.py` — 30 tests.
- Web tier: `src/server/pythonBridge.ts` now exports `.pypkgs` on `PYTHONPATH`
  for every spawned interpreter (D-008), and `requirements.txt` was rewritten
  with the versions actually resolved instead of guessed pins.

## 7. Pending tasks

Everything in Phases 2–10 as listed in section 5.

## 8. Known issues and blockers

- No labelled, licensed face dataset is available in this environment →
  benchmark accuracy stays **NOT EVALUATED** until one is supplied (Phase 5).
- Python here is **3.11.2**, not 3.12+ (D-001); `python3 -m venv` is unavailable
  (D-002). No `py` launcher on Linux (D-003).
- **Environment reset wipes `pip --user` installs** — this took the engine (and
  the preview page's validation call) offline between sessions. Fixed by
  installing into `backend/.pypkgs` inside the project and exporting
  `PYTHONPATH` from the web tier (D-008). If the directory ever disappears:
  `python3 -m pip install --target facecompare/backend/.pypkgs -r facecompare/backend/requirements.txt`.
- Preview processes do not survive between sessions; the site must be started
  with `build_and_start` at the end of every session.
- **Documented detection limits (not bugs):** a frontal Haar cascade fails on a
  ~30° profile (returns `FACE_NOT_FOUND` rather than guessing), and eye-based
  pose is reported `unavailable` on underexposed images.

## 9. Important technical decisions

| ID | Decision | Rationale |
| --- | --- | --- |
| D-001 | Target Python 3.11.2 in this sandbox; code stays 3.11-compatible (no 3.12-only syntax) so it also runs on 3.12+ | The platform image ships 3.11.2 and `python3.11-venv` has no install candidate |
| D-002 | Dependencies installed with `python3 -m pip install --user --break-system-packages`; no virtualenv | `ensurepip` is missing, so `venv` cannot bootstrap; `--user` keeps the system tree untouched |
| D-003 | Pin `opencv-python-headless==4.12.0.88` | OpenCV **5.x ships no cascade XML files and no `cv2.CascadeClassifier`**, which would silently remove Haar detection |
| D-004 | The React frontend is implemented in the workspace's Next.js 16 App Router (React 19 + TS + Tailwind) instead of a separate Vite build | The preview/CI harness builds and serves the root Next app; this keeps one React frontend instead of two divergent ones, and satisfies "frontend and backend stay separate" |
| D-005 | The web layer calls FastAPI at `http://127.0.0.1:8000` first and falls back to `python3 -m app.cli` subprocess | Keeps every image inside the machine while remaining functional when the standalone API server is not running |
| D-006 | No database (per brief): in-memory + per-request temp files under `FACECOMPARE_TEMP_DIR`, always removed | Privacy requirement |
| D-007 | OpenCV 5 was downgraded rather than reimplemented | Haar/LBP cascades are mandated by the brief |
| D-008 | Dependencies installed with `pip install --target facecompare/backend/.pypkgs` and put on `PYTHONPATH` by `src/server/pythonBridge.ts` and `backend/conftest.py` | An environment reset deleted `~/.local`, taking the engine offline and breaking the page's validation call; project-local installs survive resets and need no venv |
| D-009 | Test/dev commands carry the prefix `PYTHONPATH=.pypkgs` | `python3 -m pytest` must resolve `pytest`, `cv2` and `skimage` from the project-local directory before anything else |
| D-010 | Detection reports `preset_agreement`, `distinct_cascades` and `preset_hits` instead of a confidence percentage | Haar cascades expose no calibrated probability; counting reproducibility across documented presets is measurable and honest |

## 10. Files created or modified

| File | Phase | Purpose |
| --- | --- | --- |
| `facecompare/PROCESS.md` | 0 | this file |
| `facecompare/.gitignore` | 0 | ignore venv/cache/temp artifacts |
| `facecompare/backend/requirements.txt` | 1 | pinned backend dependencies |
| `facecompare/backend/.env.example` | 1 | documented configuration |
| `facecompare/backend/app/config.py` | 1 | settings |
| `facecompare/backend/app/main.py` | 1 | FastAPI app |
| `facecompare/backend/app/cli.py` | 1 | subprocess JSON entry point |
| `facecompare/backend/app/api/routes.py` | 1 | endpoints |
| `facecompare/backend/app/core/image_loader.py` | 1 | decode |
| `facecompare/backend/app/core/image_validator.py` | 1 | validation |
| `facecompare/backend/app/schemas/{request,response}.py` | 1 | contracts |
| `facecompare/backend/app/utils/{errors,image_utils,security}.py` | 1 | support |
| `facecompare/backend/tests/*` | 1 | validation/API tests |
| `src/app/*`, `src/lib/*` | 1 | React upload/validation UI |
| `facecompare/backend/app/core/preprocessing.py` | 2 | quality metrics + enhancement |
| `facecompare/backend/app/core/face_detector.py` | 2 | Haar/LBP detection, clustering, 0/1/many rules |
| `facecompare/backend/app/{api/routes.py,schemas/response.py,utils/errors.py,cli.py}` | 2 | detect endpoint, DetectResponse, face errors, CLI `detect` |
| `facecompare/backend/conftest.py` | 2 | project-local `.pypkgs` on `sys.path` |
| `facecompare/backend/tests/fixtures/*.jpg` | 2 | generated detection fixtures |
| `facecompare/backend/tests/test_face_detection.py` | 2 | 30 detection/quality/API tests |
| `facecompare/backend/requirements.txt`, `.gitignore`, `README.md` | 2 | real pinned versions, D-008 docs |
| `src/server/pythonBridge.ts` | 2 | `PYTHONPATH=.pypkgs` for spawned interpreters |

## 11. Last successful test results

**Phase 0 environment probe**
```
Python 3.11.2 · Node v22.23.4 · npm 10.9.9
opencv-python-headless 4.12.0 — 19 cascade XML files present
scikit-image 0.26.0 (feature.local_binary_pattern ✓) · FastAPI 0.166.0 · SciPy 1.17.1
```

**Phase 1 backend suite** — `cd facecompare/backend && python3 -m pytest -q`
```
65 passed, 1 warning in 2.48s
```
(1 warning is a Starlette deprecation inside `fastapi.testclient`, not a failure.)
Coverage of the phase checklist: valid JPEG/PNG/WEBP uploads, missing field,
empty file, wrong extension, extension/content mismatch, non-image content,
truncated/corrupt PNG, GIF rejection, 11 MB payload → 413, 8100 px side → 422
`IMAGE_TOO_LARGE`, pixel ceiling → `IMAGE_TOO_MANY_PIXELS`, decoded-memory
ceiling → `IMAGE_MEMORY_LIMIT`, EXIF orientation 6 applied (400×200 → 200×400),
small-image and EXIF warnings, path-traversal filename neutralised, report
serialisation, determinism, 6 concurrent uploads, temp-dir cleanup assertions.

**Live server smoke test** (`uvicorn app.main:app --port 8000`)
```
GET  /health          200 {"status":"ok","detection_available":true,"uptime_s":4.67}
GET  /api/v1/info     200 6 methods, limits, privacy flags, 10-stage pipeline
POST /api/v1/validate 200 valid PNG -> 10/10 checks PASS, 8.99 ms
POST /api/v1/validate 415 notes.txt -> UNSUPPORTED_FORMAT (structured envelope)
python3 -m app.cli validate --file /tmp/t.png  -> exit 0, JSON on stdout
```

**Web tier / end-to-end (production build served by the preview)**
```
GET /api/health       200 engine.reachable=true transport=cli latency_ms=269
GET /api/v1/info      200 proxied from the local engine
POST /api/v1/validate 200 in 0.239 s (FastAPI down -> python subprocess fallback)
GET /                 200 21 607 bytes, FaceCompare UI rendered
npm run build         exit 0 (routes: /, /api/health, /api/v1/info, /api/v1/validate)
npm exec tsc -- --noEmit  exit 0
npx next typegen      exit 0
```

**Phase 2 backend suite** — `cd facecompare/backend && PYTHONPATH=.pypkgs python3 -m pytest -q`
```
Phase 2 only: 30 passed, 1 warning in 11.03s
Whole suite : 95 passed, 1 warning in 13.17s   (65 Phase 1 + 30 Phase 2)
```
Individual detector timings measured on the fixtures (CPU, no GPU):
```
face-single.jpg  -> 1 face  bbox (129,500,861,861) agreement 1.0  rule=two_cascades_agree  0.48 s
face-double.jpg  -> MULTIPLE_FACES (2 boxes: 1105,201,523,523 and 252,318,486,486)
gradient         -> FACE_NOT_FOUND                                     0.09 s
dark x0.20       -> detected, quality FAILED (5 issues incl. underexposed), pose unavailable
Gaussian k=31    -> detected, quality FAILED ("face region is blurry")
clip +110        -> detected, quality FAILED ("overexposed")
resized 320/480/1600 -> all detect exactly one face
rotate ±12°      -> detected, pose reliable (roll ≈ -0.5°..-1.7°)
rotate 30°       -> FaceNotFound (frontal cascade limit, reported honestly)
quality on the clean fixture: blur face 79.07 (≥60), brightness 149.3, contrast 46.19,
  face 861 px (ratio 0.7688), blockiness 1.317 (<1.60), shadow 4.7 % (<35 %), issues []
blockiness calibration: smooth PNG 0.999 · JPEG q95 1.315 · q60 1.645 · q30 1.941 · q10 2.911
```

## 12. Exact next action

**Next action → Phase 3: face alignment and geometric feature extraction**
(`facecompare/backend/app/core/landmark_detector.py` +
`facecompare/backend/app/core/face_aligner.py` +
`facecompare/backend/app/core/geometric_analysis.py` +
`tests/test_alignment.py`), then update this file and stop.

Reminder for the next session: read this file first, run
`cd facecompare/backend && PYTHONPATH=.pypkgs python3 -m pytest -q` before
touching anything, and re-create `backend/.pypkgs` with
`python3 -m pip install --target .pypkgs -r requirements.txt` if the
environment was reset.

## 13. Final project acceptance checklist

- [ ] FastAPI starts; health/info endpoints respond
- [ ] Image validation covers size/format/corruption/dimensions/EXIF/bombs
- [ ] Face detection: 0 faces → error, >1 faces → rejection, 1 face → proceeds
- [ ] Image alignment works where eyes are reliable, safe fallback otherwise
- [ ] Geometric / LBP / ORB methods each return independent, real measurements
- [ ] SSIM + NCC + edge + gradient + histogram computed
- [ ] Score fusion with reported effective weights; unavailable metrics excluded
- [ ] `INCONCLUSIVE` produced when evidence is insufficient
- [ ] `identity_probability: null`, `identity_verified: false`, interpretation text
- [ ] Temporary files cleaned on success and failure
- [ ] React UI: upload, preview, validate, compare, results, warnings, JSON download, mobile
- [ ] Automated test suite executed and results recorded here
- [ ] Frontend → backend verified end-to-end with no mocked responses
- [ ] No AI APIs, no neural face models, no mock metrics, no TODO stubs
- [ ] README complete; benchmark accuracy marked **NOT EVALUATED** if no dataset
