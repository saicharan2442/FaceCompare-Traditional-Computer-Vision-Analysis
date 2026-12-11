# FaceCompare

Local, CPU-only comparison of two facial images using **traditional computer
vision** — Haar cascade detection, geometric measurement, Local Binary Pattern
texture statistics, ORB feature correspondence and classical structural metrics.

> **Visual similarity only.** This application does not establish a person's
> identity and does not provide a validated identity probability. It uses no
> external AI APIs, no cloud recognition services and no neural face-recognition
> models. Uploaded images never leave the machine and are not stored.

## Status

Development is phased and tracked in [`PROCESS.md`](./PROCESS.md) — that file is
the roadmap, decision log and checkpoint. Read it first when resuming work.

| Phase | Description | Status |
| --- | --- | --- |
| 0 | Workspace inspection and development plan | COMPLETED |
| 1 | Backend foundation and image validation | COMPLETED |
| 2 | Face detection and image-quality analysis | COMPLETED |
| 3–5 | Alignment, comparison methods, calibrated fusion | PENDING |
| 6–7 | Comparison API and frontend integration | IN_PROGRESS |
| 8–10 | Testing, documentation, final audit | PENDING |

## Layout

```
facecompare/
├── PROCESS.md          roadmap, decision log, checkpoints
├── backend/            FastAPI + OpenCV/NumPy/SciPy/scikit-image pipeline
│   ├── app/{main,config,cli}.py
│   ├── app/api/        HTTP endpoints
│   ├── app/core/       loader, validator, detector, alignment, methods, fusion
│   ├── app/schemas/    Pydantic contracts
│   ├── app/utils/      errors, image helpers, safe temp storage
│   └── tests/          pytest suite
├── frontend/           React component sources shared with the web tier
└── benchmark/          labelled-dataset evaluation tooling (Phase 5)
```

The web tier in the repository root is a React 19 + TypeScript client for
reference-face versus new-capture comparison. It validates uploaded images and automatically compares a pair through
`POST /api/v1/compare` (FastAPI when running, `python3 -m app.cli` as a local
fallback). The backend provides normalized face-region structural similarity
and color-histogram measurements; the fused score is explicitly uncalibrated
and is not an identity probability. It labels scores ≥75% “likely same person”
and scores below 75% “likely not the same person.” This is an uncalibrated
engineering threshold, not measured accuracy or verified identity.

## Quick start

Backend (Python 3.11+, CPU only):

```bash
cd facecompare/backend
python3 -m pip install --target .pypkgs -r requirements.txt
PYTHONPATH=.pypkgs python3 -m uvicorn app.main:app --reload   # http://127.0.0.1:8000
PYTHONPATH=.pypkgs python3 -m pytest -q                        # test suite
```

> Dependencies are installed **into the project** (`backend/.pypkgs`) because
> this environment has no working `venv` bootstrap and `pip --user` installs are
> wiped on reset (decisions D-002/D-008). The web tier adds `.pypkgs` to
> `PYTHONPATH` automatically for its subprocess calls, so the site works with no
> environment variables set. On a normal machine, `python3 -m venv .venv` +
> `pip install -r requirements.txt` works exactly as usual.
>
> `opencv-python-headless` is pinned to 4.x because OpenCV 5 removed the cascade
> resources this project depends on.

Web tier (from the repository root):

```bash
npm install
npm run dev                                     # http://localhost:3000
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | liveness probe |
| `GET` | `/api/v1/info` | formats, limits, methods, privacy flags, pipeline |
| `POST` | `/api/v1/validate` | validate one multipart upload (`image`) |
| `POST` | `/api/v1/detect` | detect the face + report image quality (Phase 2) |
| `POST` | `/api/v1/compare` | compare one detected face from each multipart upload (`image1`, `image2`) |

`POST /api/v1/detect` returns `FACE_NOT_FOUND` (422) when no face is present and
`MULTIPLE_FACES` (422) with the rejected boxes when more than one is present —
it never picks a face silently. Detection reports reproducibility counters
(`preset_agreement`, `distinct_cascades`) instead of a confidence percentage,
because Haar cascades do not expose a calibrated probability.

Supported formats: **JPG, JPEG, PNG, WEBP** — verified by content signature, not
by file name. Limits: 10 MB per image, 8000 px per side, 40 M pixels, 256 MB
decoded buffer. EXIF orientation is applied before analysis.

## Configuration

Copy `facecompare/backend/.env.example` to `.env` to override limits, timeouts,
concurrency and (from Phase 5) fusion weights and thresholds. Every value has a
safe default; the app runs without a `.env` file.

## Privacy

Images are decoded in memory, processed locally, and never written to permanent
storage. Any temporary file is created under a random name inside a
per-request directory and removed whether the request succeeds or fails.
Logs contain byte sizes, durations and error codes only — never pixels.
