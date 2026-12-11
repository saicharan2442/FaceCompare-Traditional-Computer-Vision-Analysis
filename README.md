# FaceCompare-Traditional-Computer-Vision-Analysis

## Local environment

Copy `.env.example` to `.env` and set `DATABASE_URL` to a PostgreSQL connection
string for your local database. The root `.env` is ignored by Git.

The Python backend has additional optional settings in
`facecompare/backend/.env.example`. Copy that file to `facecompare/.env` to
override backend defaults; the backend reads its configuration from that path.
Do not commit either `.env` file.
