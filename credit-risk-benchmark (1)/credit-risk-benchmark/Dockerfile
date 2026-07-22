# Dockerfile
#
# WHY THIS EXISTS: packages the trained model + API into a container so it
# runs identically on any machine -- no "works on my laptop" gap between
# development and wherever this actually gets deployed (Python Mastery
# Handbook, Chapter 14/15).
#
# This Dockerfile serves the API only. Training happens separately (locally
# or in CI) and produces results/best_model.pkl, which is COPIED into the
# image -- we deliberately don't retrain inside the container on every
# build, since training is comparatively slow and shouldn't block a
# deploy of unrelated API code changes.

FROM python:3.12-slim

WORKDIR /app

# Install dependencies first (before copying source) so Docker's layer
# cache is reused across builds when only source code changes, not deps.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY results/best_model.pkl ./results/best_model.pkl

EXPOSE 8000

# --host 0.0.0.0 is required inside a container -- 127.0.0.1 would only
# accept connections from inside the container itself.
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]
