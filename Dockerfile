# Build frontend
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci || npm install
COPY frontend/ ./
RUN npm run build

# Backend + frontend da build
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv
COPY backend/requirements.txt backend/requirements.txt
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r backend/requirements.txt
COPY care/ care/
COPY backend/ backend/
COPY data/catalog.jsonl data/catalog.jsonl
COPY runs/recommender.pt runs/m3_description.txt runs/
COPY --from=web /web/dist frontend/dist
WORKDIR /srv/backend
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && python -m server.seed && uvicorn server.main:app --host 0.0.0.0 --port 8000 --workers 1"]
