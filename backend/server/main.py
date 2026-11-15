"""FastAPI app: API /api/v1 + phuc vu frontend da build (frontend/dist)."""
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from .config import settings
from .db import engine as db_engine
from .routers import admin, auth, conversations, jobs
from .services.engine import engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.validate()
    engine.load()  # nap recommender luc khoi dong de luot dau khong bi cham
    yield


app = FastAPI(title="CARE Jobs API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"],
                   allow_credentials=False)

api = APIRouter(prefix="/api/v1")
api.include_router(auth.router)
api.include_router(conversations.router)
api.include_router(jobs.router)
api.include_router(admin.router)


@api.get("/health", tags=["system"])
def health() -> dict:
    try:
        with db_engine.connect() as c:
            c.execute(text("SELECT 1"))
        db_ok = True
    except Exception:  # noqa: BLE001
        db_ok = False
    return {"ok": db_ok, "database": db_ok, "recommender_loaded": engine.loaded, "llm": settings.care_llm,
            "llm_error": engine.llm_error, "strategy": settings.care_strategy, "adaptation": settings.care_adapt}


app.include_router(api)

dist = settings.frontend_dist
if dist.exists():
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        f = (dist / path).resolve()
        if path and f.is_file() and dist.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(dist / "index.html")
