"""Cau hinh doc tu bien moi truong (va tep .env o thu muc care_jobs)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # care_jobs/


def _load_dotenv() -> None:
    p = ROOT / ".env"
    if p.exists():
        quotes = chr(34) + chr(39)
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip(quotes))


_load_dotenv()
DEV_SECRET = "dev-secret-change-me"


class Settings:
    env = os.environ.get("ENV", "development")
    database_url = os.environ.get("DATABASE_URL", "postgresql+psycopg://care:care@localhost:5433/care")
    jwt_secret = os.environ.get("JWT_SECRET", DEV_SECRET)
    jwt_hours = int(os.environ.get("JWT_HOURS", "12"))
    care_llm = os.environ.get("CARE_LLM", "none")
    care_strategy = os.environ.get("CARE_STRATEGY", "st3")
    care_adapt = os.environ.get("CARE_ADAPT", "m2")
    care_k = int(os.environ.get("CARE_K", "30"))
    cors_origins = [o for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",") if o]
    admin_email = os.environ.get("ADMIN_EMAIL", "admin@carejobs.local")
    admin_password = os.environ.get("ADMIN_PASSWORD", "")
    frontend_dist = Path(os.environ.get("FRONTEND_DIST", ROOT / "frontend" / "dist"))
    catalog_path = Path(os.environ.get("CATALOG_PATH", ROOT / "data" / "catalog.jsonl"))
    checkpoint_path = Path(os.environ.get("CHECKPOINT_PATH", ROOT / "runs" / "recommender.pt"))

    def validate(self) -> None:
        if self.env == "production" and (self.jwt_secret == DEV_SECRET or len(self.jwt_secret) < 32):
            raise RuntimeError("Production can JWT_SECRET ngau nhien, dai it nhat 32 ky tu")


settings = Settings()
