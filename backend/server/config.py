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
    care_timeout = float(os.environ.get("CARE_TIMEOUT", "30"))  # giay toi da cho mot luot CARE truoc khi quay ve recommender
    care_reply = os.environ.get("CARE_REPLY", "1").lower() not in ("0", "false", "no")  # LLM viet cau tra loi
    care_reply_timeout = float(os.environ.get("CARE_REPLY_TIMEOUT", "20"))
    care_top = int(os.environ.get("CARE_TOP", "30"))  # so tin trong danh sach "Xem top" cua moi luot
    # che do CARE: ghep thu hang recommender voi thu hang LLM (runs/eval_fusion), trong so chon tren tap val cho ST3
    care_fuse = os.environ.get("CARE_FUSE", "1").lower() not in ("0", "false", "no")
    care_fuse_w = float(os.environ.get("CARE_FUSE_W", "1.5"))
    care_fuse_c = float(os.environ.get("CARE_FUSE_C", "5"))
    # che do agent: LLM doc yeu cau thanh truy van co cau truc (care/query.py) roi tim bang care/search.py
    agent_timeout = float(os.environ.get("AGENT_TIMEOUT", "20"))  # giay toi da cho buoc doc yeu cau
    agent_rerank = os.environ.get("AGENT_RERANK", "1").lower() not in ("0", "false", "no")  # LLM xep lai top-k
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
