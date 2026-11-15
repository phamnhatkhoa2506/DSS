"""Nap danh muc job vao DB va tao tai khoan admin.  Chay:  python -m server.seed"""
import json
import secrets

from sqlalchemy import select

from .config import settings
from .db import SessionLocal
from .models import Job, User
from .security import hash_password


def seed_jobs(db) -> int:
    existing = {i for (i,) in db.execute(select(Job.idx))}
    n = 0
    for line in settings.catalog_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d["idx"] in existing:
            continue
        db.add(Job(idx=d["idx"], job_id=d["job_id"], title=d["title"], company=d["company"], location=d["location"],
                   level=d["level"], job_type=d["job_type"], role=d["role"], skills=d.get("skills", []),
                   salary=d.get("salary"), description=d.get("description", ""), link=d.get("link")))
        n += 1
    db.commit()
    return n


def ensure_admin(db):
    """Tao admin neu chua co. Tra ve mat khau vua sinh (chi khi khong dat ADMIN_PASSWORD o moi truong dev)."""
    if db.scalar(select(User).where(User.email == settings.admin_email.lower())):
        return None
    pw, generated = settings.admin_password, None
    if not pw:
        if settings.env == "production":
            raise RuntimeError("Production can ADMIN_PASSWORD")
        pw = generated = secrets.token_urlsafe(12)
    db.add(User(email=settings.admin_email.lower(), display_name="Quản trị viên", password_hash=hash_password(pw),
                role="admin"))
    db.commit()
    return generated


def main() -> None:
    with SessionLocal() as db:
        print("jobs them moi:", seed_jobs(db))
        generated = ensure_admin(db)
        print("admin:", settings.admin_email, "| mat khau vua sinh:" if generated else "| da co hoac lay tu ADMIN_PASSWORD", generated or "")


if __name__ == "__main__":
    main()
