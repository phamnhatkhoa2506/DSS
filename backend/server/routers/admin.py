from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import require_admin
from ..models import Conversation, Feedback, Job, Message, SavedJob, User, now
from ..schemas import JobOut, JobPage, JobPatch, StatsOut, UserOut, UserPatch
from .jobs import search_jobs

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


def _count(db: Session, stmt) -> int:
    return db.scalar(select(func.count()).select_from(stmt.subquery())) or 0


@router.get("/stats", response_model=StatsOut)
def stats(db: Session = Depends(get_db)) -> StatsOut:
    def avg_latency(mode: str):
        v = db.scalar(select(func.avg(Message.latency_s)).where(Message.role == "assistant", Message.mode == mode))
        return round(float(v), 3) if v is not None else None

    by_mode = {m: c for m, c in db.execute(select(Message.mode, func.count()).where(
        Message.role == "assistant", Message.mode.is_not(None)).group_by(Message.mode))}
    since = now() - timedelta(days=14)
    per_day = [{"date": str(d), "count": c} for d, c in db.execute(
        select(func.date(Message.created_at), func.count()).where(Message.created_at >= since)
        .group_by(func.date(Message.created_at)).order_by(func.date(Message.created_at)))]
    top = [{"idx": i, "title": t, "company": c, "likes": n} for i, t, c, n in db.execute(
        select(Job.idx, Job.title, Job.company, func.count(Feedback.id)).join(Feedback, Feedback.job_idx == Job.idx)
        .where(Feedback.value == "like").group_by(Job.idx, Job.title, Job.company)
        .order_by(func.count(Feedback.id).desc()).limit(5))]
    return StatsOut(
        users=_count(db, select(User)), conversations=_count(db, select(Conversation)),
        messages=_count(db, select(Message)), jobs_total=_count(db, select(Job)),
        jobs_active=_count(db, select(Job).where(Job.is_active.is_(True))),
        likes=_count(db, select(Feedback).where(Feedback.value == "like")),
        dislikes=_count(db, select(Feedback).where(Feedback.value == "dislike")),
        saved=_count(db, select(SavedJob)), avg_latency_care_s=avg_latency("care"),
        avg_latency_recommender_s=avg_latency("recommender"), avg_latency_agent_s=avg_latency("agent"),
        replies_by_mode=by_mode,
        messages_per_day=per_day, top_liked_jobs=top)


@router.get("/users", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db), limit: int = Query(200, ge=1, le=500)):
    return list(db.scalars(select(User).order_by(User.id).limit(limit)))


@router.patch("/users/{user_id}", response_model=UserOut)
def patch_user(user_id: int, body: UserPatch, db: Session = Depends(get_db), admin: User = Depends(require_admin)):
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(404, "Không tìm thấy người dùng")
    if user.id == admin.id and (body.is_active is False or (body.role and body.role != "admin")):
        raise HTTPException(400, "Không thể tự khóa hoặc tự hạ quyền chính mình")
    if body.role is not None:
        user.role = body.role
    if body.is_active is not None:
        user.is_active = body.is_active
    db.commit()
    return user


@router.get("/jobs", response_model=JobPage)
def admin_jobs(q: str = "", location: str = "", level: str = "", role: str = "", page: int = Query(1, ge=1),
               page_size: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)) -> JobPage:
    return search_jobs(db, q, location, level, role, page, page_size, include_inactive=True)


@router.patch("/jobs/{idx}", response_model=JobOut)
def patch_job(idx: int, body: JobPatch, db: Session = Depends(get_db)):
    job = db.get(Job, idx)
    if job is None:
        raise HTTPException(404, "Không tìm thấy việc làm")
    for field, value in body.model_dump(exclude_unset=True).items():
        setattr(job, field, value)
    db.commit()
    return job
