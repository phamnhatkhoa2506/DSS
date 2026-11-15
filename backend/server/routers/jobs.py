from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import distinct, func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import current_user
from ..models import Job, SavedJob, User
from ..schemas import JobOut, JobPage

router = APIRouter(tags=["jobs"])


def search_jobs(db: Session, q: str, location: str, level: str, role: str, page: int, page_size: int,
                include_inactive: bool = False) -> JobPage:
    stmt = select(Job)
    if not include_inactive:
        stmt = stmt.where(Job.is_active.is_(True))
    if q.strip():
        like = "%" + q.strip().replace("%", "") + "%"
        stmt = stmt.where(Job.title.ilike(like) | Job.company.ilike(like))
    for col, val in ((Job.location, location), (Job.level, level), (Job.role, role)):
        if val:
            stmt = stmt.where(col == val)
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = db.scalars(stmt.order_by(Job.idx).offset((page - 1) * page_size).limit(page_size)).all()
    return JobPage(items=[JobOut.model_validate(r) for r in rows], total=total, page=page, page_size=page_size)


@router.get("/jobs", response_model=JobPage)
def list_jobs(q: str = "", location: str = "", level: str = "", role: str = "", page: int = Query(1, ge=1),
              page_size: int = Query(20, ge=1, le=100), db: Session = Depends(get_db),
              _: User = Depends(current_user)) -> JobPage:
    return search_jobs(db, q, location, level, role, page, page_size)


@router.get("/jobs/filters")
def job_filters(db: Session = Depends(get_db), _: User = Depends(current_user)) -> dict:
    def vals(col):
        return [v for (v,) in db.execute(select(distinct(col)).where(Job.is_active.is_(True)).order_by(col)) if v]

    return {"locations": vals(Job.location), "levels": vals(Job.level), "roles": vals(Job.role)}


@router.get("/jobs/{idx}", response_model=JobOut)
def get_job(idx: int, db: Session = Depends(get_db), _: User = Depends(current_user)) -> Job:
    job = db.get(Job, idx)
    if job is None or not job.is_active:
        raise HTTPException(404, "Không tìm thấy việc làm")
    return job


@router.get("/saved", response_model=list[JobOut])
def saved_jobs(db: Session = Depends(get_db), user: User = Depends(current_user)) -> list[Job]:
    stmt = (select(Job).join(SavedJob, SavedJob.job_idx == Job.idx).where(SavedJob.user_id == user.id)
            .order_by(SavedJob.created_at.desc()))
    return list(db.scalars(stmt))


@router.put("/saved/{idx}", status_code=204)
def save_job(idx: int, db: Session = Depends(get_db), user: User = Depends(current_user)) -> None:
    if db.get(Job, idx) is None:
        raise HTTPException(404, "Không tìm thấy việc làm")
    if db.get(SavedJob, (user.id, idx)) is None:
        db.add(SavedJob(user_id=user.id, job_idx=idx))
        db.commit()


@router.delete("/saved/{idx}", status_code=204)
def unsave_job(idx: int, db: Session = Depends(get_db), user: User = Depends(current_user)) -> None:
    row = db.get(SavedJob, (user.id, idx))
    if row is not None:
        db.delete(row)
        db.commit()
