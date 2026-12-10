from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import current_user
from ..models import Conversation, Feedback, Job, Message, Recommendation, SavedJob, User, now
from ..schemas import (ConversationCreate, ConversationDetail, ConversationOut, FeedbackIn, JobOut, MessageOut,
                       RecommendationOut, SendMessageIn)
from ..services.engine import engine
from ..services.scoring import criteria_scores, gap_skills, prefs_from_meta

router = APIRouter(prefix="/conversations", tags=["conversations"])

GREETING = "Xin chào! Mình là trợ lý tìm việc IT. Bạn đang quan tâm vị trí, kỹ năng và khu vực nào?"
HINT = ("Mình chưa nhận ra vị trí, kỹ năng hay khu vực nào. Bạn thử nói ví dụ: "
        "Mình muốn tìm việc data analyst ở Hà Nội, biết sql và power bi.")


def get_owned(db: Session, user: User, conv_id: str) -> Conversation:
    conv = db.get(Conversation, conv_id)
    if conv is None or conv.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Không tìm thấy cuộc trò chuyện")
    return conv


def build_turns(db: Session, conv: Conversation) -> list[dict]:
    """Ngu canh hoi thoai cho recommender: tin nhan va phan hoi thich/khong hop xep theo thoi gian.

    Luot cua he thong ghi kem ten cac tin da goi y (khoa "shown") de LLM biet nguoi dung da thay gi;
    luot phan hoi duoc danh dau kind="feedback" de khong bi doc nhu yeu cau moi."""
    events = []
    for m in conv.messages:
        if m.role == "user":
            events.append((m.created_at, m.id, {"role": "user", "text": m.text}))
            continue
        turn = {"role": "system", "text": m.text}
        recs = sorted(m.recommendations, key=lambda r: r.rank)
        if recs:
            turn["text"] += " Các tin đã gợi ý: " + "; ".join(
                f"[{r.rank}] {engine.label(r.job_idx)}" for r in recs) + "."
            turn["shown"] = [r.job_idx for r in recs]
        events.append((m.created_at, m.id, turn))
    fb = db.scalars(select(Feedback).where(Feedback.conversation_id == conv.id)).all()
    for f in fb:
        label = engine.label(f.job_idx)
        text = (f"Tin {label} nhìn khá ổn, mình thích kiểu này." if f.value == "like"
                else f"Mình đã xem {label} rồi nhưng không hợp lắm.")
        events.append((f.created_at, 10 ** 9 + f.id,
                       {"role": "user", "text": text, "kind": "feedback", "job": f.job_idx, "value": f.value}))
    events.sort(key=lambda e: (e[0].replace(tzinfo=None), e[1]))
    return [{"role": "system", "text": GREETING}] + [e[2] for e in events]


def to_rec_out(job: Job, rank: int, reason: str, prefs: dict, feedback: str | None, saved: bool) -> RecommendationOut:
    return RecommendationOut(rank=rank, reason=reason, job=JobOut.model_validate(job), feedback=feedback, saved=saved,
                             criteria=criteria_scores(job, prefs), gap_skills=gap_skills(job, prefs))


def to_message_out(db: Session, m: Message, user: User, fb_map: dict[int, str], saved: set[int]) -> MessageOut:
    prefs = prefs_from_meta(m.meta)
    recs = [to_rec_out(r.job, r.rank, r.reason, prefs, fb_map.get(r.job_idx), r.job_idx in saved)
            for r in m.recommendations]
    return MessageOut(id=m.id, role=m.role, text=m.text, mode=m.mode, latency_s=m.latency_s,
                      entities=(m.meta or {}).get("entities", []), created_at=m.created_at, recommendations=recs,
                      top_count=len((m.meta or {}).get("top", [])))


def user_state(db: Session, user: User, conv_id: str) -> tuple[dict[int, str], set[int]]:
    fb = {f.job_idx: f.value for f in db.scalars(select(Feedback).where(Feedback.conversation_id == conv_id))}
    saved = {s.job_idx for s in db.scalars(select(SavedJob).where(SavedJob.user_id == user.id))}
    return fb, saved


@router.post("", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
def create_conversation(body: ConversationCreate, db: Session = Depends(get_db), user: User = Depends(current_user)):
    conv = Conversation(user_id=user.id, mode=body.mode)
    db.add(conv)
    db.commit()
    return conv


@router.get("", response_model=list[ConversationOut])
def list_conversations(db: Session = Depends(get_db), user: User = Depends(current_user)):
    stmt = (select(Conversation).where(Conversation.user_id == user.id)
            .order_by(Conversation.updated_at.desc()).limit(100))
    return list(db.scalars(stmt))


@router.get("/{conv_id}", response_model=ConversationDetail)
def get_conversation(conv_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    conv = get_owned(db, user, conv_id)
    fb, saved = user_state(db, user, conv.id)
    return ConversationDetail(id=conv.id, title=conv.title, mode=conv.mode, created_at=conv.created_at,
                              updated_at=conv.updated_at,
                              messages=[to_message_out(db, m, user, fb, saved) for m in conv.messages])


@router.delete("/{conv_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(conv_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)) -> None:
    db.delete(get_owned(db, user, conv_id))
    db.commit()


@router.post("/{conv_id}/messages", response_model=MessageOut)
def send_message(conv_id: str, body: SendMessageIn, db: Session = Depends(get_db), user: User = Depends(current_user)):
    conv = get_owned(db, user, conv_id)
    mode = body.mode or conv.mode
    user_msg = Message(conversation_id=conv.id, role="user", text=body.text.strip())
    db.add(user_msg)
    if conv.title == "Cuộc trò chuyện mới":
        conv.title = body.text.strip()[:60]
    conv.mode = mode
    conv.updated_at = now()
    db.commit()
    db.refresh(conv)

    shown = {r.job_idx for m in conv.messages for r in m.recommendations}
    disliked = {f.job_idx for f in db.scalars(select(Feedback).where(Feedback.conversation_id == conv.id,
                                                                     Feedback.value == "dislike"))}
    inactive = {j for (j,) in db.execute(select(Job.idx).where(Job.is_active.is_(False)))}
    try:
        res = engine.recommend(build_turns(db, conv), shown | disliked | inactive, body.n, mode)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Hệ gợi ý gặp lỗi: " + type(e).__name__) from e

    if not res.understood:
        text = HINT
    elif res.ranked:
        text = res.reply
    else:
        text = "Mình chưa còn tin nào phù hợp hơn. Bạn thử nới điều kiện (khu vực, cấp độ) nhé."
    reply = Message(conversation_id=conv.id, role="assistant", text=text, mode=res.mode if res.ranked else None,
                    latency_s=res.latency_s if res.ranked else None,
                    meta={"entities": res.entities, "avoid": res.avoid, "top": [[j, why] for j, why in res.top],
                          **({"query": res.query} if res.query else {})})
    reply.recommendations = [Recommendation(job_idx=j, rank=i + 1, reason=res.reasons.get(j, ""))
                             for i, j in enumerate(res.ranked)]
    db.add(reply)
    conv.updated_at = now()
    db.commit()
    db.refresh(reply)
    fb, saved = user_state(db, user, conv.id)
    return to_message_out(db, reply, user, fb, saved)


@router.get("/{conv_id}/messages/{message_id}/top", response_model=list[RecommendationOut])
def message_top(conv_id: str, message_id: int, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Danh sach top mo rong cua mot cau tra loi (luu tai thoi diem tra loi; bo qua tin da tat)."""
    conv = get_owned(db, user, conv_id)
    msg = db.get(Message, message_id)
    if msg is None or msg.conversation_id != conv.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Không tìm thấy tin nhắn")
    pairs = (msg.meta or {}).get("top", [])
    jobs = {j.idx: j for j in db.scalars(select(Job).where(Job.idx.in_([p[0] for p in pairs]),
                                                           Job.is_active.is_(True)))}
    fb, saved = user_state(db, user, conv.id)
    prefs = prefs_from_meta(msg.meta)
    return [to_rec_out(jobs[j], i + 1, why, prefs, fb.get(j), j in saved)
            for i, (j, why) in enumerate(pairs) if j in jobs]


@router.post("/{conv_id}/feedback", status_code=status.HTTP_204_NO_CONTENT)
def give_feedback(conv_id: str, body: FeedbackIn, db: Session = Depends(get_db), user: User = Depends(current_user)):
    conv = get_owned(db, user, conv_id)
    if db.get(Job, body.job_idx) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Không tìm thấy việc làm")
    row = db.scalar(select(Feedback).where(Feedback.conversation_id == conv.id, Feedback.job_idx == body.job_idx))
    if row is None:
        db.add(Feedback(user_id=user.id, conversation_id=conv.id, job_idx=body.job_idx, value=body.value))
    else:
        row.value = body.value
    db.commit()
