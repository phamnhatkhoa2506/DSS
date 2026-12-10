"""Pydantic schemas cho API."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RegisterIn(BaseModel):
    email: str = Field(max_length=255)
    password: str = Field(min_length=8, max_length=128)
    display_name: str = Field(min_length=1, max_length=100)

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        v = v.strip().lower()
        local, _, domain = v.partition("@")
        if not local or "." not in domain or " " in v or domain.startswith(".") or domain.endswith("."):
            raise ValueError("Email không hợp lệ")
        return v


class LoginIn(BaseModel):
    email: str
    password: str


class UserOut(ORM):
    id: int
    email: str
    display_name: str
    role: str
    is_active: bool
    created_at: datetime


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class JobOut(ORM):
    idx: int
    title: str
    company: str
    location: str
    level: str
    job_type: str
    role: str
    skills: list[str]
    salary: str | None
    description: str
    link: str | None
    is_active: bool


class JobPage(BaseModel):
    items: list[JobOut]
    total: int
    page: int
    page_size: int


class JobPatch(BaseModel):
    is_active: bool | None = None
    salary: str | None = Field(default=None, max_length=120)
    description: str | None = None
    link: str | None = Field(default=None, max_length=500)


class RecommendationOut(BaseModel):
    rank: int
    reason: str
    job: JobOut
    feedback: str | None = None  # like | dislike | null
    saved: bool = False
    criteria: dict[str, float] = {}  # muc khop tung tieu chi nguoi dung da neu (role, level, loc, skill), 0..1
    gap_skills: list[str] = []  # ky nang tin co ghi ma nguoi dung chua nhac toi


class MessageOut(BaseModel):
    id: int
    role: str
    text: str
    mode: str | None
    latency_s: float | None
    entities: list[str] = []
    created_at: datetime
    recommendations: list[RecommendationOut] = []
    top_count: int = 0  # so tin trong danh sach top mo rong (0 = khong co, vd tin nhan cu)


class ConversationOut(ORM):
    id: str
    title: str
    mode: str
    created_at: datetime
    updated_at: datetime


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]


class ConversationCreate(BaseModel):
    mode: Literal["care", "recommender", "agent"] = "care"


class SendMessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    mode: Literal["care", "recommender", "agent"] | None = None
    n: int = Field(default=5, ge=1, le=10)


class FeedbackIn(BaseModel):
    job_idx: int
    value: Literal["like", "dislike"]


class UserPatch(BaseModel):
    role: Literal["user", "admin"] | None = None
    is_active: bool | None = None


class StatsOut(BaseModel):
    users: int
    conversations: int
    messages: int
    jobs_total: int
    jobs_active: int
    likes: int
    dislikes: int
    saved: int
    avg_latency_care_s: float | None
    avg_latency_recommender_s: float | None
    avg_latency_agent_s: float | None = None
    replies_by_mode: dict[str, int]
    messages_per_day: list[dict]
    top_liked_jobs: list[dict]
