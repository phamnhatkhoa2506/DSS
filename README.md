# CARE Jobs

Chatbot gợi ý việc làm CNTT. Backend FastAPI + PostgreSQL, frontend React.

## Chạy bằng Docker (khuyên dùng)

Cần có Docker Desktop.

**1. Tạo file `.env`**

    copy .env.example .env        (macOS/Linux: cp .env.example .env)

Mở `.env` và điền:

- `JWT_SECRET`: chuỗi ngẫu nhiên, ít nhất 32 ký tự
- `ADMIN_PASSWORD`: mật khẩu tài khoản quản trị

**2. Chạy**

    docker compose up -d --build

**3. Mở** http://localhost:8000

- Người dùng: đăng ký tài khoản mới.
- Quản trị: đăng nhập bằng `ADMIN_EMAIL` và `ADMIN_PASSWORD` trong `.env`.

Dừng chương trình:

    docker compose down

## Bật LLM (tùy chọn)

Mặc định `CARE_LLM=none`: chỉ dùng mô hình gợi ý, không cần API key.

Để dùng LLM qua NVIDIA NIM, sửa trong `.env`:

    CARE_LLM=nim:nvidia/nemotron-3-ultra-550b-a55b
    NVIDIA_API_KEY=khóa_của_bạn

Sau đó chạy lại `docker compose up -d`.

## Chạy để phát triển (không bắt buộc)

Cần Python 3.11, Node.js 22 và Docker. Trong `.env`, đặt `POSTGRES_PASSWORD=care` trước khi tạo database.

Database:

    docker compose up -d db

Backend:

    cd backend
    pip install torch
    pip install -r requirements-dev.txt
    python -m alembic upgrade head
    python -m server.seed
    python -m uvicorn server.main:app --port 8000

Frontend (mở terminal khác):

    cd frontend
    npm install
    npm run dev

Mở http://localhost:5173

Chạy test:

    cd backend
    python -m pytest -q

## Thư mục

| Thư mục | Nội dung |
|---|---|
| `care/` | Mô hình gợi ý và pipeline CARE |
| `backend/` | API và database |
| `frontend/` | Giao diện web |
| `data/` | Dữ liệu việc làm và hội thoại |
| `runs/` | Mô hình đã huấn luyện, kết quả đánh giá |
| `scripts/`, `kaggle/` | Tạo dữ liệu, huấn luyện, đánh giá |
| `app/` | Bản demo cũ |
