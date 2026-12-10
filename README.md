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

## Ba chế độ gợi ý

Chọn ngay trên giao diện trò chuyện:

| Chế độ | Cách làm | Cần LLM |
|---|---|---|
| Recommender | Mô hình gợi ý (GCN + Transformer) cộng điểm khớp thuộc tính; job vi phạm điều người dùng tránh bị đẩy xuống | Không |
| CARE | LLM xếp lại 30 ứng viên của mô hình gợi ý, rồi ghép với thứ hạng của mô hình (`CARE_FUSE=1`) | Có |
| Agent | LLM đọc yêu cầu thành truy vấn (muốn, tránh, lương, yêu cầu khác); công cụ tìm trên cả danh mục, nới điều kiện khi thiếu; LLM xếp lại và viết câu trả lời | Có |

Khi LLM lỗi hoặc quá giờ (`AGENT_TIMEOUT`, `CARE_TIMEOUT`, `CARE_REPLY_TIMEOUT`), mỗi chế độ có đường dự phòng không cần LLM và ghi chú lý do vào câu trả lời.

## Đánh giá

    python scripts/eval_agent.py --workers 3                      # bộ ràng buộc 200 tình huống + 300 hội thoại cũ
    python scripts/eval_agent.py --bench data/constraint_bench_holdout.jsonl --part A --tag holdout   # bộ độc lập 80 tình huống
    python scripts/measure_latency.py --per-cat 2                 # độ trễ thật, không cache

Kết quả mới nhất: `runs/eval_agent_v3/`, `runs/eval_holdout_v3/`, `runs/latency/` (mỗi thư mục có `REPORT.md`).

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
