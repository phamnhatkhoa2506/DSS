# CARE Jobs: hệ thống gợi ý việc làm CNTT bằng hội thoại

Hệ thống gồm thư viện CARE (`care/`), backend FastAPI + PostgreSQL (`backend/`) và frontend React + TypeScript (`frontend/`).
Ứng dụng demo cũ (`app/`, không có database) vẫn được giữ nguyên để đối chiếu.

## Kiến trúc

    Trình duyệt (React SPA)  --HTTPS/JSON-->  FastAPI (backend/server)  --SQLAlchemy-->  PostgreSQL
                                                   |
                                                   +-- care/: recommender (GCN+Transformer) + pipeline CARE
                                                   +-- LLM: Qwen cục bộ hoặc NVIDIA NIM (biến CARE_LLM)

- Backend: xác thực JWT (mật khẩu băm scrypt), phân quyền user/admin, hội thoại và tin nhắn lưu DB, phản hồi thích/không hợp,
  việc đã lưu, tìm kiếm danh mục, thống kê quản trị. Migration bằng Alembic.
- Frontend: đăng nhập/đăng ký, trò chuyện (chọn chế độ CARE hoặc chỉ recommender), lịch sử hội thoại, tìm việc, việc đã lưu,
  trang quản trị (thống kê, người dùng, ẩn/hiện việc).
- Khi build, frontend được FastAPI phục vụ ở đường dẫn gốc, nên chỉ cần một tiến trình web.

## Cơ sở dữ liệu (PostgreSQL)

- users(id, email unique, display_name, password_hash, role, is_active, created_at)
- jobs(idx PK, job_id, title, company, location, level, job_type, role, skills JSONB, salary, description, link, is_active)
- conversations(id PK, user_id FK, title, mode, created_at, updated_at)
- messages(id PK, conversation_id FK, role, text, mode, latency_s, meta JSONB, created_at)
- recommendations(id PK, message_id FK, job_idx FK, rank, reason)
- feedback(id PK, user_id FK, conversation_id FK, job_idx FK, value like/dislike; unique theo hội thoại + job)
- saved_jobs(user_id FK, job_idx FK; PK ghép)

Lưu ý: cột jobs.idx trùng chỉ số trong data/catalog.jsonl mà recommender đã huấn luyện, nên không thêm hay xóa job được nếu chưa huấn luyện lại.
Quản trị viên chỉ ẩn/hiện job (is_active); job bị ẩn không còn được gợi ý.

## Chạy cục bộ (phát triển)

1. Sao chép .env.example thành .env rồi điền JWT_SECRET, ADMIN_PASSWORD.
2. Khởi động database:

        docker compose up -d db

3. Backend:

        cd backend
        pip install -r requirements-dev.txt     (cần torch: pip install torch)
        python -m alembic upgrade head
        python -m server.seed                   (nạp 994 job, tạo admin)
        python -m uvicorn server.main:app --port 8000

4. Frontend (hot reload, proxy /api sang cổng 8000):

        cd frontend
        npm install
        npm run dev                              (http://localhost:5173)

   Hoặc npm run build rồi mở http://localhost:8000 (backend phục vụ bản build).

5. Kiểm thử backend (SQLite tạm, không cần Docker):

        cd backend
        python -m pytest -q

## Chạy toàn bộ bằng Docker

    docker compose up --build        (cần JWT_SECRET và ADMIN_PASSWORD trong .env)

Dịch vụ api tự chạy migration và seed khi khởi động, rồi mở cổng 8000. Image dùng torch bản CPU.

## Cấu hình LLM

- CARE_LLM=none: chỉ dùng recommender (mặc định).
- CARE_LLM=nim:nvidia/nemotron-3-ultra-550b-a55b: dùng NVIDIA NIM, khóa NVIDIA_API_KEY (và _2) đặt trong .env.
- CARE_LLM=Qwen/Qwen2.5-1.5B-Instruct: LLM cục bộ (cần transformers).
- CARE_STRATEGY (st1/st2/st3), CARE_ADAPT (m1/m2/m3), CARE_K (số ứng viên).

Nếu LLM không tải được, backend tự quay về recommender thuần và ghi chú vào câu trả lời; /api/v1/health hiển thị llm_error.

## API chính (tiền tố /api/v1; xem thêm /docs)

- POST /auth/register, POST /auth/login, GET /auth/me
- GET/POST /conversations, GET/DELETE /conversations/{id}, POST /conversations/{id}/messages, POST /conversations/{id}/feedback
- GET /jobs, GET /jobs/filters, GET /jobs/{idx}; GET /saved, PUT/DELETE /saved/{idx}
- Quản trị: GET /admin/stats, GET /admin/users, PATCH /admin/users/{id}, GET /admin/jobs, PATCH /admin/jobs/{idx}

## Giới hạn hiện tại

- Token JWT lưu ở localStorage (đơn giản, nhưng nhạy với XSS); chưa có refresh token hay đăng xuất phía máy chủ.
- Giới hạn đăng nhập sai nằm trong bộ nhớ một tiến trình; nếu chạy nhiều worker cần chuyển sang Redis.
- Chưa có giới hạn tốc độ cho API gợi ý; với NIM bị giới hạn 40 yêu cầu mỗi phút của tài khoản.
- Chưa có kiểm thử giao diện tự động trong repo (đã kiểm tra tay bằng Playwright).
