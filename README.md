# Sức khỏe học đường — Rust RAG

Prototype full-stack theo hướng kiến trúc Enterprise RAG trong ảnh, triển khai backend bằng Rust: Axum API, OpenAI-compatible chat/embeddings, Milvus vector database, JWT RBAC (admin/student), chunk overlap, truy hồi semantic, câu trả lời giới hạn theo nguồn và giao diện web tiếng Việt. Không gửi tài liệu nào ngoài dữ liệu đầu vào và các API AI đã cấu hình.

## Chạy với Docker

1. Cài Docker Desktop và tạo `.env` từ `.env.example`.
2. Thay `JWT_SECRET`, hai mật khẩu demo và `OPENAI_API_KEY` bằng giá trị riêng.
3. Chạy `docker compose up --build` tại thư mục này.
4. Mở `http://localhost:8080` (health: `/health`).

Tài khoản demo lấy từ `.env`: `student` hỏi đáp; `admin` hỏi đáp và nạp tài liệu. Nạp tài liệu qua giao diện admin hoặc `POST /api/v1/documents` JSON `{ "source": "guide.txt", "text": "..." }`. Hỏi đáp qua `POST /api/v1/chat` JSON `{ "question": "..." }`, với `Authorization: Bearer <token>`.

## API

- `POST /api/v1/login` — trả JWT có hạn 8 giờ.
- `POST /api/v1/documents` — chỉ admin; chia đoạn 1.400 ký tự, chồng lấp 180, tạo embedding, ghi Milvus theo lô.
- `POST /api/v1/chat` — admin/student; vector search top-k, gọi chat completion, trả citations gồm source và similarity distance.
- `POST /api/v1/evaluate` — chỉ admin; chấm bộ câu hỏi chuẩn với bốn chỉ số RAG bằng LLM-as-judge (định hướng Ragas), cần chuyên gia rà soát. Body gồm `question`, `answer`, `reference`, `contexts` (1–10 đoạn).
- `GET /health` — health check.

## Đánh giá và giới hạn

RAG pipeline, truy hồi nguồn, rate limit theo tiến trình và endpoint LLM-as-judge đã có. Bộ đánh giá chưa phải thư viện Ragas và chưa có benchmark dataset dựng sẵn; cũng chưa có reranker, streaming WebSocket, quản trị người dùng qua DB, hay trích xuất PDF/DOCX; dữ liệu admin nhập ở dạng văn bản. Các nội dung này là bước tiếp theo để đạt độ hoàn thiện như mô tả CV trong ảnh. Hãy đánh giá faithfulness/citation recall trên bộ câu hỏi chuyên gia trước khi dùng thực tế. Đây là công cụ giáo dục sức khỏe, không chẩn đoán hoặc hướng dẫn điều trị.

## Triển khai production

Không dùng mật khẩu mẫu. Cấu hình HTTPS/reverse proxy, CORS theo domain, quản lý secrets an toàn, backup Milvus, xác thực người dùng bền vững, rate limit phân tán, audit log, lọc dữ liệu nhạy cảm, phê duyệt chuyên môn và quy trình đánh giá red-team trước khi mở truy cập công khai.



## Deploy trên Vercel

Vercel không chạy `docker-compose.yml`; Dockerfile chỉ triển khai API container. Milvus phải chạy ở dịch vụ bên ngoài (ví dụ Zilliz Cloud), vì hostname `milvus` chỉ dùng trong mạng Docker Compose local. Trong Vercel Project Settings → Environment Variables, cấu hình `OPENAI_API_KEY`, `JWT_SECRET` (32+ ký tự), `ADMIN_USER`, `ADMIN_PASSWORD`, `STUDENT_USER`, `STUDENT_PASSWORD`, `MILVUS_URL` (HTTPS endpoint public của Milvus/Zilliz) và `MILVUS_TOKEN` (token truy cập). Không đặt `MILVUS_URL=http://milvus:19530` trên Vercel. Backend nhận cổng từ `PORT` (mặc định 80); không đặt `BIND_ADDR` ở Vercel. Sau khi thêm biến, redeploy project.
