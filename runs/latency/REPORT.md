# Độ trễ một lượt gợi ý (một người dùng, không cache)

LLM `nim:nvidia/nemotron-3-ultra-550b-a55b`; 2 tình huống/nhóm từ `constraint_bench.jsonl`; câu trả lời LLM bật; timeout đọc yêu cầu 20s, xếp lại 30s, viết câu trả lời 20s.

| Chế độ | Trung vị (s) | p90 (s) | Trung bình (s) | Lớn nhất (s) | LLM quá giờ ảnh hưởng thứ hạng | Câu trả lời quá giờ (dùng câu mẫu) | Chuyển sang recommender |
|---|---|---|---|---|---|---|---|
| recommender | 0.5 | 0.7 | 0.5 | 1.4 | 0% | 0% | 0% |
| care | 17.3 | 24.2 | 16.0 | 26.3 | 0% | 12% | 12% |
| agent | 25.1 | 30.4 | 25.7 | 45.7 | 0% | 19% | 0% |
