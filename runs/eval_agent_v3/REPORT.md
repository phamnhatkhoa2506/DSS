# Đánh giá chế độ agent (Bước 3)

LLM `nim:nvidia/nemotron-3-ultra-550b-a55b`; câu trả lời LLM tắt (không đổi thứ hạng).

## A. Bộ ràng buộc (200 tình huống, 8 nhóm)

| Hệ thống | P@5 (có đáp án) | nP@5 | Viol@5 | LLM lỗi → dự phòng | Có nới điều kiện | Được đối chiếu sửa |
|---|---|---|---|---|---|---|
| recommender | 0.414 | 0.423 | 0.157 | - | 0.000 | - |
| care | 0.493 | 0.503 | 0.111 | - | 0.000 | - |
| agent_rules | 0.432 | 0.441 | 0.140 | - | 0.100 | - |
| agent | 0.941 | 0.991 | 0.000 | 0.000 | 0.125 | 0.005 |

nP@5 = số tin đúng trong top-5 / min(5, số tin đúng có trong danh mục). Viol@5 = tỉ lệ tin vi phạm điều người dùng nói rõ không muốn hoặc chắc chắn dưới mức lương. "LLM lỗi → dự phòng": LLM lỗi/quá giờ nên agent dùng đường dự phòng (chỉ tính cho agent có LLM). "Có nới điều kiện": top-5 có tin thuộc phương án nới (không đủ tin khớp mọi điều kiện). "Được đối chiếu sửa": truy vấn LLM được sửa khi đối chiếu với lời người dùng. Độ trễ đo riêng (scripts/measure_latency.py) vì ở đây có cache và hàng đợi.

### Theo nhóm (nP@5; nhóm infeasible: Near@5 / Options@5)

| Nhóm | recommender | care | agent_rules | agent |
|---|---|---|---|---|
| basic | 0.600 | 0.688 | 0.616 | 1.000 |
| salary | 0.616 (viol 0.128) | 0.648 (viol 0.080) | 0.736 | 1.000 |
| avoid_skill | 0.160 (viol 0.656) | 0.320 (viol 0.456) | 0.144 (viol 0.656) | 0.960 |
| avoid_attr | 0.168 (viol 0.472) | 0.288 (viol 0.352) | 0.176 (viol 0.464) | 1.000 |
| change | 0.680 | 0.728 | 0.680 | 1.000 |
| multi | 0.648 | 0.744 | 0.648 | 1.000 |
| company | 0.090 | 0.103 | 0.090 | 0.974 |
| infeasible | 0.680 / 1.280 | 0.736 / 1.440 | 0.728 / 1.680 | 0.952 / 3.000 |

### Hiểu yêu cầu (truy vấn agent đúng từng mục của đặc tả)

| Hệ thống | all | avoid | company | exp | loc | role | salary |
|---|---|---|---|---|---|---|---|
| agent_rules | 0.335 | 0.810 | 0.875 | 0.970 | 0.865 | 0.545 | 1.000 |
| agent | 0.990 | 0.995 | 1.000 | 1.000 | 1.000 | 0.990 | 1.000 |

### Kiểm định (bootstrap ghép cặp một phía, p nhỏ = vế trái tốt hơn)

- agent>care: nP@5 p < 0.001, Viol@5(lower) p < 0.001, Near@5 p < 0.001
- agent>recommender: nP@5 p < 0.001, Viol@5(lower) p < 0.001, Near@5 p < 0.001
- agent>agent_rules: nP@5 p < 0.001, Viol@5(lower) p < 0.001, Near@5 p < 0.001

## B. 300 hội thoại LLM cũ (tin đích ẩn)

| Hệ thống | HIT@5 | HIT@10 | NDCG@10 | MRR@10 | Viol@5 |
|---|---|---|---|---|---|
| recommender | 0.500 | 0.607 | 0.432 | 0.378 | 0.025 |
| care | 0.470 | 0.610 | 0.401 | 0.337 | 0.013 |
| agent_rules | 0.497 | 0.593 | 0.434 | 0.384 | 0.028 |
| agent | 0.513 | 0.627 | 0.426 | 0.364 | 0.000 |

- agent>care: HIT@10 p 0.243, NDCG@10 p 0.041
- care>agent: HIT@10 p 0.810, NDCG@10 p 0.960
- agent>recommender: HIT@10 p 0.217, NDCG@10 p 0.631
- recommender>agent: HIT@10 p 0.824, NDCG@10 p 0.368
- care>recommender: HIT@10 p 0.457, NDCG@10 p 0.997
- recommender>care: HIT@10 p 0.628, NDCG@10 p 0.004
