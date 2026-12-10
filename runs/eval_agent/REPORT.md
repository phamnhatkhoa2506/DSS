# Đánh giá chế độ agent (Bước 3)

LLM `nim:nvidia/nemotron-3-ultra-550b-a55b`; câu trả lời LLM tắt (không đổi thứ hạng).

## A. Bộ ràng buộc (200 tình huống, 8 nhóm)

| Hệ thống | P@5 (có đáp án) | nP@5 | Viol@5 | Tỉ lệ dự phòng | Độ trễ (s) |
|---|---|---|---|---|---|
| recommender | 0.414 | 0.423 | 0.157 | 0.000 | 1.325 |
| care | 0.493 | 0.503 | 0.111 | 0.000 | 2.782 |
| agent_rules | 0.432 | 0.441 | 0.140 | 0.900 | 0.583 |
| agent | 0.919 | 0.960 | 0.000 | 0.160 | 7.920 |

nP@5 = số tin đúng trong top-5 / min(5, số tin đúng có trong danh mục). Viol@5 = tỉ lệ tin vi phạm điều người dùng nói rõ không muốn hoặc chắc chắn dưới mức lương.

### Theo nhóm (nP@5; nhóm infeasible: Near@5 / Options@5)

| Nhóm | recommender | care | agent_rules | agent |
|---|---|---|---|---|
| basic | 0.600 | 0.688 | 0.616 | 1.000 |
| salary | 0.616 (viol 0.128) | 0.648 (viol 0.080) | 0.736 | 0.960 |
| avoid_skill | 0.160 (viol 0.656) | 0.320 (viol 0.456) | 0.144 (viol 0.656) | 0.960 |
| avoid_attr | 0.168 (viol 0.472) | 0.288 (viol 0.352) | 0.176 (viol 0.464) | 0.960 |
| change | 0.680 | 0.728 | 0.680 | 1.000 |
| multi | 0.648 | 0.744 | 0.648 | 1.000 |
| company | 0.090 | 0.103 | 0.090 | 0.839 |
| infeasible | 0.680 / 1.280 | 0.736 / 1.440 | 0.728 / 1.680 | 0.928 / 2.880 |

### Hiểu yêu cầu (truy vấn agent đúng từng mục của đặc tả)

| Hệ thống | all | avoid | company | exp | loc | role | salary |
|---|---|---|---|---|---|---|---|
| agent_rules | 0.335 | 0.810 | 0.875 | 0.970 | 0.865 | 0.545 | 1.000 |
| agent | 0.900 | 0.945 | 1.000 | 0.970 | 1.000 | 0.985 | 1.000 |

### Kiểm định (bootstrap ghép cặp một phía, p nhỏ = vế trái tốt hơn)

- agent>care: nP@5 p=0.000, Viol@5(lower) p=0.000, Near@5 p=0.000
- agent>recommender: nP@5 p=0.000, Viol@5(lower) p=0.000, Near@5 p=0.000
- agent>agent_rules: nP@5 p=0.000, Viol@5(lower) p=0.000, Near@5 p=0.000

## B. 300 hội thoại LLM cũ (tin đích ẩn)

| Hệ thống | HIT@5 | HIT@10 | NDCG@10 | MRR@10 | Viol@5 |
|---|---|---|---|---|---|
| recommender | 0.500 | 0.607 | 0.432 | 0.378 | 0.025 |
| care | 0.470 | 0.610 | 0.401 | 0.337 | 0.013 |
| agent_rules | 0.497 | 0.593 | 0.434 | 0.384 | 0.028 |
| agent | 0.490 | 0.613 | 0.415 | 0.353 | 0.000 |

- agent>care: HIT@10 p=0.469, NDCG@10 p=0.208
- care>agent: HIT@10 p=0.586, NDCG@10 p=0.791
- agent>recommender: HIT@10 p=0.413, NDCG@10 p=0.831
- recommender>agent: HIT@10 p=0.635, NDCG@10 p=0.170
- care>recommender: HIT@10 p=0.457, NDCG@10 p=0.997
- recommender>care: HIT@10 p=0.628, NDCG@10 p=0.004
