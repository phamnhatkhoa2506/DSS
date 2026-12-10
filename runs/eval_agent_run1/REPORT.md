# Đánh giá chế độ agent (Bước 3)

LLM `nim:nvidia/nemotron-3-ultra-550b-a55b`; câu trả lời LLM tắt (không đổi thứ hạng).

## A. Bộ ràng buộc (200 tình huống, 8 nhóm)

| Hệ thống | P@5 (có đáp án) | nP@5 | Viol@5 | Tỉ lệ dự phòng | Độ trễ (s) |
|---|---|---|---|---|---|
| recommender | 0.424 | 0.435 | 0.157 | 0.000 | 2.029 |
| care | 0.490 | 0.501 | 0.111 | 0.000 | 2.190 |
| agent_rules | 0.440 | 0.450 | 0.140 | 0.895 | 2.452 |
| agent | 0.890 | 0.934 | 0.001 | 0.195 | 61.125 |

nP@5 = số tin đúng trong top-5 / min(5, số tin đúng có trong danh mục). Viol@5 = tỉ lệ tin vi phạm điều người dùng nói rõ không muốn hoặc chắc chắn dưới mức lương.

### Theo nhóm (nP@5; nhóm infeasible: Near@5 / Options@5)

| Nhóm | recommender | care | agent_rules | agent |
|---|---|---|---|---|
| basic | 0.600 | 0.688 | 0.616 | 1.000 |
| salary | 0.616 (viol 0.128) | 0.648 (viol 0.080) | 0.736 | 0.960 |
| avoid_skill | 0.160 (viol 0.656) | 0.320 (viol 0.456) | 0.144 (viol 0.656) | 0.912 (viol 0.008) |
| avoid_attr | 0.168 (viol 0.472) | 0.288 (viol 0.352) | 0.176 (viol 0.464) | 0.960 |
| change | 0.680 | 0.728 | 0.680 | 1.000 |
| multi | 0.728 | 0.734 | 0.710 | 0.870 |
| company | 0.090 | 0.103 | 0.090 | 0.839 |
| infeasible | 0.680 / 1.280 | 0.736 / 1.440 | 0.728 / 1.680 | 0.928 / 2.880 |

### Hiểu yêu cầu (truy vấn agent đúng từng mục của đặc tả)

| Hệ thống | all | avoid | company | exp | loc | role | salary |
|---|---|---|---|---|---|---|---|
| agent_rules | 0.340 | 0.810 | 0.875 | 0.965 | 0.840 | 0.585 | 1.000 |
| agent | 0.855 | 0.935 | 1.000 | 0.965 | 0.970 | 0.955 | 1.000 |

### Kiểm định (bootstrap ghép cặp một phía, p nhỏ = vế trái tốt hơn)

- agent>care: nP@5 p=0.000, Viol@5(lower) p=0.000, Near@5 p=0.000
- agent>recommender: nP@5 p=0.000, Viol@5(lower) p=0.000, Near@5 p=0.000
- agent>agent_rules: nP@5 p=0.000, Viol@5(lower) p=0.000, Near@5 p=0.000

## B. 300 hội thoại LLM cũ (tin đích ẩn)

| Hệ thống | HIT@5 | HIT@10 | NDCG@10 | MRR@10 | Viol@5 |
|---|---|---|---|---|---|
| recommender | 0.500 | 0.607 | 0.432 | 0.378 | 0.025 |
| care | 0.473 | 0.610 | 0.402 | 0.338 | 0.013 |
| agent_rules | 0.497 | 0.593 | 0.434 | 0.384 | 0.028 |
| agent | 0.490 | 0.610 | 0.414 | 0.353 | 0.000 |

- agent>care: HIT@10 p=0.526, NDCG@10 p=0.242
- care>agent: HIT@10 p=0.530, NDCG@10 p=0.758
- agent>recommender: HIT@10 p=0.466, NDCG@10 p=0.851
- recommender>agent: HIT@10 p=0.588, NDCG@10 p=0.149
- care>recommender: HIT@10 p=0.457, NDCG@10 p=0.995
- recommender>care: HIT@10 p=0.628, NDCG@10 p=0.005
