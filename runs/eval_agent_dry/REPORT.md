# Đánh giá chế độ agent (Bước 3)

LLM `none`; câu trả lời LLM tắt (không đổi thứ hạng).

## A. Bộ ràng buộc (200 tình huống, 8 nhóm)

| Hệ thống | P@5 (có đáp án) | nP@5 | Viol@5 | Tỉ lệ dự phòng | Độ trễ (s) |
|---|---|---|---|---|---|
| recommender | 0.424 | 0.435 | 0.157 | 0.000 | 0.525 |
| agent_rules | 0.440 | 0.450 | 0.140 | 0.895 | 0.298 |

nP@5 = số tin đúng trong top-5 / min(5, số tin đúng có trong danh mục). Viol@5 = tỉ lệ tin vi phạm điều người dùng nói rõ không muốn hoặc chắc chắn dưới mức lương.

### Theo nhóm (nP@5; nhóm infeasible: Near@5 / Options@5)

| Nhóm | recommender | agent_rules |
|---|---|---|
| basic | 0.600 | 0.616 |
| salary | 0.616 (viol 0.128) | 0.736 |
| avoid_skill | 0.160 (viol 0.656) | 0.144 (viol 0.656) |
| avoid_attr | 0.168 (viol 0.472) | 0.176 (viol 0.464) |
| change | 0.680 | 0.680 |
| multi | 0.728 | 0.710 |
| company | 0.090 | 0.090 |
| infeasible | 0.680 / 1.280 | 0.728 / 1.680 |

### Hiểu yêu cầu (truy vấn agent đúng từng mục của đặc tả)

| Hệ thống | all | avoid | company | exp | loc | role | salary |
|---|---|---|---|---|---|---|---|
| agent_rules | 0.340 | 0.810 | 0.875 | 0.965 | 0.840 | 0.585 | 1.000 |

### Kiểm định (bootstrap ghép cặp một phía, p nhỏ = vế trái tốt hơn)


## B. 300 hội thoại LLM cũ (tin đích ẩn)

| Hệ thống | HIT@5 | HIT@10 | NDCG@10 | MRR@10 | Viol@5 |
|---|---|---|---|---|---|
| recommender | 0.500 | 0.607 | 0.432 | 0.378 | 0.025 |
| agent_rules | 0.497 | 0.593 | 0.434 | 0.384 | 0.028 |

