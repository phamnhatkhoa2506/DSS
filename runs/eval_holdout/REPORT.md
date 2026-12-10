# Đánh giá chế độ agent (Bước 3)

LLM `nim:nvidia/nemotron-3-ultra-550b-a55b`; câu trả lời LLM tắt (không đổi thứ hạng).

## A. Bộ ràng buộc (80 tình huống, 8 nhóm)

| Hệ thống | P@5 (có đáp án) | nP@5 | Viol@5 | LLM lỗi → dự phòng | Có nới điều kiện | Được đối chiếu sửa |
|---|---|---|---|---|---|---|
| recommender | 0.169 | 0.180 | 0.123 | - | 0.000 | - |
| care | 0.237 | 0.271 | 0.110 | - | 0.000 | - |
| agent_rules | 0.154 | 0.166 | 0.133 | - | 0.100 | - |
| agent | 0.946 | 1.000 | 0.000 | 0.000 | 0.125 | 0.025 |

nP@5 = số tin đúng trong top-5 / min(5, số tin đúng có trong danh mục). Viol@5 = tỉ lệ tin vi phạm điều người dùng nói rõ không muốn hoặc chắc chắn dưới mức lương. "LLM lỗi → dự phòng": LLM lỗi/quá giờ nên agent dùng đường dự phòng (chỉ tính cho agent có LLM). "Có nới điều kiện": top-5 có tin thuộc phương án nới (không đủ tin khớp mọi điều kiện). "Được đối chiếu sửa": truy vấn LLM được sửa khi đối chiếu với lời người dùng. Độ trễ đo riêng (scripts/measure_latency.py) vì ở đây có cache và hàng đợi.

### Theo nhóm (nP@5; nhóm infeasible: Near@5 / Options@5)

| Nhóm | recommender | care | agent_rules | agent |
|---|---|---|---|---|
| basic | 0.180 | 0.260 | 0.140 | 1.000 |
| salary | 0.200 (viol 0.060) | 0.200 (viol 0.040) | 0.220 | 1.000 |
| avoid_skill | 0.100 (viol 0.620) | 0.160 (viol 0.540) | 0.120 (viol 0.580) | 1.000 |
| avoid_attr | 0.360 (viol 0.300) | 0.520 (viol 0.300) | 0.280 (viol 0.480) | 1.000 |
| change | 0.060 | 0.120 | 0.060 | 1.000 |
| multi | 0.260 | 0.340 | 0.240 | 1.000 |
| company | 0.100 | 0.300 | 0.100 | 1.000 |
| infeasible | 0.400 / 1.100 | 0.540 / 1.300 | 0.420 / 1.300 | 0.920 / 2.900 |

### Hiểu yêu cầu (truy vấn agent đúng từng mục của đặc tả)

| Hệ thống | all | avoid | company | exp | loc | role | salary |
|---|---|---|---|---|---|---|---|
| agent_rules | 0.050 | 0.800 | 0.875 | 0.838 | 0.688 | 0.325 | 0.975 |
| agent | 0.988 | 1.000 | 1.000 | 1.000 | 0.988 | 1.000 | 1.000 |

### Kiểm định (bootstrap ghép cặp một phía, p nhỏ = vế trái tốt hơn)

- agent>care: nP@5 p < 0.001, Viol@5(lower) p < 0.001, Near@5 p < 0.001
- agent>recommender: nP@5 p < 0.001, Viol@5(lower) p < 0.001, Near@5 p < 0.001
- agent>agent_rules: nP@5 p < 0.001, Viol@5(lower) p < 0.001, Near@5 p < 0.001
