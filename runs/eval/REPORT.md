# CARE-Jobs evaluation

LLM: `Qwen/Qwen2.5-7B-Instruct:4bit` on a fixed subset of 80 test dialogues; recommender-only/popularity/TF-IDF are also reported on the full test split. Data is synthetic (see README), so absolute numbers are not comparable to the paper's ReDial/INSPIRED results.

| Config | n | HIT@5 | MRR@5 | NDCG@5 | HIT@10 | MRR@10 | NDCG@10 | OOD ratio | Viol@5 | Cand. recall | p(NDCG@10) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| popularity[test_full] | 80 | 0.163 | 0.100 | 0.115 | 0.188 | 0.103 | 0.123 | 0.00 | 0.162 | - | - |
| tfidf[test_full] | 80 | 0.037 | 0.018 | 0.023 | 0.062 | 0.021 | 0.031 | 0.00 | 0.295 | - | - |
| recommender[test_full] | 80 | 0.362 | 0.257 | 0.283 | 0.475 | 0.271 | 0.319 | 0.00 | 0.133 | - | - |
| popularity[subset] | 80 | 0.163 | 0.100 | 0.115 | 0.188 | 0.103 | 0.123 | 0.00 | 0.162 | - | - |
| tfidf[subset] | 80 | 0.037 | 0.018 | 0.023 | 0.062 | 0.021 | 0.031 | 0.00 | 0.295 | - | - |
| recommender[subset] | 80 | 0.362 | 0.257 | 0.283 | 0.475 | 0.271 | 0.319 | 0.00 | 0.133 | - | - |
| zero_shot | 80 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.77 | 0.058 | - | 1.000 |
| care_st1_m2 | 80 | 0.200 | 0.152 | 0.164 | 0.212 | 0.154 | 0.168 | 0.47 | 0.040 | 0.362 | 1.000 |
| care_st2_m2 | 80 | 0.338 | 0.208 | 0.240 | 0.475 | 0.227 | 0.285 | 0.00 | 0.048 | 0.700 | 0.825 |
| care_st3_m2 | 80 | 0.362 | 0.220 | 0.256 | 0.463 | 0.234 | 0.288 | 0.00 | 0.057 | 0.700 | 0.797 |
| care_st3_m1 | 80 | 0.350 | 0.204 | 0.241 | 0.438 | 0.216 | 0.269 | 0.00 | 0.057 | 0.700 | 0.896 |
| care_st3_m3 | 80 | 0.350 | 0.211 | 0.245 | 0.375 | 0.214 | 0.253 | 0.00 | 0.038 | 0.700 | 0.959 |
| care_st3_m2_k10 | 80 | 0.350 | 0.221 | 0.253 | 0.475 | 0.237 | 0.293 | 0.00 | 0.057 | 0.475 | 0.866 |
| care_st3_m2_k20 | 80 | 0.362 | 0.231 | 0.264 | 0.463 | 0.245 | 0.297 | 0.00 | 0.048 | 0.637 | 0.734 |
| care_st3_m2_k50 | 80 | 0.300 | 0.191 | 0.219 | 0.362 | 0.200 | 0.239 | 0.00 | 0.076 | 0.825 | 0.978 |

p(NDCG@10): one-sided paired-bootstrap p-value that the config beats the recommender on the same dialogues. Viol@5: share of top-5 jobs that break a constraint the user stated ("không muốn ..."), over dialogues that contain one.