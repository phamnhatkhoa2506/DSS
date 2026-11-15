# CARE-Jobs evaluation

LLM: `nim:nvidia/nemotron-3-ultra-550b-a55b` on a fixed subset of 300 test dialogues; recommender-only/popularity/TF-IDF are also reported on the full test split. Data is synthetic (see README), so absolute numbers are not comparable to the paper's ReDial/INSPIRED results.

| Config | n | HIT@5 | MRR@5 | NDCG@5 | HIT@10 | MRR@10 | NDCG@10 | OOD ratio | Viol@5 | Cand. recall | p(NDCG@10) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| popularity[test_full] | 800 | 0.177 | 0.104 | 0.122 | 0.245 | 0.113 | 0.144 | 0.00 | 0.158 | - | - |
| tfidf[test_full] | 800 | 0.052 | 0.025 | 0.032 | 0.086 | 0.030 | 0.043 | 0.00 | 0.246 | - | - |
| recommender[test_full] | 800 | 0.431 | 0.328 | 0.354 | 0.537 | 0.342 | 0.388 | 0.00 | 0.110 | - | - |
| popularity[subset] | 300 | 0.190 | 0.128 | 0.144 | 0.247 | 0.135 | 0.161 | 0.00 | 0.158 | - | - |
| tfidf[subset] | 300 | 0.060 | 0.029 | 0.036 | 0.093 | 0.033 | 0.047 | 0.00 | 0.237 | - | - |
| recommender[subset] | 300 | 0.440 | 0.332 | 0.359 | 0.523 | 0.344 | 0.386 | 0.00 | 0.110 | - | - |
| care_st2_m2 | 300 | 0.437 | 0.284 | 0.321 | 0.543 | 0.297 | 0.355 | 0.00 | 0.015 | 0.737 | 0.921 |
| care_st3_m2 | 300 | 0.433 | 0.283 | 0.320 | 0.527 | 0.295 | 0.350 | 0.00 | 0.013 | 0.737 | 0.947 |

p(NDCG@10): one-sided paired-bootstrap p-value that the config beats the recommender on the same dialogues. Viol@5: share of top-5 jobs that break a constraint the user stated ("không muốn ..."), over dialogues that contain one.