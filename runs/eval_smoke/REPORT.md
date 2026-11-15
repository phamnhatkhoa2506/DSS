# CARE-Jobs evaluation

LLM: `mock` on a fixed subset of 300 test dialogues; recommender-only/popularity/TF-IDF are also reported on the full test split. Data is synthetic (see README), so absolute numbers are not comparable to the paper's ReDial/INSPIRED results.

| Config | n | HIT@5 | MRR@5 | NDCG@5 | HIT@10 | MRR@10 | NDCG@10 | OOD ratio | Viol@5 | Cand. recall | p(NDCG@10) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| popularity[test_full] | 800 | 0.177 | 0.104 | 0.122 | 0.245 | 0.113 | 0.144 | 0.00 | 0.158 | - | - |
| tfidf[test_full] | 800 | 0.052 | 0.025 | 0.032 | 0.086 | 0.030 | 0.043 | 0.00 | 0.246 | - | - |
| recommender[test_full] | 800 | 0.431 | 0.328 | 0.354 | 0.537 | 0.342 | 0.388 | 0.00 | 0.110 | - | - |
| popularity[subset] | 300 | 0.190 | 0.128 | 0.144 | 0.247 | 0.135 | 0.161 | 0.00 | 0.158 | - | - |
| tfidf[subset] | 300 | 0.060 | 0.029 | 0.036 | 0.093 | 0.033 | 0.047 | 0.00 | 0.237 | - | - |
| recommender[subset] | 300 | 0.440 | 0.332 | 0.359 | 0.523 | 0.344 | 0.386 | 0.00 | 0.110 | - | - |
| care_st2_m2 | 300 | 0.440 | 0.332 | 0.359 | 0.523 | 0.344 | 0.386 | 0.00 | 0.110 | 0.737 | 1.000 |
| care_st3_m2 | 300 | 0.440 | 0.332 | 0.359 | 0.523 | 0.344 | 0.386 | 0.00 | 0.110 | 0.737 | 1.000 |

p(NDCG@10): one-sided paired-bootstrap p-value that the config beats the recommender on the same dialogues. Viol@5: share of top-5 jobs that break a constraint the user stated ("không muốn ..."), over dialogues that contain one.