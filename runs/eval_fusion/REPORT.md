# Hybrid ranking: recommender + CARE fusion + negative-constraint filter

LLM `nim:nvidia/nemotron-3-ultra-550b-a55b`; test = the same 300 LLM dialogues as runs/eval_nim2; fusion weights chosen on 200 other LLM dialogues: st2: w_rec=0.75, c=5, st3: w_rec=1.5, c=5

| Config | HIT@5 | HIT@10 | NDCG@10 | MRR@10 | Viol@5 | pop@5 | p(NDCG@10) | p(HIT@10) |
|---|---|---|---|---|---|---|---|---|
| recommender | 0.440 | 0.523 | 0.386 | 0.344 | 0.110 | 60.2 | - | - |
| recommender+neg | 0.440 | 0.530 | 0.389 | 0.345 | 0.005 | 59.0 | 0.267 | 0.222 |
| care_st2_m2 | 0.437 | 0.543 | 0.355 | 0.297 | 0.015 | 34.3 | 0.921 | 0.281 |
| care_st2+neg | 0.437 | 0.543 | 0.355 | 0.297 | 0.000 | 34.2 | 0.921 | 0.281 |
| fused_st2 | 0.497 | 0.583 | 0.410 | 0.355 | 0.055 | 53.0 | 0.051 | 0.002 |
| fused_st2+neg | 0.500 | 0.580 | 0.409 | 0.355 | 0.000 | 52.2 | 0.060 | 0.003 |
| care_st3_m2 | 0.433 | 0.527 | 0.350 | 0.295 | 0.013 | 32.9 | 0.947 | 0.485 |
| care_st3+neg | 0.437 | 0.530 | 0.352 | 0.296 | 0.000 | 32.9 | 0.938 | 0.448 |
| fused_st3 | 0.490 | 0.600 | 0.410 | 0.351 | 0.050 | 52.9 | 0.029 | 0.001 |
| fused_st3+neg | 0.490 | 0.597 | 0.409 | 0.351 | 0.000 | 52.0 | 0.044 | 0.001 |

p: one-sided paired bootstrap that the config beats the recommender on the same dialogues.

## Recommender + filter on all LLM dialogues (no LLM needed)

| Config | n | HIT@5 | HIT@10 | NDCG@10 | MRR@10 | Viol@5 | p(NDCG@10) |
|---|---|---|---|---|---|---|---|
| recommender[all] | 800 | 0.431 | 0.537 | 0.388 | 0.342 | 0.110 | - |
| recommender+neg[all] | 800 | 0.434 | 0.545 | 0.392 | 0.345 | 0.006 | 0.033 |

## Negative-constraint detector vs the scenario's hidden constraint

| Set | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| val | 45 | 1 | 9 | 0.978 | 0.833 |
| test | 74 | 1 | 6 | 0.987 | 0.925 |
| all | 206 | 4 | 21 | 0.981 | 0.907 |
