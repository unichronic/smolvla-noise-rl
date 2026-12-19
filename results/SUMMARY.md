# Results

Updated 2026-12-19 20:11 UTC. Suite: LIBERO-Object, fixed evaluation seeds.

| Policy | Success rate |
|---|---|
| Released SmolVLA LIBERO model | 77.5% (95% CI 71.2–82.7%) |
| Few-demo SFT (before RL) | 62.5% (95% CI 55.6–68.9%) |
| Few-demo SFT + noise-steering RL (200 rounds) | not run yet |
| Few-demo SFT + noise-steering RL (more rounds, if GPU time was left) | not run yet |

## Pipeline log

- 2026-12-18 21:59 UTC: Started eval_sft segment 0 on Kaggle (unichron/vla-rl-r2-eval-sft-s0, up to 3.6 h).
- 2026-12-19 05:39 UTC: Finished eval_sft: {"success_rate": 0.625, "ci95": [0.5561417515728713, 0.6891467469475485]}
- 2026-12-19 05:39 UTC: Started dsrl segment 0 on Kaggle (unichron/vla-rl-r2-dsrl-s0, up to 11.0 h).
- 2026-12-19 11:50 UTC: dsrl segment 0 ended at {"iteration": 0, "target_iterations": 400, "last_eval": null}; continuing.
- 2026-12-19 11:50 UTC: Started dsrl segment 1 on Kaggle (unichron/vla-rl-r2-dsrl-s1, up to 11.0 h).
- 2026-12-19 12:43 UTC: dsrl segment 1 failed (resume requested but no checkpoint.pt in the previous segment); retrying once.
- 2026-12-19 12:43 UTC: Started dsrl segment 1 on Kaggle (unichron/vla-rl-r2-dsrl-s1-t1, up to 11.0 h).
- 2026-12-19 13:08 UTC: dsrl segment 1 failed (resume requested but no checkpoint.pt in the previous segment); the code changed since it started, so retrying with the new code.
- 2026-12-19 13:08 UTC: Started dsrl segment 1 on Kaggle (unichron/vla-rl-r2-dsrl-s1-t2, up to 11.0 h).
- 2026-12-19 16:54 UTC: dsrl segment 1 ended at {"iteration": 6, "target_iterations": 400, "last_eval": null}; continuing.
- 2026-12-19 16:54 UTC: Started dsrl segment 2 on Kaggle (unichron/vla-rl-r2-dsrl-s2, up to 11.0 h).
- 2026-12-19 18:03 UTC: dsrl segment 2 ended at {"iteration": 12, "target_iterations": 400, "last_eval": null}; continuing.
- 2026-12-19 18:03 UTC: Started dsrl segment 3 on Kaggle (unichron/vla-rl-r2-dsrl-s3, up to 11.0 h).
- 2026-12-19 20:11 UTC: dsrl segment 3 ended at {"iteration": 18, "target_iterations": 400, "last_eval": null}; continuing.
- 2026-12-19 20:11 UTC: Started dsrl segment 4 on Kaggle (unichron/vla-rl-r2-dsrl-s4, up to 11.0 h).
