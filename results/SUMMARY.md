# Results

Updated 2026-12-19 12:43 UTC. Suite: LIBERO-Object, fixed evaluation seeds.

| Policy | Success rate |
|---|---|
| Released SmolVLA LIBERO model | 77.5% (95% CI 71.2–82.7%) |
| Few-demo SFT (before RL) | 62.5% (95% CI 55.6–68.9%) |
| Few-demo SFT + noise-steering RL | not run yet |

## Pipeline log

- 2026-12-17 17:25 UTC: sft failed: lerobot-train exited 1:
Traceback (most recent call last):
  File "/usr/local/lib/python3.13/dist-packages/draccus/parsers/decoding.py", line 177, in decode_dataclass
    instance = origin(**init_args)
  File "<string>", line 11, in __init__
  File "/usr/local/lib/python3.13/dist-packages/lerobot/configs/accelerator.py", line 369, in __post_init__
    raise ValueError(
        f"mixed_precision must be one of 'no', 'fp16', 'bf16', got {self.mixed_precision!r}."
    )
ValueError: mixed_precision must be one of 'no', 'fp16', 'bf16', got 'False'.

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "<frozen runpy>", line 203, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/usr/local/lib/python3.13/dist-packages/lerobot/scripts/lerobot_train.py", line 1070, in <module>
    main()
    ~~~~^^
  File "/usr/local/lib/python3.13/dist-packages/lerobot/scripts/lerobot_train.py", line 1066, in main
    train()
    ~~~~~^^
  File "/usr/local/lib/python3.13/dist-packages/lerobot/configs/parser.py", line 465, in wrapper_inner
    cfg = draccus.parse(
        config_class=argtype,
        config_path=config_path_cli or config_path,
        args=cli_args,
    )
  File "/usr/local/lib/python3.13/dist-packages/draccus/argparsing.py", line 220, in parse
    return parser.parse_args(args)
           ~~~~~~~~~~~~~~~~~^^^^^^
  File "/usr/local/lib/python3.13/dist-packages/draccus/argparsing.py", line 108, in 
- 2026-12-17 17:27 UTC: Resumed.
- 2026-12-17 17:28 UTC: Started sft segment 0 on Kaggle (unichron/vla-rl-r2-sft-s0-t4, up to 11.0 h).
- 2026-12-18 08:19 UTC: sft segment 0 ended at {"step": 6000, "target_steps": 20000}; continuing.
- 2026-12-18 08:20 UTC: Started sft segment 1 on Kaggle (unichron/vla-rl-r2-sft-s1, up to 11.0 h).
- 2026-12-18 19:56 UTC: sft segment 1 ended at {"step": 11000, "target_steps": 20000}; continuing.
- 2026-12-18 19:56 UTC: Started sft segment 2 on Kaggle (unichron/vla-rl-r2-sft-s2, up to 5.5 h).
- 2026-12-18 21:59 UTC: Finished sft: {"step": 12000, "target_steps": 12000}
- 2026-12-18 21:59 UTC: Started eval_sft segment 0 on Kaggle (unichron/vla-rl-r2-eval-sft-s0, up to 3.6 h).
- 2026-12-19 05:39 UTC: Finished eval_sft: {"success_rate": 0.625, "ci95": [0.5561417515728713, 0.6891467469475485]}
- 2026-12-19 05:39 UTC: Started dsrl segment 0 on Kaggle (unichron/vla-rl-r2-dsrl-s0, up to 11.0 h).
- 2026-12-19 11:50 UTC: dsrl segment 0 ended at {"iteration": 0, "target_iterations": 400, "last_eval": null}; continuing.
- 2026-12-19 11:50 UTC: Started dsrl segment 1 on Kaggle (unichron/vla-rl-r2-dsrl-s1, up to 11.0 h).
- 2026-12-19 12:43 UTC: dsrl segment 1 failed (resume requested but no checkpoint.pt in the previous segment); retrying once.
- 2026-12-19 12:43 UTC: Started dsrl segment 1 on Kaggle (unichron/vla-rl-r2-dsrl-s1-t1, up to 11.0 h).
