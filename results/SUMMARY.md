# Results

Updated 2026-12-19 05:39 UTC. Suite: LIBERO-Object, fixed evaluation seeds.

| Policy | Success rate |
|---|---|
| Released SmolVLA LIBERO model | 77.5% (95% CI 71.2–82.7%) |
| Few-demo SFT (before RL) | 62.5% (95% CI 55.6–68.9%) |
| Few-demo SFT + noise-steering RL | not run yet |

## Pipeline log

- 2026-12-17 17:02 UTC: Started sft segment 0 on Kaggle (unichron/vla-rl-r2-sft-s0-t2, up to 11.0 h).
- 2026-12-17 17:12 UTC: sft failed: █▉ | 56/63 [00:03<00:00,  9.00it/s]
Fetching 63 files:  98%|█████████▊| 62/63 [00:03<00:00, 11.94it/s]
Fetching 63 files: 100%|██████████| 63/63 [00:04<00:00, 14.12it/s]
INFO 2026-12-17 17:04:27 ot_train.py:616 Creating policy
Loading  HuggingFaceTB/SmolVLM2-500M-Video-Instruct weights ...
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/489 [00:00<?, ?it/s]
Loading weights:  23%|██▎       | 112/489 [00:00<00:00, 1118.80it/s]
Loading weights:  46%|████▌     | 224/489 [00:00<00:00, 1077.10it/s]
Loading weights:  73%|███████▎  | 355/489 [00:00<00:00, 1180.96it/s]
Loading weights: 100%|██████████| 489/489 [00:00<00:00, 1277.28it/s]
Reducing the number of VLM layers to 16 ...
INFO 2026-12-17 17:04:58 ot_train.py:711 Creating optimizer and scheduler
INFO 2026-12-17 17:04:58 hedulers.py:156 Auto-scaling LR scheduler: num_training_steps (20000) < num_decay_steps (30000). Scaling warmup: 1000 → 666, decay: 30000 → 20000 (scale factor: 0.667)
INFO 2026-12-17 17:04:58 ot_train.py:777 Output dir: /kaggle/working/sft
INFO 2026-12-17 17:04:58 ot_train.py:784 cfg.steps=20000 (20K)
INFO 2026-12-17 17:04:58 ot_train.py:785 dataset.num_frames=7347 (7K)
INFO 2026-12-17 17:04:58 ot_train.py:786 dataset.num_episodes=50
INFO 2026-12-17 17:04:58 ot_train.py:787 Effective batch size: 16 x 1 dp workers x 1 grad accum = 16 (topology: dp_replicate=1, dp_shard=1)
INFO 2026-12-17 17:04:58 ot_train.py:792 num_learnable_params=99880992 (100M)
INFO 2026-
- 2026-12-17 17:13 UTC: Resumed.
- 2026-12-17 17:15 UTC: Started sft segment 0 on Kaggle (unichron/vla-rl-r2-sft-s0-t3, up to 11.0 h).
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
