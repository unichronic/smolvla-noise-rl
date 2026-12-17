# Results

Updated 2026-12-17 17:12 UTC. Suite: LIBERO-Object, fixed evaluation seeds.

| Policy | Success rate |
|---|---|
| Released SmolVLA LIBERO model | 77.5% (95% CI 71.2–82.7%) |
| Few-demo SFT (before RL) | not run yet |
| Few-demo SFT + noise-steering RL | not run yet |

Pipeline paused: sft failed: █▉ | 56/63 [00:03<00:00,  9.00it/s]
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

## Pipeline log

- 2026-12-17 13:39 UTC: Started smoke segment 0 on Kaggle (unichron/vla-rl-r1-smoke-s0-t1, up to 1.4 h).
- 2026-12-17 13:46 UTC: smoke failed: inspect failed:
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Traceback (most recent call last):
  File "/usr/local/lib/python3.13/dist-packages/lerobot/configs/policies.py", line 238, in from_pretrained
    config_cls = cls.get_choice_class(policy_type)
  File "/usr/local/lib/python3.13/dist-packages/draccus/choice_types.py", line 78, in get_choice_class
    return cls._choice_registry[name]
           ~~~~~~~~~~~~~~~~~~~~^^^^^^
KeyError: 'smolvla'

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "<string>", line 7, in <module>
    c = PreTrainedConfig.from_pretrained(p)
  File "/usr/local/lib/python3.13/dist-packages/lerobot/configs/policies.py", line 240, in from_pretrained
    raise ValueError(
    ...<2 lines>...
    ) from e
ValueError: Policy type 'smolvla' (from config.json of lerobot/smolvla_base) is not registered. Available policy types: {}

- 2026-12-17 13:47 UTC: Resumed.
- 2026-12-17 13:47 UTC: Started smoke segment 0 on Kaggle (unichron/vla-rl-r1-smoke-s0-t2, up to 1.4 h).
- 2026-12-17 13:57 UTC: Finished smoke: {"success_rate": 0.5, "per_task": {"libero_object/0": {"n": 2, "successes": 1, "episodes": [{"seed": 100000, "success": false}, {"seed": 100001, "success": true}]}}}
- 2026-12-17 14:01 UTC: Run 2 queued: baseline, sft, eval_sft, dsrl, final_eval.
- 2026-12-17 14:01 UTC: Started baseline segment 0 on Kaggle (unichron/vla-rl-r2-baseline-s0, up to 4.0 h).
- 2026-12-17 16:46 UTC: Finished baseline: {"success_rate": 0.775, "ci95": [0.7122575346140798, 0.8273771621308439]}
- 2026-12-17 16:46 UTC: Started sft segment 0 on Kaggle (unichron/vla-rl-r2-sft-s0, up to 11.0 h).
- 2026-12-17 16:56 UTC: sft segment 0 failed (lerobot-train exited 1:
            'optimizer_weight_decay': 1e-10,
            'output_features': {'action': {'shape': [6],
                                           'type': <FeatureType.ACTION: 'ACTION'>}},
            'pad_language_to': 'max_length',
            'prefix_length': 0,
            ); retrying once.
- 2026-12-17 16:56 UTC: Started sft segment 0 on Kaggle (unichron/vla-rl-r2-sft-s0-t1, up to 11.0 h).
- 2026-12-17 16:58 UTC: sft failed: lerobot-train exited 1:
            'optimizer_weight_decay': 1e-10,
            'output_features': {'action': {'shape': [6],
                                           'type': <FeatureType.ACTION: 'ACTION'>}},
            'pad_language_to': 'max_length',
            'prefix_length': 0,
            'pretrained_path': 'lerobot/smolvla_base',
            'pretrained_revision': None,
            'private': None,
            'push_to_hub': False,
            'repo_id': None,
            'resize_imgs_with_padding': [512, 512],
            'rtc_config': None,
            'scheduler_decay_lr': 2.5e-06,
            'scheduler_decay_steps': 30000,
            'scheduler_warmup_steps': 1000,
            'self_attn_every_n_layers': 2,
            'tags': None,
            'tokenizer_max_length': 48,
            'train_expert_only': True,
            'train_state_proj': True,
            'trust_remote_code': False,
            'type': 'smolvla',
            'use_amp': False,
            'use_cache': True,
            'use_delta_joint_actions_aloha': False,
            'use_peft': False,
            'vlm_model_name': 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'},
 'prefetch_factor': 4,
 'rename_map': {'observation.images.image': 'observation.images.camera1',
                'observation.images.image2': 'observation.images.camera2'},
 'resume': False,
 'reward_model': None,
 'sample_weighting': None,
 'save_checkpoint': True,
 'save_checkpoint_to_hub': False,
 'save_freq': 1000,
 'schedule
- 2026-12-17 17:00 UTC: Resumed.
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
