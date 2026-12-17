# Results

Updated 2026-12-17 13:46 UTC. Suite: LIBERO-Object, fixed evaluation seeds.

| Policy | Success rate |
|---|---|
| Released SmolVLA LIBERO model | not run yet |
| Few-demo SFT (before RL) | not run yet |
| Few-demo SFT + noise-steering RL | not run yet |

Pipeline paused: smoke failed: inspect failed:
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


## Pipeline log

- 2026-12-17 12:43 UTC: Run 1 queued: smoke.
- 2026-12-17 12:43 UTC: Started smoke segment 0 on Kaggle (unichron/vla-rl-r1-smoke-s0, up to 11.0 h).
- 2026-12-17 13:39 UTC: smoke segment 0 failed (inspect failed:
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate l); retrying once.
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

