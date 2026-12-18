# Proof-R1 — Learning to Prove, Not Just to Answer: Reinforcement Learning from Formal Verification for Natural-Language Logical Reasoning

<p align="center">
  <img src="assets/proof-r1.png" width="224" alt="Proof-R1">
</p>

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-6842C2)](#citation)
[![arXiv 2609.37203](https://img.shields.io/badge/arXiv-2609.37203-B31B1B)](https://arxiv.org/abs/2609.37203)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)](#set-up-the-environment)
[![PyTorch 2.8.0](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C)](requirements.txt)
[![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900)](#set-up-the-environment)
[![Data ProverQA](https://img.shields.io/badge/Data-ProverQA-007EC6)](data/proverqa)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-4C9A2A)](LICENSE)

[Training data](#training-data) · [Verify a proof](#verify-a-proof-on-cpu) · [Training](#training) · [Citation](#citation)

Proof-R1 uses reinforcement learning (RL) to train language models to write
machine-checkable proofs for natural-language logic problems. For each step,
[Z3](Training/recipe/formally_verifiable/common/verifier/z3_verifier.py) checks
whether the conclusion follows from the cited premises and earlier steps. A
[rule checker](Training/recipe/formally_verifiable/rule_grounded_process_rl/rule_checker.py)
tests whether the stated inference rule applies.

These checks provide feedback on individual steps. Proof-R1 also
[assigns credit for the final answer](Training/recipe/formally_verifiable/rule_grounded_process_rl/advantages.py)
by tracing dependencies backward from the answer. Only the answer step and
the steps it depends on receive this signal.

**This release includes training code and ProverQA training data** for
Qwen2.5-7B-Instruct and Qwen3-8B. We do not distribute model weights, trained
LoRA adapters, checkpoints, benchmark evaluation scripts, validation or test
splits, or experiment outputs.

## Training data

Both JSONL files are derived from [ProverQA](https://huggingface.co/datasets/opendatalab/ProverQA).

| File | Training stage | Contents |
| --- | --- | --- |
| [`warmup.jsonl`](data/proverqa/warmup.jsonl) | Supervised format warmup | 56 demonstrations with 272 proof steps |
| [`train.jsonl`](data/proverqa/train.jsonl) | Reinforcement learning | 2,935 problems with formal premises and a target formula |

Each warmup record pairs a `problem` with a reference `response`. Its `<summary>`
block contains a JSON array of proof steps. Each step specifies an `id`,
`dependencies`, a `conclusion`, and a `rule`.

Each RL record is a problem with `id`, `question`, `nl2fol`, `options`, `answer`,
and `conclusion_fol`. The prompts offer True, False, and Uncertain. The training
labels comprise 1,488 True (A) and 1,447 False (B) answers.

If you edit either file, preserve the order of entries in `nl2fol`. The
[prompt builder](Training/recipe/formally_verifiable/rule_grounded_process_rl/structured_prompt.py)
numbers the premises (`h1`, `h2`, …) in that order.

## Verify a proof on CPU

The [training verifier](Training/recipe/formally_verifiable/rule_grounded_process_rl/reward.py)
can check a recorded proof without loading a model. Run this example from the
repository root in a Python 3.12 environment. It only requires `z3-solver`.

```bash
python -m pip install z3-solver==4.16.0.0
PYTHONPATH=Training python - <<'PY'
import json
from recipe.formally_verifiable.rule_grounded_process_rl.reward import (
    RuleGroundedProcessRewardScorer,
)

with open("data/proverqa/warmup.jsonl", encoding="utf-8") as f:
    example = json.loads(next(f))

scorer = RuleGroundedProcessRewardScorer()
result = scorer.score_response(example["response"], example["problem"])
verified = sum(step["rule_grounded_verified"] for step in result["actions"])
print(f"Answer {result['parsed_answer']} | {verified}/{result['total_steps']} steps verified")
PY
```

The first demonstration should print `Answer B | 6/6 steps verified`. The six steps
include the final `GOAL_BINDING` step, which links the proof to the chosen option.

## Training

### Set up the environment

The RL configurations target a single Linux node with four NVIDIA GPUs.
Each GPU in the reported experiments had 48 GB of memory. The commands below
use Python 3.12, PyTorch 2.8.0 with CUDA 12.8, and the dependencies in
[`requirements.txt`](requirements.txt). Building FlashAttention requires a
compatible CUDA development toolkit.

Run the commands from the repository root in the same Bash session. Use a fresh
[verl checkout](https://github.com/verl-project/verl/commit/91666d9964282b890c75dd0b2d330edaee201c2f)
because the [installer](Training/install_into_verl.py) checks the exact revision
and overwrites files in that checkout.

```bash
export PROOF_R1_ROOT="$PWD"
export VERL_ROOT="$(dirname "$PROOF_R1_ROOT")/verl-proof-r1"

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja psutil
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128

git clone https://github.com/verl-project/verl.git "$VERL_ROOT"
git -C "$VERL_ROOT" checkout 91666d9964282b890c75dd0b2d330edaee201c2f
python -m pip install -r requirements.txt -e "$VERL_ROOT"
python -m pip install flash-attn==2.8.1 --no-build-isolation
python Training/install_into_verl.py --verl-root "$VERL_ROOT"
```

RL runs from the installed copy. After editing [`Training/recipe/`](Training/recipe)
or [`Training/verl_overlay/`](Training/verl_overlay), rerun the last command.

### Run warmup and RL

Choose one of the two presets below (`qwen25_7b` or `qwen3_8b`). Set `MODEL_PATH`
to the Hugging Face ID shown or the absolute path to a local copy of the base
model. Keep this value unchanged for both stages.

1. [Supervised warmup](Training/Warmup/train_lora.py) teaches the proof format and
   creates a LoRA adapter locally in `outputs/warmup/<preset>/`.
2. [`train.sh`](train.sh) converts the raw problems to verl records in
   `outputs/data/<preset>/train.jsonl` and starts RL from your warmup adapter.

#### [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) · explicit `<think>` tags

```bash
export MODEL_PATH=Qwen/Qwen2.5-7B-Instruct
python Training/Warmup/train_lora.py \
  --config Training/Warmup/configs/qwen25_7b_explicit.yaml &&
  bash train.sh qwen25_7b
```

#### [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) · native thinking template

```bash
export MODEL_PATH=Qwen/Qwen3-8B
python Training/Warmup/train_lora.py \
  --config Training/Warmup/configs/qwen3_8b_native.yaml &&
  bash train.sh qwen3_8b
```

### Configuration and local outputs

Both [RL presets](Training/recipe/formally_verifiable/config) use LoRA rank 8 and
alpha 16, a learning rate of `5e-6`, and 8 prompts per batch with 8 responses per
prompt. The prompt and response limits are 4,096 tokens each. The default schedule
is 3 epochs with a limit of 1,098 RL steps. To try a single step on a fresh run,
append `trainer.total_training_steps=1` after the preset name in the RL command.

The trainer writes local checkpoints to
`outputs/<preset>/global_step_<step>/` and automatically resumes from the latest
checkpoint when available. Keep `proof_r1_state.json` with each checkpoint to
restore the per-rule reward baselines and retry buffer.

## Citation

```bibtex
@inproceedings{zhang2027proofr1,
  title     = {Learning to Prove, Not Just to Answer: Reinforcement Learning
               from Formal Verification for Natural-Language Logical Reasoning},
  author    = {Zhang, Qili and Mao, Qianren and Cai, Hanze and Zhao, Kaiming and
               He, Yuening and Lei, Xihan and Luo, Yashuo and Hao, Hanwen and
               Gu, Yutong and Xiao, Likang and Chen, Zhijun and Jiang, Weifeng and
               Zhou, Haoyi and Li, Jianxin},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.37203}
}
```

## License

The code is licensed under the [Apache License 2.0](LICENSE).
