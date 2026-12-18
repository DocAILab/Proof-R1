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

[Method](#method) · [Training data](#training-data) · [Verify a proof](#verify-a-proof-on-cpu) · [Training](#training) · [Citation](#citation)

**Proof-R1** trains language models to construct machine-checkable proofs for
natural-language logic problems. It verifies each inference and traces which
steps support the final answer. A valid step on an unused branch receives
feedback on its correctness without sharing in the reward for the answer.

This repository provides the verifier, ProverQA training data, and recipes for
supervised format warmup and reinforcement learning (RL) with
**Qwen2.5-7B-Instruct** and **Qwen3-8B**.

## Method

The verifier checks a generated proof in order. The original premises are
always available. For each new step, the entailment check can also use earlier
conclusions in `semantic_prefix`. The rule check draws on the stricter
`rule_prefix`, which admits a conclusion only after both checks pass.

| Paper component | How it works | Implementation |
| --- | --- | --- |
| **Machine-Checkable Formal Verification (MCFV)** | Z3 establishes entailment when the cited dependencies together with the negated conclusion are unsatisfiable (`UNSAT`). `RuleCheck` validates the declared inference rule. `ProofCheck` assesses whether the step advances the proof. | [`z3_verifier.py`](Training/recipe/formally_verifiable/common/verifier/z3_verifier.py)<br>[`rule_checker.py`](Training/recipe/formally_verifiable/rule_grounded_process_rl/rule_checker.py)<br>[`reward.py`](Training/recipe/formally_verifiable/rule_grounded_process_rl/reward.py) |
| **Answer-Supporting Dependency Closure (ASDC)** | The verifier follows declared dependencies backward from the answer. Only the final step and its ancestors receive outcome credit. | [`reward.py`](Training/recipe/formally_verifiable/rule_grounded_process_rl/reward.py)<br>[`advantages.py`](Training/recipe/formally_verifiable/rule_grounded_process_rl/advantages.py) |
| **Verification-Aligned Optimization** | The trainer centers each verification reward using a clipped exponential moving average (EMA) for its rule. It combines this signal with the outcome advantage and distributes the result over the step's token span. | [`agent_loop.py`](Training/recipe/formally_verifiable/rule_grounded_process_rl/agent_loop.py)<br>[`advantages.py`](Training/recipe/formally_verifiable/rule_grounded_process_rl/advantages.py)<br>[`trainer.py`](Training/recipe/formally_verifiable/rule_grounded_process_rl/trainer.py) |

For example, a step that repeats a previous conclusion can pass the entailment
check. `ProofCheck` flags the repetition, which lowers the step's verification
reward.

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

The [prompt builder](Training/recipe/formally_verifiable/rule_grounded_process_rl/structured_prompt.py)
assigns premise IDs (`h1`, `h2`, …) in the order they appear in `nl2fol`.
The proof steps use these IDs to cite their dependencies.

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

The example prints `Answer B | 6/6 steps verified`. All six steps pass both the
entailment and rule checks, including the final `GOAL_BINDING` step that links
the proof to the chosen option.

## Training

### Set up the environment

The RL presets target a single Linux node with four NVIDIA GPUs. The paper
reports 48 GB per GPU and a PyTorch 2.5.1 / CUDA 12.4 base image. This release
uses Python 3.12, PyTorch 2.8.0 with CUDA 12.8, and the dependencies in
[`requirements.txt`](requirements.txt). Building FlashAttention requires a
compatible CUDA development toolkit.

Run these commands from the repository root in one Bash session. They create a
dedicated [verl checkout](https://github.com/verl-project/verl/commit/91666d9964282b890c75dd0b2d330edaee201c2f)
alongside this repository. The [installer](Training/install_into_verl.py)
verifies the pinned commit, copies the Proof-R1 recipe, and replaces the
corresponding verl files with the versions in [`Training/verl_overlay/`](Training/verl_overlay).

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

RL runs from the installed copy. Rerun the last command to apply changes to
[`Training/recipe/`](Training/recipe) or `Training/verl_overlay/`.

### Run warmup and RL

Choose a preset (`qwen25_7b` or `qwen3_8b`). Both stages load the same base
model from `MODEL_PATH`, which accepts a Hugging Face ID or an absolute path
to a local model directory. The repository ships the demonstrations for
training the LoRA adapter. No trained adapter is bundled.

1. [Supervised warmup](Training/Warmup/train_lora.py) teaches the proof format
   and saves the adapter to `outputs/warmup/<preset>/`.
2. [`train.sh`](train.sh) converts the raw problems to verl records in
   `outputs/data/<preset>/train.jsonl` and starts RL from the warmup adapter.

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

The trainer saves checkpoints under `outputs/<preset>/global_step_<step>/`.
By default, it resumes from the latest checkpoint and reads
`proof_r1_state.json` to restore the per-rule reward baselines and retry buffer.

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

## Acknowledgements

We thank the [verl](https://github.com/verl-project/verl) team for the RL
training framework and the [ProverQA](https://huggingface.co/datasets/opendatalab/ProverQA)
authors for the benchmark that underlies our training data.

## License

The code is licensed under the [Apache License 2.0](LICENSE).
