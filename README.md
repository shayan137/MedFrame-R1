<p align="center">
  <img src="assets/medframe_logo.png" width="260" alt="MedFrame logo">
</p>

<h1 align="center">MedFrame-R1</h1>
<p align="center">A framework for reliable and reproducible medical reinforcement learning</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.36732"><img src="https://img.shields.io/badge/arXiv-2611.36732-red.svg?logo=arXiv" alt="arXiv"></a>&nbsp;
  <a href="https://huggingface.co/collections/Shayannasiri/medframe-r1"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoints-Hugging%20Face-yellow.svg" alt="Checkpoints"></a>&nbsp;
  <a href="https://huggingface.co/spaces/Shayannasiri/MedFrame-R1-Medical-AI-Demo-PC"><img src="https://img.shields.io/badge/Demo-Live-green.svg" alt="Demo"></a>&nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-lightgrey.svg" alt="License"></a>
</p>

<p align="center"><a href="#research-extension">Watch the 30-second encoder film</a> &nbsp; · &nbsp; <a href="#training">Training</a> &nbsp; · &nbsp; <a href="#evaluation">Evaluation</a></p>

## Overview

MedFrame-R1 is an open-source framework for reinforcement learning (RL) of medical multimodal large language models (MLLMs) with rewards from an LLM judge. It keeps the standard group-based RL recipe and addresses four problems that make such pipelines unreliable:

- **Uninformative groups.** When all sampled answers of a question get the same score, the group gives no learning signal.
- **Reward exploitation.** A judge can be satisfied by listing many possible answers or by long, repetitive reasoning.
- **Missing domain knowledge.** RL cannot improve on questions that the starting model never answers correctly.
- **Evaluation bias.** A single judge decides both what is correct and which model is better.

---

## Components

- **Dynamic sampling on the judge decision.** Each step keeps only the groups whose rollouts received mixed judge decisions, and generation continues until the step is full. Spare groups can be carried over to the next step.
- **Embedding gate and length reward.** The judge reward only counts when the answer is also close to the reference in a medical embedding space, and a strict format check rejects malformed rollouts. The length reward rescales the advantages so that short correct answers are preferred and long incorrect answers are penalized.
- **Supervised cold start.** Before RL, the model is fine-tuned on chain-of-thought targets with an answer-weighted cross entropy and the Adaptive Early-Stop Loss (AESL).
- **Evaluation protocol.** Answers that can be decided in code are scored by fixed rules, and all remaining answers are scored by three judges from different model families with a majority vote.

---

<a name="research-extension"></a>

## Research extension · Three encoders, one model

We are exploring how to train a single model on waveforms, images and volumes. The film shows the **multi-encoder research design**. The [released checkpoints](https://huggingface.co/collections/Shayannasiri/medframe-r1) and [training instructions](#training) below cover the original MedFrame-R1 framework.

<p align="center">
  <a href="https://raw.githubusercontent.com/shayan137/MedFrame-R1/main/assets/overview.mp4"><img src="assets/overview.webp" width="100%" alt="A simulated ECG, a radiograph and a brain MRI pass through separate encoders into Qwen3.5-4B. A labelled X-ray illustrates an answer with a box."></a>
</p>

<p align="center"><a href="https://raw.githubusercontent.com/shayan137/MedFrame-R1/main/assets/overview.mp4">Download MP4</a> &nbsp; · &nbsp; 30 seconds &nbsp; · &nbsp; 1080p &nbsp; · &nbsp; Silent &nbsp; · &nbsp; <a href="assets/credits.md">Film notes and credits</a></p>

| Input | Encoder | Connection to Qwen3.5-4B |
| --- | --- | --- |
| 1D · ECG and EEG | [LingSante-Pulse](https://github.com/inclusionAI/LingSante-Pulse) | A projection maps channel-wise waveform patches into language tokens. |
| 2D · Radiographs and photographs | [Qwen3.5 vision tower](https://huggingface.co/Qwen/Qwen3.5-4B) | The native vision merger groups image patches. |
| 3D · CT, MRI and PET | [nnFoundationViT](https://huggingface.co/MIC-DKFZ/nnFoundationViT) | A separate projection preserves the volume’s spatial grid. |

For an annotated image, the supervised target can include a finding and a bounding box. In the film, **Mass** and the box coordinates come from a reference annotation. They illustrate the training target.

---

## Checkpoints

The trained MedFrame-R1 checkpoints are released on Hugging Face: [huggingface.co/Shayannasiri](https://huggingface.co/Shayannasiri).

---

## Configuration

Every stage of a model is controlled by **one config file** in [`configs/`](configs):

| Config | Base model | Cold start | RL steps |
|--------|------------|------------|----------|
| `configs/qwen3.5_4b.yaml` (default) | Qwen3.5-4B | no | 100 |
| `configs/qwen3.5_9b.yaml` | Qwen3.5-9B | no | 100 |
| `configs/qwen3vl_4b.yaml` | Qwen3-VL-4B | wCE + AESL | 200 |
| `configs/qwen3vl_8b.yaml` | Qwen3-VL-8B | wCE + AESL | 200 |

| Section | Used by | Content |
|---------|---------|---------|
| `cold_start` | `training/run_cold_start.sh` | data, loss and optimization of the supervised cold start |
| `data`, `algorithm`, `worker`, `trainer` | `training/run_train.sh` | RL training, including dynamic sampling, the reward and the length reward |
| `eval` | `eval/eval.sh` | model to evaluate, judges and scoring rules |

---

## Training

The training pipeline uses a vLLM server for the judge reward during RL. All scripts take the config file as their only argument.

```bash
cd training
pip install -e .
bash run_cold_start.sh ../configs/qwen3vl_8b.yaml   # Step 0: Supervised cold start (Qwen3-VL only)
bash vllm_serve.sh ../configs/qwen3.5_4b.yaml       # Step 1: Start the reward server
bash run_train.sh ../configs/qwen3.5_4b.yaml        # Step 2: Launch RL training
bash merge_model.sh                                 # Step 3: Merge FSDP checkpoints
```

Training data: [MBZUAI/medix-rl-data](https://huggingface.co/datasets/MBZUAI/medix-rl-data) (~51K train, ~2.5K test samples)

See [`training/README.md`](training/README.md) for detailed setup and configuration options.

## Evaluation

The evaluation covers 17 medical benchmarks for both text-only (LLM) and image+text (VLM) tasks.

```bash
cd eval
pip install uv && uv pip install -r requirements.txt
bash eval.sh ../configs/qwen3.5_4b.yaml   # Run all phases: generate, evaluate, score
```

See [`eval/README.md`](eval/README.md) for the protocol, task selection and output files.


## Acknowledgements

We are thankful to [MediX-R1](https://github.com/mbzuai-oryx/MediX-R1) and [EasyR1](https://github.com/hiyouga/EasyR1) (a fork of [veRL](https://github.com/volcengine/verl)) for their open-source RL training framework and data, and to the authors of "Getting Your LLMs Ready for Reinforcement Learning with Lightweight SFT" for the AESL code.

---

<p align="center"><a href="https://github.com/shayan137/MedBenchmark">MedBenchmark</a> &nbsp; · &nbsp; <strong>MedFrame-R1</strong> &nbsp; · &nbsp; <a href="https://github.com/shayan137/MedICL">MedICL</a> &nbsp; · &nbsp; <a href="https://github.com/shayan137/MedSharedTraining">MedSharedTraining</a></p>
