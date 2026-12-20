# Visual Perception Playground

A hands-on learning lab and experimentation repository exploring modern computer vision, open-set visual grounding, segmentation, and Vision-Language Model (VLM) reasoning. It combines executable Jupyter notebooks with illustrated architecture notes and curated study references.

## Repository Structure

```text
Visual-Perception-Playground/
├── automated-dataset-annotation-and-evaluation-with-grounding-dino.ipynb
├── zero-shot-object-detection-with-grounding-dino-model.ipynb
├── Post training a VLM for reasoning with GRPO using TRL.ipynb
├── docs/
│   ├── vision transformers.md   # ViT architecture & attention notes
│   ├── sam2.md                  # SAM 2 streaming video segmentation notes
│   ├── Grounding dino.md        # Grounding DINO open-set detection notes
│   ├── references.md            # Curated study tracker & reading list
│   └── images/                  # Diagrams and figures used in the notes
└── LICENSE                      # Apache 2.0
```

## Notebooks

| Notebook | Focus | Key Models & Tools |
| :--- | :--- | :--- |
| [Zero-Shot Object Detection with Grounding DINO](zero-shot-object-detection-with-grounding-dino-model.ipynb) | Open-set, text-prompted object detection including multi-object queries, referring expressions (e.g., *"chair with man sitting on it"*, *"glass most to the right"*), and zero-shot inference on a Roboflow COCO dataset. | Grounding DINO (`SwinT_OGC`), `supervision`, `roboflow` |
| [Automated Dataset Annotation & Evaluation with Grounding DINO](automated-dataset-annotation-and-evaluation-with-grounding-dino.ipynb) | Compares Caption, Classes, and prompt-engineered Enhanced Classes inference modes; benchmarks zero-shot predictions against human COCO labels using mAP (`IoU=0.5`) and confusion matrices; exports auto-generated detections as Pascal VOC XML to Roboflow. | Grounding DINO (`SwinT_OGC`), `supervision`, `onemetric`, `roboflow` |
| [Post-Training a VLM for Reasoning with GRPO using TRL](Post%20training%20a%20VLM%20for%20reasoning%20with%20GRPO%20using%20TRL.ipynb) | Fine-tunes `Qwen2.5-VL-3B-Instruct` with LoRA and Group Relative Policy Optimization (GRPO) on a subset of `lmms-lab/multimodal-open-r1-8k-verified`, using `<think>/<answer>` format enforcement and `math-verify` accuracy rewards, followed by inference evaluation. | `Qwen/Qwen2.5-VL-3B-Instruct`, `trl` (`GRPOTrainer`), `peft`, `math-verify` |

## Study Notes

Illustrated summaries of core papers and architectures live in [`docs/`](docs/):

- **[Vision Transformers (ViT)](docs/vision%20transformers.md)** — Patch embeddings, learned 1D/2D position encodings, the `[CLS]` token, multi-head self-attention, global vs. local receptive fields, and ViT vs. CNN data scaling trade-offs.
- **[SAM 2: Segment Anything in Images and Videos](docs/sam2.md)** — Promptable Visual Segmentation (PVS), streaming Hiera encoder + memory attention (FIFO queue, prompted frames, object pointers), the SA-V dataset, benchmark takeaways, and failure modes.
- **[Grounding DINO](docs/Grounding%20dino.md)** — Closed-set vs. open-set and referring-expression detection, BERT + Swin Transformer backbones, cross-modality feature enhancer, language-guided query selection, cross-modality decoder, and contrastive + DETR box losses.
- **[References & Learning Tracker](docs/references.md)** — Videos, cookbooks, tutorials, and papers tracking completed (`✅`) and planned explorations.

## Getting Started

The notebooks are designed to run on cloud GPUs (**Google Colab** or **Kaggle**):

1. **Grounding DINO notebooks** (Google Colab + GPU):
   - Mount Google Drive, clone `IDEA-Research/GroundingDINO`, patch `ms_deform_attn_cuda.cu` for modern PyTorch compatibility, and download `groundingdino_swint_ogc.pth`.
   - Requires a **Roboflow** account (`roboflow.login()`) for downloading COCO datasets and uploading auto-annotated projects.
2. **VLM GRPO Post-Training notebook** (Kaggle / Colab + GPU):
   - Installs `trl`, `qwen-vl-utils[decord]`, and `math-verify`.
   - Requires a Hugging Face token (`HF_TOKEN`) to pull datasets/models and push checkpoints to the Hugging Face Hub.

## Planned Explorations

Topics tracked in [`docs/references.md`](docs/references.md) for upcoming experiments:

- Grounding DINO + SAM 2 pipelines (text-to-pixel masks and desktop annotation tooling)
- Fine-tuning Grounding DINO and RAG-informed object detection for scientific imagery
- Visual grounding and segmentation with Qwen2.5-VL / Qwen3-VL + SAM 2
- Spatial-temporal physics reasoning in VLMs (MASS, CVPR 2026)

## License

This repository is licensed under the [Apache License 2.0](LICENSE).
