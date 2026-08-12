# Generative Red-Teaming for Biomedical VLMs

A pipeline for stress-testing vision-language models on chest radiographs and translating discovered failure modes into an **Operational Boundary Sheet (OBS)** — a structured artifact for communicating where a model works, where it breaks, and what clinicians should do about it.

Developed for submission to the [NeurIPS 2026 Workshop on Responsible Communication of Machine Learning Research in Biomedicine (RCMLR)](https://translatingmlresearch.github.io/RCMLR/call-for-papers/).

## Motivation

Biomedical VLMs are often evaluated on aggregate accuracy, but clinical deployment requires knowing *when* and *why* a model fails. This project connects technical red-teaming with responsible communication: we adversarially probe a model in latent space, cluster the resulting failures, and export human-readable boundary conditions that can accompany deployment decisions or regulatory review.

## What it does

1. **Generative red-teaming** — Optimizes perturbations in a differentiable Stable Diffusion VAE latent space to find inputs that cause LLaVA-1.5-7B to misread chest X-rays, while staying perceptually close to the original image (LPIPS constraint) and preserving pathology signal (CheXpert classifier penalty).

2. **Failure clustering** — Embeds discovered failure latents with UMAP and groups them with K-means to identify distinct vulnerability zones.

3. **Operational Boundary Sheet** — Summarizes each cluster with measurable feature shifts (contrast, intensity, perceptual distance), estimated accuracy drops, and clinician-facing disclaimers with recommended human-override actions.

## Results (pilot run)

| Metric | Value |
|---|---|
| Target model | LLaVA-1.5-7B |
| Dataset | NIH ChestX-ray14 (24 images) |
| Baseline accuracy | 88.4% |
| Failures discovered | 20 |
| Vulnerability clusters | 4 |

Example output: [`output_new/Operational_Boundary_Sheet.json`](output_new/Operational_Boundary_Sheet.json)

![UMAP failure clusters](output_new/fig1_umap_clusters.png)

## Repository structure

```
├── Generative_RedTeaming_Pipeline_fixed.ipynb   # Full pipeline (Google Colab)
├── data/                                         # Sample chest X-ray images
├── output_new/
│   ├── Operational_Boundary_Sheet.json           # Structured boundary report
│   ├── failed_latents_summary.csv                # Per-sample failure metrics
│   └── fig*.png / fig*.pdf                       # Publication figures
└── models/                                       # Downloaded weights (not tracked)
```

## Getting started

The notebook is designed for **Google Colab** with a GPU (tested on Tesla T4). Open `Generative_RedTeaming_Pipeline_fixed.ipynb` and run cells sequentially.

**Dependencies** (installed automatically in Cell 1):

- PyTorch, transformers, diffusers, bitsandbytes
- lpips, umap-learn, scikit-learn, pandas, matplotlib

**Data:** Place NIH ChestX-ray14 images in `data/`. The included sample set matches the pilot evaluation.

**Models:** LLaVA-1.5-7B, Stable Diffusion v1.5 VAE, and DenseNet-121 (CheXpert weights) are downloaded from Hugging Face on first run.

Update `BASE_DIR` in Cell 1 if running outside Colab.

## Workshop fit

This work engages with RCMLR themes around communicating ML capabilities and limitations in biomedicine:

- **Track 2** — A method for translating technical failure analysis into stakeholder-readable boundary documentation
- **Track 5** — A case study of failure discovery and communication across the research-to-clinic pipeline for chest X-ray VLMs

## Citation

If you use this code or the OBS format, please cite the RCMLR workshop and link to this repository.

```bibtex
@inproceedings{seble2026generative,
  title={Generative Red-Teaming and Operational Boundary Sheets for Biomedical VLMs},
  author={Seble, Tewodros},
  booktitle={NeurIPS 2026 Workshop on Responsible Communication of ML Research in Biomedicine},
  year={2026}
}
```

## License

MIT
