# PILOT

> [**BMVC 2025 (Oral)**] [**Zero-Shot Anomaly Detection with Dual-Branch Prompt Selection**](https://arxiv.org/abs/2508.00777)  
> Zihan Wang, Samira Ebrahimi Kahou, Narges Armanfard

---

## Introduction
Zero-shot anomaly detection (ZSAD) enables identifying and localizing defects in unseen categories by relying solely on generalizable features rather than requiring any labeled examples of anomalies. However, existing ZSAD methods, whether using fixed or learned prompts, struggle under domain shifts because their training data are derived from limited training domains and fail to generalize to new distributions. In this paper, we introduce PILOT, a framework designed to overcome these challenges through two key innovations: (1) a novel dual-branch prompt learning mechanism that dynamically integrates a pool of learnable prompts with structured semantic attributes, enabling the model to adaptively weight the most relevant anomaly cues for each input image; and (2) a label-free test-time adaptation strategy that updates the learnable prompt parameters using high-confidence pseudo-labels from unlabeled test data. Extensive experiments on 13 industrial and medical benchmarks demonstrate that PILOT achieves state-of-the-art performance in both anomaly detection and localization under domain shift.

---

## Dataset Preparation
Download and organize datasets as follows.

**Industrial Domain**
[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), [VisA](https://github.com/amazon-science/spot-diff), [BTAD](http://avires.dimi.uniud.it/papers/btad/btad.zip), [SDD](https://www.vicos.si/resources/kolektorsdd/), [DAGM](https://www.kaggle.com/datasets/mhskjelvareid/dagm-2007-competition-dataset-optical-inspection), [DTD-Synthetic](https://drive.google.com/drive/folders/10OyPzvI3H6llCZBxKxFlKWt1Pw1tkMK1)

**Medical Domain**
[HeadCT](https://drive.google.com/file/d/1lSAUkgZXUFwTqyexS8km4ZZ3hW89i5aS/view?usp=sharing), [BrainMRI](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection), [Br35H](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection), [ISIC](https://drive.google.com/file/d/1UeuKgF1QYfT1jTlYHjxKB3tRjrFHfFDR/view?usp=sharing), [CVC-ColonDB](https://figshare.com/articles/figure/Polyp_DataSet_zip/21221579), [CVC-ClinicDB](https://figshare.com/articles/figure/Polyp_DataSet_zip/21221579), [Kvasir](https://figshare.com/articles/figure/Polyp_DataSet_zip/21221579).

---

## Run PILOT

### Quick Start
Run with default settings (e.g., using provided configs/pretrained weights):

```bash
python train.py
```

### TTA Process
```bash
python TTA.py
```

---

## Acknowledgments
We thank the following repositories:
- [open_clip](https://github.com/mlfoundations/open_clip)
- [AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP)

---

## BibTeX Citation

If you find this work useful, please cite:
```bibtex
@misc{wang2025zeroshotanomalydetectiondualbranch,
      title={Zero-Shot Anomaly Detection with Dual-Branch Prompt Selection}, 
      author={Zihan Wang and Samira Ebrahimi Kahou and Narges Armanfard},
      year={2025},
      eprint={2508.00777},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2508.00777}, 
}
```
