# Radon Neural Operator (NeurIPS 2025)
<p align="center">
  <!-- 假设原图 1200×800，想压到高度 400 -->
  <img src="Radon.webp"
       style="width:100%; height:300px; object-fit:cover;">
</p>

## Overview

Radon Neural Operator (RNO) is a novel neural operator that performs operator learning in the sinogram domain, with angle-aware reweighting, sinogram-domain convolution, and theoretical discretization guarantees for PDE solving.


<p align="center">
  <img src="fig/framework.webp" width="80%" alt="Framework">
<br><br>
<b>Figure 1.</b> Overview of the Radon-Enhanced Neural Operator framework.
</p>

## Method

Our approach combines:

- **Physics-Attention Mechanism**: A structured attention module for capturing non-local dependencies in PDE fields through physics-aware token interactions
- **Radon Transform Module**: Forward and inverse Radon projections that map spatial fields into the sinogram domain for geometry-aware global feature extraction
- **Sinogram-Domain Convolution**: Convolutional operations over projection angles for learning fine-grained local patterns and adaptive angle reweighting
- **Residual Reconstruction Path**: Skip connections that preserve original spatial information during inverse projection while improving reconstruction stability and discretization robustness

## Installation

```bash
pip install -r requirements.txt
```

### Requirements

- Python 3.8+
- PyTorch 1.10+
- einops
- scipy
- timm
- numpy
- matplotlib

## Dataset

Prepare the dataset from the following source:

- The datasets for Airfoil, Pipe, Plasticity are taken from the following link: [[Dataset]](https://drive.google.com/drive/folders/1YBuaoTdOSr_qzaow-G-iwvbUI7fiUzu8)
- The datasets for Darcy ('Darcy_421.zip'), Navier-Stokes ('ns_V1e-3_N5000_T50.zip') are taken from the following link: [[Dataset]](https://drive.google.com/drive/folders/1UnbQh2WWc6knEHbLn-ZaXrKUZhp7pjt-)
- The dataset for Allen-Cahn is sourced from the following link: [[Dataset]](https://drive.google.com/drive/folders/1scfrpChQ1wqFu8VAyieoSrdgHYCbrT6T).

## Training

Train the model on Darcy flow dataset:

```bash
python exp_darcy.py \
    --data_path /path/to/data \
    --n_hidden 128 \
    --n_heads 8 \
    --n_layers 32 \
    --batch_size 4 \
    --epochs 500 \
    --lr 0.001
```

## Results

Our method achieves competitive performance on Darcy flow prediction tasks, demonstrating the effectiveness of integrating Radon transform with neural operators for PDE solving.

<p align="center">
  <img src="fig/Radon%20Block.webp" width="60%" alt="Radon Block">
<br><br>
<b>Figure 2.</b> Radon Transform Block architecture.
</p>

## Citation

If you find this repository useful, please cite our paper.

```bibtex
@inproceedings{lusolving,
  title={Solving Partial Differential Equations via Radon Neural Operator},
  author={Lu, Wenbin and Chen, Yihan and Xu, Junnan and Li, Wei and Zhu, Junwei and Zheng, Jianwei},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems}
}
```

## Acknowledgments

We thank the following repositories for their valuable code and datasets:

- [Neural Operator](https://github.com/neuraloperator/neuraloperator)
- [Transolver](https://github.com/thuml/Latent-Spectral-Models)
- [QBI_radon](https://github.com/QBioImaging/QBI_radon) - GPU-accelerated differentiable Radon transform implementation [[DOI](https://doi.org/10.5281/zenodo.16416059)]

---

Our follow-up work is coming soon. Stay tuned!


