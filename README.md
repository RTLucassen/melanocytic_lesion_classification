<div align="center">

# AI-based classification and prioritization of melanocytic skin lesions from histopathology images

</div>

Ruben T. Lucassen, Marjanna Romers, Pieter A. Valkema, Gerben E. Breimer, Carlos A. Torres-Cabala, Victor G. Prieto, Anne M. R. Schrader, Willeke A. M. Blokx * & Mitko Veta *

*The paper is currently under review*

<div align="center">
  <img width="100%" alt="Method" src=".github\overview.png">
</div>

## Contents
The repository contains several folders:
- `preprocessing` contains the scripts for tissue segmentation, tessellation, feature extraction, dataset preparation and splitting, and tile index mapping (numbered in order of execution).
- `pretraining` contains the implementation of DINOv2 self-supervised pretraining and distillation of the feature extractor, as well as feature extraction with the pretrained models.
- `training` contains the implementation of the ViT aggregation model, the logistic regression baseline, and the model training loop.
- `evaluation` contains the scripts for inference, evaluation of individual models and the ensemble, generation of attention maps, inference timing, and the simulation experiment.

## Model parameters
The trained model parameters are available on [Hugging Face](https://huggingface.co/RTLucassen/melanocytic_lesion_classification).
