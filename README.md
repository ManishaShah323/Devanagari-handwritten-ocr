# Deep Learning-Based Recognition of Devanagari Handwritten Characters

A deep-learning project to recognise handwritten Devanagari text, with a particular focus on evaluating how well models trained on public datasets generalise to handwriting produced by contemporary writers in Nepal.

> **Project status:** Research and implementation in progress. The demo image below is an illustrative UI concept, not a screenshot of a completed or measured system. Model results will be added after experiments are run.

## Demo Preview

<img width="1672" height="941" alt="Devanagari OCR Studio Dashboard" src="https://github.com/user-attachments/assets/8e6be721-481d-49e6-8449-7a453f9c1a9e" />


*Illustrative concept showing the intended workflow: handwritten image input, recognition preview, model comparison, and text output. The example transcription and interface are not evidence of actual model performance.*

## Project Overview

Handwritten Devanagari recognition remains challenging because handwriting varies between writers, and existing public datasets do not fully represent the writing styles of contemporary Nepali writers. This project will develop and evaluate a handwritten-text recognition system using a hybrid dataset that combines public Devanagari handwriting benchmarks with a small original dataset collected from volunteers in Kathmandu Valley.

Two deep-learning architectures will be developed and compared:

- **Convolutional Recurrent Neural Network (CRNN):** convolutional layers for visual feature extraction, a bidirectional LSTM for sequence modelling, and Connectionist Temporal Classification (CTC) loss.
- **Vision Transformer (ViT):** a pretrained vision-transformer backbone fine-tuned for handwritten Devanagari recognition.

The models will be benchmarked against **Tesseract OCR** and **Google Vision** using a consistent evaluation approach.

## Aim

To design, implement, and evaluate a deep-learning system for handwritten Devanagari text recognition, compare CRNN and a fine-tuned Vision Transformer, and measure how well models trained on existing public datasets generalise to handwriting produced by contemporary writers in Nepal.

## Objectives

1. Build a hybrid training dataset using the DHCD and IIIT-HW-Dev public datasets and an original dataset collected from 20–30 volunteers in Kathmandu Valley.
2. Design and train a CRNN model and fine-tune a pretrained Vision Transformer using the hybrid dataset.
3. Measure the domain gap between performance on public benchmarks and performance on the Nepal-collected data, including fine-tuning experiments.
4. Compare both models with Tesseract and Google Vision using accuracy, precision, recall, F1-score, character error rate (CER), and word error rate (WER).
5. Consider ethical issues in volunteer handwriting collection and potential demographic or regional bias in real-world use.

## Dataset

The proposed hybrid dataset has three sources:

| Source | Description | Role |
|---|---|---|
| DHCD | Public Devanagari Handwritten Character Dataset | Character-level training and evaluation data |
| IIIT-HW-Dev | Public word-level handwritten Devanagari dataset | Word-level recognition data |
| Kathmandu Valley volunteer data | Samples collected from 20–30 volunteers using a fixed word and sentence list, subject to ethics approval and informed consent | Original data for evaluating and improving generalisation to contemporary Nepali handwriting |

The proposal describes approximately 92,000 DHCD character images and approximately 95,000 IIIT-HW-Dev word images. Dataset availability, licences, permitted uses, and the final usable sample counts should be checked before training and reported in the final project.

### Data preparation

The planned preprocessing pipeline includes image cleaning, noise reduction, resizing/normalisation, segmentation where required, and data augmentation. Original volunteer samples will be anonymised and handled according to the approved consent and data-storage procedures.

## System Workflow

```text
Public datasets (DHCD + IIIT-HW-Dev) ─┐
                                      ├─> Preprocessing and annotation
Kathmandu volunteer handwriting ─────┘
                                                |
                         ┌──────────────────────┴──────────────────────┐
                         |                                             |
                    CRNN model                                Fine-tuned ViT
                         |                                             |
                         └──────────────────────┬──────────────────────┘
                                                |
                                  Evaluation on the same test set
                                                |
                       Tesseract OCR and Google Vision comparison
                                                |
                         Metrics, analysis, and OCR text output
```

## Models and Evaluation

| System | Purpose |
|---|---|
| CRNN | Sequence-based handwritten text recognition baseline |
| Vision Transformer | Fine-tuned pretrained transformer-based recognition model |
| Tesseract OCR | Traditional OCR benchmark |
| Google Vision | Commercial OCR benchmark |

The proposal identifies the following evaluation measures:

- Accuracy
- Precision
- Recall
- F1-score
- Character Error Rate (CER)
- Word Error Rate (WER)

All systems should be evaluated on the same held-out test samples where technically possible. Any API, language/script support, access, or pricing limitations for commercial services should be documented rather than assumed.

## Technology Stack

| Tool / Technology | Planned use |
|---|---|
| Python 3.11 | Main programming language |
| PyTorch | CRNN training and model development |
| Hugging Face Transformers | Pretrained Vision Transformer models and fine-tuning |
| OpenCV | Image preprocessing and segmentation |
| NumPy / Pandas | Data handling and analysis |
| Label Studio | Annotation of original handwriting data |
| Google Colab / Kaggle | GPU-based training |
| Git / GitHub | Version control and project sharing |

## Suggested Repository Structure

The following is a suggested structure for organising the implementation. Update it to match the files actually created in your repository.

```text
devanagari-handwriting-recognition/
├── assets/
│   └── demo.png
├── data/
│   ├── raw/                 # Keep downloaded datasets out of Git if large/restricted
│   ├── processed/
│   └── annotations/
├── notebooks/
│   ├── data_exploration.ipynb
│   └── experiments.ipynb
├── src/
│   ├── preprocessing/
│   ├── datasets/
│   ├── models/
│   │   ├── crnn.py
│   │   └── vit.py
│   ├── training/
│   ├── evaluation/
│   └── inference/
├── outputs/
│   ├── checkpoints/
│   └── results/
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

These are starter environment commands. Install only the packages used by your implementation and record the final tested versions in `requirements.txt`.

```bash
# Create and activate a virtual environment (macOS/Linux)
python3.11 -m venv .venv
source .venv/bin/activate

# Upgrade pip
python -m pip install --upgrade pip

# Install project dependencies after creating requirements.txt
pip install -r requirements.txt
```

For GPU training, select a PyTorch build compatible with the compute environment. Google Colab or Kaggle may be used if local hardware is insufficient. The exact training and inference commands will be added once the project entry points have been implemented.

## Data and Ethics

- Obtain any required institutional ethics approval before recruiting volunteers.
- Explain the purpose of data collection and obtain informed, documented consent.
- Anonymise participant samples and store them securely.
- Respect the right of participants to withdraw, in line with the approved process.
- Check the licences and usage conditions of public datasets and commercial OCR services.
- Do not upload private volunteer handwriting or personal information to a public repository.

## Expected Deliverables

- A documented hybrid handwritten Devanagari dataset, subject to permissions and consent.
- Trained CRNN and fine-tuned Vision Transformer model checkpoints.
- A comparison with Tesseract OCR and Google Vision.
- Evaluation results using the selected metrics.
- A reproducible description of preprocessing, training, testing, and ethical handling.

## Research Questions

1. How does a CRNN perform compared with a fine-tuned Vision Transformer when both are trained on the same hybrid public and original dataset?
2. How well do models trained on existing public Devanagari datasets generalise to handwriting from contemporary writers in Kathmandu Valley, and how much can fine-tuning reduce the performance gap?

## Current Status

This repository is intended to contain the implementation of the final-year project. Replace this section with verified progress as each component is completed, for example:

- [ ] Acquire and inspect the public datasets.
- [ ] Complete ethics approval and volunteer consent process.
- [ ] Collect and annotate original handwriting samples.
- [ ] Implement preprocessing and dataset loading.
- [ ] Train and validate the CRNN.
- [ ] Fine-tune and validate the Vision Transformer.
- [ ] Benchmark against Tesseract and Google Vision.
- [ ] Report results and limitations.

## Author

**Manisha Kumari Shah**  
Final Year Project — ST6000CEM Individual Project Preparation  
Softwarica College of IT & E-Commerce, Kathmandu, Nepal  
Coventry University partnership

## Acknowledgement

This project is based on the approved project proposal, *Deep Learning-Based Recognition of Devanagari Handwritten Characters*.
