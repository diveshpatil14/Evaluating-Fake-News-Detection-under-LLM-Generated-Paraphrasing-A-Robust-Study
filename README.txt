# Evaluating Fake News Detection under LLM-Generated Paraphrasing

## Project Overview

This project evaluates how fake news detection models behave when political claims are rewritten using a large language model while preserving the original meaning.

The project uses the LIAR dataset, a benchmark dataset of short political claims, and applies DistilBERT for binary fake news classification.

The main focus is not only classification accuracy, but robustness: whether the model gives stable predictions when the same claim is paraphrased.

## Problem Statement

Fake news detection models are often evaluated on clean benchmark datasets. However, in real-world online environments, misinformation can be rewritten, paraphrased, or reposted in different wording while keeping the same meaning.

This creates a key problem:

Can a fake news detection model remain reliable when the wording of a claim changes?

This project investigates that question by testing DistilBERT on both original and LLM-paraphrased political claims.

## Research Question

How resistant is a transformer-based fake news detector to LLM-generated paraphrases that preserve the original meaning, and can robustness be improved without significantly reducing performance on original claims?

## Dataset

The project uses the LIAR dataset, which contains short political claims with truthfulness labels.

The original labels were converted into binary classes:

- Fake: false, barely-true, pants-fire
- Reliable: half-true, mostly-true, true

Only claim text and labels were used for classification.

## Methodology

The project followed a structured deep learning and generative AI workflow:

1. Data sourcing
2. Text preprocessing
3. Exploratory data analysis
4. GPT-based paraphrase generation
5. Quality filtering of paraphrases
6. DistilBERT model training
7. Robustness evaluation

## Paraphrase Generation

LLM-generated paraphrases were created using GPT-4.1-mini through the OpenAI API.

The paraphrasing prompt was designed with strict rules:

- Preserve original meaning
- Preserve names, numbers, dates, and factual details
- Avoid adding new information
- Avoid speculative wording
- Change sentence structure
- Return only one paraphrased sentence

This ensured that the robustness test measured wording variation rather than factual changes.

## Models Evaluated

Three experimental stages were evaluated:

### Stage 0: Pretrained DistilBERT

A pretrained DistilBERT model was tested without task-specific fine-tuning.

### Stage 1: Fine-Tuned DistilBERT

DistilBERT was fine-tuned on the original LIAR training data.

### Stage 2: Robust DistilBERT

DistilBERT was trained using both original and paraphrased claims to improve prediction stability.

## Evaluation Metrics

The project used both classification and robustness metrics:

- Accuracy
- Macro F1-score
- Weighted F1-score
- Accuracy drop
- Macro F1 drop
- Flip rate

Flip rate measures how often the model changes its prediction when the same claim is paraphrased.

## Key Results

| Stage | Model | Accuracy | Macro F1 | Flip Rate |
|---|---|---:|---:|---:|
| Stage 0 | Pretrained DistilBERT | 0.5242 | 0.5229 | 24.87% |
| Stage 1 | Fine-Tuned DistilBERT | 0.6520 | 0.6351 | 13.64% |
| Stage 2 | Robust DistilBERT | 0.6451 | 0.6381 | 10.54% |

## Main Insight

Fine-tuning improved classification performance, but the model still showed prediction instability when claims were paraphrased.

The robust model slightly reduced clean-test accuracy but improved stability by lowering the flip rate from 13.64% to 10.54%.

This shows that paraphrase-based augmentation can make fake news detection models more reliable under LLM-generated wording variation.

## Exploratory Data Analysis

The EDA included:

- Binary label distribution
- Claim length distribution
- Top speakers
- Subject distribution
- Statement source distribution
- Word clouds for truthful and false claims
- Word frequency comparison between classes

The analysis showed that truthful and false claims often share similar vocabulary, making simple keyword-based classification insufficient.

## Tools and Technologies

- Python
- Google Colab
- OpenAI API
- GPT-4.1-mini
- DistilBERT
- Hugging Face Transformers
- PyTorch
- Pandas
- NumPy
- Matplotlib
- Seaborn
- WordCloud
- Scikit-learn

## Project Structure

```text
llm-paraphrase-fake-news-detection/
│
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
│
├── notebooks/
│   ├── 01_data_preprocessing_eda.ipynb
│   ├── 02_gpt_paraphrase_generation.ipynb
│   ├── 03_distilbert_training.ipynb
│   └── 04_robustness_evaluation.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── paraphrase_generation.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── utils.py
│
├── outputs/
│   ├── figures/
│   ├── metrics/
│   └── sample_predictions/
│
├── data/
│   └── sample/
│
└── docs/
    └── project_report.pdf