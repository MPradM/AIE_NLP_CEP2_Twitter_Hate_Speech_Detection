# AIE NLP Twitter Hate Speech Detection (`CEP2_Twitter_Hate_Speech_Detection`)

[![Framework](https://img.shields.io/badge/Framework-CRISP--DM%20%26%20TDSP-blue.svg)](#methodology--architecture)
[![Task](https://img.shields.io/badge/Task-Imbalanced%20Text%20Classification-orange.svg)](#results--model-comparison)
[![Python](https://img.shields.io/badge/Python-3.12-green.svg)](#reproducibility--setup)

End-to-end NLP capstone (`CEP2`) classifying racist and sexist tweets under severe class imbalance using regex and NLTK text cleaning, a 5,000-feature TF-IDF vector space, class-weighted Logistic Regression, and 4-fold `StratifiedKFold` `GridSearchCV` tuning over `C` and `penalty` (evaluated on recall and F1-score) under CRISP-DM and Microsoft TDSP standards.

---

## Executive Summary

Social-media moderation pipelines fail when evaluated by overall accuracy on skewed corpora. In `TwitterHate.csv` (`31,962` tweets, `7.01%` hate speech), an unadjusted baseline Logistic Regression classifier achieves `0.9507` test accuracy but misses ~67% of hate tweets (`recall_1 = 0.3281`). Applying balanced class weights and tuning regularization via 4-fold `StratifiedKFold` `GridSearchCV` (`scoring="recall"`) selects `{'C': 1.0, 'penalty': 'l2', 'solver': 'liblinear'}` (`0.7720` CV recall), raising held-out test `recall_1` to **`0.7902`** (`354/448` hate tweets caught) and `f1_1` to **`0.5935`** at `0.9241` accuracy.

---

## Dataset & Schema Notes

* **Source file:** `data/raw/TwitterHate.csv` (`31,962` rows × `3` columns: `id`, `label`, `tweet`; `0` missing values; `0` full-row duplicates; `2,432` duplicate tweet texts).
* **Class imbalance:** `label = 0` (non-hate): `29,720` (`92.99%`) vs. `label = 1` (hate): `2,242` (`7.01%`), a `13.26:1` ratio.
* **Stratified split (`80/20`, `random_state=42`):** Train `25,569` rows (`7.02%` hate) and Test `6,393` rows (`7.01%` hate).
* **Spec vs. assist-deck note:** The CSV and project brief use `label` and `tweet`, whereas Slide 9 of the assist slides mentions `toxic` and `comment_text`; code follows the CSV schema.
* **Data-hygiene caveat:** Duplicate tweet texts are retained in the split for strict CEP 2 task parity; deduplication and `@user` placeholder handling are documented as future experiments.

---

## Methodology & Architecture

Structured under **CRISP-DM** (domain-aligned tweet hygiene, imbalance diagnostics, recall-first tuning) and **Microsoft TDSP** (decoupled notebooks, reusable `src/` modules, persisted artifacts):

```text
CEP2_Twitter_Hate_Speech_Detection/
├── data/
│   ├── raw/                  # TwitterHate.csv (gitignored)
│   ├── interim/              # 01_eda_anchor.json, 02_modeling_results.json
│   └── processed/            # train_cleaned.csv, test_cleaned.csv
├── notebooks/
│   ├── 01_eda_tweet_cleaning.ipynb
│   └── 02_tfidf_logreg_tuning.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   └── evaluate.py
├── models/                   # tfidf_vectorizer_5k.joblib, logreg_hate_speech_best.joblib
├── outputs/
│   ├── figures/              # 01_class_imbalance.png, 02_tuned_logreg_cm.png
│   └── tables/               # 01_top_10_terms.csv, 02_logreg_comparison.csv
├── .gitignore
├── requirements.txt
└── README.md

Pipeline Stages (Tasks 1–15)
    - Cleaning & EDA (01_eda_tweet_cleaning.ipynb): Lowercasing, regex removal of @handles and URLs, # unwrapping while retaining terms, NLTK TweetTokenizer, English stopword removal, shorthand filtering (amp, rt), length-1 pruning, Counter top-10 term audit, and stratified 80/20 export.

    - Vectorization & Modeling (02_tfidf_logreg_tuning.ipynb): Train-only TfidfVectorizer(max_features=5000) ((25569, 5000) train, (6393, 5000) test), default LogisticRegression baseline, class_weight="balanced" refit, and 4-fold StratifiedKFold GridSearchCV (scoring="recall") over C and penalty.


Results & Model Comparison | Training Set Diagnostics (Tasks 9 & 11)

    Model: Baseline_LogReg (train)
    Accuracy: 0.9547
    Precision (1): 0.9466
    Recall (1): 0.3757
    F1 (1): 0.5379

    Model: Balanced_LogReg (train)
    Accuracy: 0.9450
    Precision (1): 0.5627
    Recall (1): 0.9682
    F1 (1): 0.7117

Held-Out Test Set Evaluation (6,393 Tweets — Task 15)

- Best GridSearchCV parameters (cv=4, scoring="recall"): {'C': 1.0, 'penalty': 'l2', 'solver': 'liblinear'} (CV recall_1: 0.7720).

    Model: Baseline_LogReg (test)
    Accuracy: 0.9507
    Precision (1): 0.9130
    Recall (1): 0.3281
    F1 (1): 0.4828

    Model: Balanced_LogReg (test)
    Accuracy: 0.9235
    Precision (1): 0.4726
    Recall (1): 0.7902
    F1 (1): 0.5915

    Model: Tuned_Balanced_LogReg (test)
    Accuracy: 0.9241
    Precision (1): 0.4752
    Recall (1): 0.7902
    F1 (1): 0.5935

Tuned Test Confusion Matrix (non_hate_0: 5,945 | hate_1: 448)

    True \ Predicted: 0 (Non-Hate)
    0 (Non-Hate): 5,554 (TN)
    1 (Hate): 391 (FP)
    Precision: 0.9834
    Recall: 0.9342
    F1-Score: 0.9582

    True \ Predicted: 1 (Hate)
    0 (Non-Hate): 94 (FN)
    1 (Hate): 354 (TP)
    Precision: 0.4752
    Recall: 0.7902
    F1-Score: 0.5935

    Macro avg F1: 0.7758 | Weighted avg F1: 0.9326

Trade-Offs, Limitations & Next Steps

    - Precision vs. recall: Catching 354/448 hate tweets (0.7902 recall) introduces 391 false positives (0.4752 precision). In production moderation, this suits a triage queue rather than automated deletion.

    - Next iterations: Calibrate decision thresholds on a validation split, test word + char n-gram TF-IDF features, and benchmark linear/transformer models against duplicate-free splits.
    
Reproducibility & Setup

    git clone [https://github.com/MPradM/AIE_NLP_CEP2_Twitter_Hate_Speech_Detection.git](https://github.com/MPradM/AIE_NLP_CEP2_Twitter_Hate_Speech_Detection.git)
    cd AIE_NLP_CEP2_Twitter_Hate_Speech_Detection
    pip install -r requirements.txt

Place TwitterHate.csv in data/raw/TwitterHate.csv, then execute notebooks/01_eda_tweet_cleaning.ipynb followed by notebooks/02_tfidf_logreg_tuning.ipynb (or run python -c "import src; print(src.__all__)" to verify package imports).

Quick Setup & Post-Install Notes

- NLTK data: After installing, run a one-time download for stopwords (and tokenizer data if your environment uses it):
        python -c "import nltk; nltk.download('stopwords', quiet=True)"

- Version pinning for reproducibility: Once local venv passes both notebooks, run pip freeze > requirements.lock.txt (optional) if you want exact transitive versions pinned alongside this clean direct-dependency file.

## Reproducibility & Setup

    ```bash
    git clone [https://github.com/MPradM/AIE_NLP_CEP2_Twitter_Hate_Speech_Detection.git](https://github.com/MPradM/AIE_NLP_CEP2_Twitter_Hate_Speech_Detection.git)

    cd AIE_NLP_CEP2_Twitter_Hate_Speech_Detection

    python -m venv .venv
    # Windows (PowerShell): .venv\Scripts\Activate.ps1
    # macOS/Linux: source .venv/bin/activate

    pip install -r requirements.txt

    python -c "import nltk; nltk.download('stopwords', quiet=True)"


Author: MPradM
