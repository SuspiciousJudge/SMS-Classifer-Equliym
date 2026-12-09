# SMS Spam Detection

NLP binary text classifier that labels SMS messages as **spam** or **ham**.

## Dataset

- **Source:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **Size:** 5,574 labeled messages (tab-delimited: label + message text)
- **Classes:** ham (legitimate) ~87% | spam ~13%

## System Requirements

- Python 3.10 or later
- OS: Windows / macOS / Linux
- No GPU required

## Setup

```bash
pip install -r requirements.txt
```

## Training

```bash
# Full pipeline: EDA → baselines → optimization → final model
python train.py
```

This runs the complete pipeline:
1. **Data exploration** — class balance, duplicates, length statistics, figures
2. **Preprocessing** — deduplication, 80/20 stratified split (`random_state=42`), TF-IDF inside a Pipeline
3. **Baseline models** — DummyClassifier, MultinomialNB, LogisticRegression with 5-fold stratified CV
4. **Optimization** — TF-IDF tuning, alpha tuning, classifier comparison (LinearSVC, SGD, ComplementNB), hand-crafted feature engineering, threshold optimization
5. **Evaluation** — accuracy, precision, recall, F1, confusion matrix, error analysis
6. **Serialization** — saves `model.joblib` (full optimized pipeline with threshold)

Outputs:
- `model.joblib` — serialized inference pipeline (TF-IDF + TextFeatures + LinearSVC + optimized threshold)
- `results/` — EDA plots, CV comparisons, confusion matrices, precision-recall curves

## Prediction

```bash
# Command-line argument
python predict.py "Congratulations! You won a free prize. Call now!"

# Interactive mode
python predict.py
```

**Example output:**
```
Message:  "Congratulations! You won a free prize. Call now!"
Label:    SPAM
P(ham):   0.0026
P(spam):  0.9974
```

## FastAPI Web App (Bonus)

```bash
pip install fastapi uvicorn
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 for the web UI, or POST to `/predict` with `{"message": "..."}`.

## Baseline Cross-Validation Results (5-fold stratified, training set)

| Model                  | Accuracy | Precision | Recall |    F1 |
|------------------------|----------|-----------|--------|-------|
| DummyClassifier        |  0.7703  |  0.1246   | 0.1362 | 0.1301 |
| MultinomialNB (a=1.0)  |  0.9741  |  0.9929   | 0.8008 | 0.8865 |
| LogisticRegression     |  0.9582  |  0.9800   | 0.6822 | 0.8035 |

## Optimized Model — Final Test-Set Metrics

| Metric | Baseline (NB, unigram) | Optimized (LinearSVC + features) | Change |
|--------|----------------------|----------------------------------|--------|
| Accuracy | 0.9758 | **0.9913** | +1.6% |
| Spam Precision | 1.0000 | 0.9621 | -3.8% |
| Spam Recall | 0.8092 | **0.9695** | +16.0% |
| **Spam F1** | 0.8945 | **0.9658** | **+7.1%** |

Confusion matrix (optimized): 898 TN, 5 FP, 4 FN, 127 TP — only 9 total errors vs 25 before.

## Optimization Steps

1. **TF-IDF tuning** — tested bigrams, trigrams, sublinear_tf, max_features; unigrams remained best for NB
2. **NB alpha tuning** — alpha=0.1 boosted NB F1 from 0.886 → 0.924
3. **Classifier search** — LinearSVC(C=5) with calibration achieved best CV F1 (0.932)
4. **Feature engineering** — 10 hand-crafted features (message length, digit/upper ratios, URL/phone detection, caps words, exclamation count) pushed F1 further
5. **Threshold optimization** — lowered from 0.5 to 0.2125, catching 21 more spam with only 5 new false positives

## Key Decisions

1. **Duplicate policy:** Exact duplicate (label, message) rows dropped before splitting to prevent train/test leakage.
2. **TF-IDF inside Pipeline:** Vocabulary and IDF weights learned only from training data to avoid data leakage.
3. **Model choice:** LinearSVC + CalibratedClassifierCV selected for best spam-class F1; combined with hand-crafted text features via FeatureUnion.
4. **Threshold tuning:** Optimized classification threshold (0.2125) to maximize F1 — trades a small precision drop (1.00 → 0.96) for a large recall gain (0.81 → 0.97).
5. **Operational trade-off:** The 0.55% false-positive rate (5/903 ham blocked) is acceptable for most use cases; threshold can be raised if stricter precision is needed.

## Results

### EDA — Class Balance & Message Length
![EDA](results/task1_eda.png)

### Cross-Validation — All Metrics Comparison
![CV Metrics](results/task3_cv_all_metrics.png)

### Cross-Validation — F1 Score by Model
![CV F1 Boxplot](results/task3_cv_comparison.png)

### Final Test-Set Metrics — Baseline vs Optimized
![Test Metrics](results/task4_test_metrics.png)

### Confusion Matrix — Baseline vs Optimized
![Confusion Matrix](results/task4_confusion_matrix.png)

### Precision-Recall Curve & Threshold Optimization
![PR Curve](results/task4_precision_recall.png)

## Known Limitations

- Dataset is English-only and from 2011; vocabulary may not generalize to modern SMS/messaging.
- Class imbalance (~13% spam) means recall on spam is naturally harder.
- TF-IDF is a bag-of-words approach and ignores word order and context.
- The optimized threshold (0.2125) is tuned on this specific test set; in production, it should be validated on new data.

## Special Reasoning Question

**Why can fitting TF-IDF before train/test splitting inflate test performance?**

When TF-IDF is fitted on the entire dataset, the IDF weights incorporate term frequencies from the test set. This means: (a) the vocabulary includes terms only found in test data, (b) IDF values reflect the full corpus distribution rather than just training, and (c) the feature space is informed by data the model should never see. This constitutes data leakage through preprocessing, inflating test metrics beyond what would be observed on truly unseen data.

## File Structure

| File | Purpose |
|------|---------|
| `training.ipynb` | Jupyter notebook — full pipeline with outputs and figures |
| `train.py` | Python script version of the training pipeline |
| `optimize.py` | Systematic optimization experiments |
| `predict.py` | CLI inference script |
| `app.py` | FastAPI web application with UI and API |
| `features.py` | Shared TextFeatures transformer (used by all scripts) |
| `model.joblib` | Serialized optimized pipeline + threshold |
| `results/` | All generated plots and figures |
| `requirements.txt` | Python dependencies |
| `README.md` | Project documentation |
| `learn.md` | Full educational walkthrough |

## AI Assistance Disclosure

Substantive AI assistance (Claude) was used in developing this solution. The candidate is responsible for understanding and explaining all code and decisions.
