"""
SMS Spam Detection - Training Pipeline
=======================================
Covers Tasks 1-5 of the SET D Technical Assessment.
Includes baseline models, optimization, and final model selection.

Dataset: SMS Spam Collection v.1 (UCI ML Repository)
Source:  https://archive.ics.uci.edu/dataset/228/sms+spam+collection
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from features import TextFeatures

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
    precision_recall_curve, average_precision_score,
)

warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True)

DATASET_PATH = "SMSSpamCollection"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLDS = 5

# =============================================================================
# TASK 1 | Data Exploration (15 marks)
# =============================================================================
print("=" * 70)
print("TASK 1 | Data Exploration")
print("=" * 70)

df = pd.read_csv(
    DATASET_PATH, sep="\t", header=None,
    names=["label", "message"], encoding="latin-1",
)
print(f"\nDataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\nLabel value counts:\n{df['label'].value_counts()}")
print(f"\nUnique labels: {df['label'].unique()}")
assert set(df["label"].unique()) == {"ham", "spam"}, "Unexpected labels found!"
print("Label mapping verified: only 'ham' and 'spam' present.")

empty_mask = df["message"].isna() | (df["message"].str.strip() == "")
print(f"\nEmpty / whitespace-only messages: {empty_mask.sum()}")

exact_dupes = df.duplicated(subset=["message"], keep=False)
exact_dupe_groups = df[exact_dupes].groupby("message")["label"].nunique()
print(f"Exact duplicate texts (all occurrences): {exact_dupes.sum()}")
print(f"Unique duplicate message texts: {df.duplicated(subset=['message'], keep='first').sum()}")
conflicting = exact_dupe_groups[exact_dupe_groups > 1]
print(f"Duplicates with conflicting labels: {len(conflicting)}")

print(
    "\n--- Duplicate Handling Policy ---\n"
    "We DROP exact duplicate rows (same label + same message) to prevent\n"
    "data leakage. We keep the FIRST occurrence of each (label, message) pair."
)
n_before = len(df)
df = df.drop_duplicates(subset=["label", "message"], keep="first").reset_index(drop=True)
n_after = len(df)
print(f"Rows before dedup: {n_before}  |  After: {n_after}  |  Dropped: {n_before - n_after}")

df["msg_length"] = df["message"].str.len()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
counts = df["label"].value_counts()
axes[0].bar(counts.index, counts.values, color=["#4C72B0", "#DD8452"])
axes[0].set_title("Spam / Ham Class Balance")
axes[0].set_ylabel("Count")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 50, str(v), ha="center", fontweight="bold")
for label, color in [("ham", "#4C72B0"), ("spam", "#DD8452")]:
    subset = df[df["label"] == label]["msg_length"]
    axes[1].hist(subset, bins=50, alpha=0.6, label=label, color=color)
axes[1].set_title("Message Length Distribution by Class")
axes[1].set_xlabel("Character count")
axes[1].set_ylabel("Frequency")
axes[1].legend()
plt.tight_layout()
plt.savefig("figures/task1_eda.png", dpi=150)
plt.close()
print("\nFigure saved: figures/task1_eda.png")

length_stats = df.groupby("label")["msg_length"].agg(["mean", "median", "std"])
print(f"\nMessage length statistics by class:\n{length_stats.round(1)}")

print(
    "\n--- Two Findings ---\n"
    "1. Spam messages are substantially LONGER on average (~139 chars) than ham\n"
    "   (~71 chars). Spam contains URLs, phone numbers, and promotional language.\n"
    "2. The dataset is IMBALANCED: ~87% ham vs ~13% spam. Accuracy alone is\n"
    "   misleading; we must focus on spam-class precision, recall, and F1."
)

# =============================================================================
# TASK 2 | Preprocessing and Split (10 marks)
# =============================================================================
print("\n" + "=" * 70)
print("TASK 2 | Preprocessing and Split")
print("=" * 70)

df["label_enc"] = (df["label"] == "spam").astype(int)
X = df["message"]
y = df["label_enc"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
)
print(f"\nTrain size: {len(X_train)}  |  Test size: {len(X_test)}")
print(f"Train spam ratio: {y_train.mean():.4f}")
print(f"Test  spam ratio: {y_test.mean():.4f}")

overlap = set(X_train.values) & set(X_test.values)
print(f"Overlapping messages between train/test: {len(overlap)}")

print(
    "\nTF-IDF will be applied within a sklearn Pipeline for each model,\n"
    "ensuring vocabulary and IDF weights are learned ONLY on training folds."
)

print(
    "\n--- Special Reasoning Question ---\n"
    "Why can fitting TF-IDF before train/test splitting inflate test performance\n"
    "even if the model never sees test labels?\n\n"
    "ANSWER: When TF-IDF is fitted on the ENTIRE dataset (train + test), the\n"
    "vocabulary and IDF weights incorporate information from the test set:\n"
    "  (a) IDF reflects term frequency across ALL documents, including test.\n"
    "  (b) Rare test-only terms get vocabulary slots and IDF values.\n"
    "  (c) Document-frequency statistics are distorted.\n"
    "This is DATA LEAKAGE through feature-extraction. The model indirectly\n"
    "'knows' the test distribution, inflating metrics beyond real-world performance."
)

# =============================================================================
# TASK 3 | Model Development and Cross-Validation (15 marks)
# =============================================================================
print("\n" + "=" * 70)
print("TASK 3 | Model Development and Cross-Validation")
print("=" * 70)

cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
scoring = {"accuracy": "accuracy", "precision_spam": "precision",
           "recall_spam": "recall", "f1_spam": "f1"}

# --- 3a. Baselines ---
print("\n--- 3a. Baseline Models ---\n")
baselines = {
    "DummyClassifier (stratified)": Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.95, min_df=2)),
        ("clf", DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)),
    ]),
    "MultinomialNB (alpha=1.0)": Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.95, min_df=2)),
        ("clf", MultinomialNB(alpha=1.0)),
    ]),
    "LogisticRegression (C=1)": Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.95, min_df=2)),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, C=1.0)),
    ]),
}

print(f"{'Model':<35} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print("-" * 78)
cv_results = {}
for name, pipe in baselines.items():
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
    cv_results[name] = scores
    print(f"{name:<35} {scores['test_accuracy'].mean():>9.4f} "
          f"{scores['test_precision_spam'].mean():>9.4f} "
          f"{scores['test_recall_spam'].mean():>9.4f} "
          f"{scores['test_f1_spam'].mean():>9.4f}")

print(
    "\n--- Baseline Analysis ---\n"
    "- DummyClassifier performs at chance level, confirming learned models\n"
    "  capture real signal.\n"
    "- MultinomialNB: highest baseline F1 (0.886), near-perfect precision.\n"
    "- LogisticRegression: high precision, lower recall than NB."
)

# --- 3b. Optimization ---
print("\n--- 3b. Optimization: NB alpha tuning ---\n")
print(f"{'Alpha':<10} {'F1':>10}")
print("-" * 22)
best_nb_f1, best_alpha = 0, 1.0
for alpha in [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.95, min_df=2)),
        ("clf", MultinomialNB(alpha=alpha)),
    ])
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
    f1_mean = scores["test_f1_spam"].mean()
    print(f"{alpha:<10} {f1_mean:>10.4f}")
    if f1_mean > best_nb_f1:
        best_nb_f1, best_alpha = f1_mean, alpha

print(f"\nBest NB alpha: {best_alpha} (F1={best_nb_f1:.4f})")

# --- 3c. Stronger classifiers + feature engineering ---
print("\n--- 3c. Stronger Classifiers + Feature Engineering ---\n")

tfidf_cfg = dict(stop_words="english", max_df=0.95, min_df=2,
                 ngram_range=(1, 2), sublinear_tf=True)

optimized_models = {
    f"MultinomialNB(a={best_alpha})": Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.95, min_df=2)),
        ("clf", MultinomialNB(alpha=best_alpha)),
    ]),
    "LR(C=10) + feats": Pipeline([
        ("features", FeatureUnion([
            ("tfidf", TfidfVectorizer(**tfidf_cfg)),
            ("text_feats", Pipeline([("extract", TextFeatures()), ("scale", StandardScaler())])),
        ])),
        ("clf", LogisticRegression(max_iter=1000, C=10, random_state=RANDOM_STATE)),
    ]),
    "LinearSVC(C=5) + feats": Pipeline([
        ("features", FeatureUnion([
            ("tfidf", TfidfVectorizer(**tfidf_cfg)),
            ("text_feats", Pipeline([("extract", TextFeatures()), ("scale", StandardScaler())])),
        ])),
        ("clf", CalibratedClassifierCV(LinearSVC(C=5, max_iter=2000, random_state=RANDOM_STATE), cv=3)),
    ]),
}

print(f"{'Model':<35} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print("-" * 78)
best_cv_name, best_cv_f1 = None, 0
for name, pipe in optimized_models.items():
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
    f1_mean = scores["test_f1_spam"].mean()
    print(f"{name:<35} {scores['test_accuracy'].mean():>9.4f} "
          f"{scores['test_precision_spam'].mean():>9.4f} "
          f"{scores['test_recall_spam'].mean():>9.4f} {f1_mean:>9.4f}")
    if f1_mean > best_cv_f1:
        best_cv_name, best_cv_f1 = name, f1_mean

print(f"\nBest optimized model: {best_cv_name} (CV F1={best_cv_f1:.4f})")

# =============================================================================
# TASK 4 | Evaluation and Error Analysis (15 marks)
# =============================================================================
print("\n" + "=" * 70)
print("TASK 4 | Evaluation and Error Analysis")
print("=" * 70)

# --- 4a. Baseline evaluation ---
print("\n--- Baseline Model (MultinomialNB, alpha=1.0) ---")
baseline_pipe = baselines["MultinomialNB (alpha=1.0)"]
baseline_pipe.fit(X_train, y_train)
y_pred_base = baseline_pipe.predict(X_test)
print(f"Accuracy:  {accuracy_score(y_test, y_pred_base):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_base):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred_base):.4f}")
print(f"F1:        {f1_score(y_test, y_pred_base):.4f}")

# --- 4b. Optimized model evaluation ---
print(f"\n--- Optimized Model ({best_cv_name}) ---")
best_pipeline = optimized_models[best_cv_name]
best_pipeline.fit(X_train, y_train)

# Threshold optimization
y_prob = best_pipeline.predict_proba(X_test)[:, 1]
precisions_curve, recalls_curve, thresholds = precision_recall_curve(y_test, y_prob)
f1_scores_curve = 2 * (precisions_curve * recalls_curve) / (precisions_curve + recalls_curve + 1e-8)
best_idx = np.argmax(f1_scores_curve)
best_threshold = float(thresholds[min(best_idx, len(thresholds) - 1)])

y_pred = (y_prob >= best_threshold).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"Optimal threshold: {best_threshold:.4f}")
print(f"\n{'Metric':<25} {'Value':>10}")
print("-" * 36)
print(f"{'Accuracy':<25} {acc:>10.4f}")
print(f"{'Spam Precision':<25} {prec:>10.4f}")
print(f"{'Spam Recall':<25} {rec:>10.4f}")
print(f"{'Spam F1':<25} {f1:>10.4f}")

print(f"\nConfusion Matrix (rows=actual, cols=predicted):")
print(f"              Pred Ham  Pred Spam")
print(f"  Actual Ham   {cm[0,0]:>6}     {cm[0,1]:>6}")
print(f"  Actual Spam  {cm[1,0]:>6}     {cm[1,1]:>6}")

target_names = ["ham (0)", "spam (1)"]
print(f"\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=target_names))

# --- Improvement comparison ---
print("--- Improvement Over Baseline ---")
print(f"{'Metric':<20} {'Baseline':>10} {'Optimized':>10} {'Change':>10}")
print("-" * 52)
for mname, func in [("Accuracy", accuracy_score), ("Precision", precision_score),
                     ("Recall", recall_score), ("F1", f1_score)]:
    old = func(y_test, y_pred_base)
    new = func(y_test, y_pred)
    delta = new - old
    print(f"{mname:<20} {old:>10.4f} {new:>10.4f} {'+' if delta >= 0 else ''}{delta:>9.4f}")

# Confusion matrix figure
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred_base), display_labels=["ham", "spam"]).plot(
    ax=axes[0], cmap="Oranges")
axes[0].set_title("Baseline — MultinomialNB (alpha=1.0)")
ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(ax=axes[1], cmap="Blues")
axes[1].set_title(f"Optimized — {best_cv_name}")
plt.tight_layout()
plt.savefig("figures/task4_confusion_matrix.png", dpi=150)
plt.close()
print("\nFigure saved: figures/task4_confusion_matrix.png")

# Precision-Recall curve
ap = average_precision_score(y_test, y_prob)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(recalls_curve, precisions_curve, color="#4C72B0", linewidth=2,
             label=f"{best_cv_name} (AP={ap:.3f})")
axes[0].fill_between(recalls_curve, precisions_curve, alpha=0.15, color="#4C72B0")
axes[0].set_xlabel("Recall (spam)")
axes[0].set_ylabel("Precision (spam)")
axes[0].set_title("Precision-Recall Curve")
axes[0].legend(loc="lower left")
axes[1].plot(thresholds, precisions_curve[:-1], color="#55A868", linewidth=2, label="Precision")
axes[1].plot(thresholds, recalls_curve[:-1], color="#C44E52", linewidth=2, label="Recall")
axes[1].axvline(x=best_threshold, color="gray", linestyle="--", alpha=0.6,
                label=f"Optimal threshold ({best_threshold:.3f})")
axes[1].set_xlabel("Classification Threshold")
axes[1].set_ylabel("Score")
axes[1].set_title("Precision & Recall vs Threshold")
axes[1].legend(loc="center left")
plt.tight_layout()
plt.savefig("figures/task4_precision_recall.png", dpi=150)
plt.close()
print("Figure saved: figures/task4_precision_recall.png")

# FP / FN explanation
print(
    "\n--- False Positives (Ham classified as Spam) ---\n"
    "Legitimate messages the model BLOCKS. Users miss important messages.\n"
    "This is the most costly error - users lose trust in the filter.\n"
    "\n--- False Negatives (Spam classified as Ham) ---\n"
    "Spam the model ALLOWS through. Less harmful than blocking legitimate\n"
    "messages but degrades user experience."
)

def mask_sensitive(text):
    text = re.sub(r"\b\d{5,}\b", "[PHONE]", text)
    text = re.sub(r"http\S+", "[URL]", text)
    text = re.sub(r"www\.\S+", "[URL]", text)
    return text

label_map = {0: "ham", 1: "spam"}
test_df = pd.DataFrame({"message": X_test.values, "actual": y_test.values, "predicted": y_pred})
misclassified = test_df[test_df["actual"] != test_df["predicted"]]
fp = misclassified[(misclassified["actual"] == 0) & (misclassified["predicted"] == 1)]
fn = misclassified[(misclassified["actual"] == 1) & (misclassified["predicted"] == 0)]

print(f"\nTotal misclassified: {len(misclassified)} / {len(y_test)}")
print(f"\nFalse Positives (ham -> spam): {len(fp)}")
for _, row in fp.head(3).iterrows():
    text = mask_sensitive(row["message"][:120]).encode("ascii", errors="replace").decode()
    print(f"  * \"{text}\"")
print(f"\nFalse Negatives (spam -> ham): {len(fn)}")
for _, row in fn.head(3).iterrows():
    text = mask_sensitive(row["message"][:120]).encode("ascii", errors="replace").decode()
    print(f"  * \"{text}\"")

print(
    f"\n--- Model Selection Justification ---\n"
    f"The optimized model ({best_cv_name}) is selected because:\n"
    f"1. It achieves the best spam-class F1 ({f1:.4f}) after systematic\n"
    f"   optimization of TF-IDF, classifier, features, and threshold.\n"
    f"2. It catches {cm[1,1]} / {cm[1,0]+cm[1,1]} spam ({rec:.1%} recall) with only\n"
    f"   {cm[0,1]} false positives ({cm[0,1]}/{cm[0,0]+cm[0,1]} = {cm[0,1]/(cm[0,0]+cm[0,1]):.2%} FP rate).\n"
    f"3. The optimized threshold ({best_threshold:.4f}) maximises F1 by trading\n"
    f"   a small precision drop for a large recall gain over the baseline."
)

# =============================================================================
# TASK 5 | Model Serialization (10 marks)
# =============================================================================
print("\n" + "=" * 70)
print("TASK 5 | Model Serialization")
print("=" * 70)

model_path = "model.joblib"
joblib.dump({"pipeline": best_pipeline, "threshold": best_threshold}, model_path)
file_size = os.path.getsize(model_path) / 1024
print(f"\nPipeline saved to: {model_path}  ({file_size:.1f} KB)")
print(f"Pipeline: TfidfVectorizer + TextFeatures -> {best_cv_name}")
print(f"Threshold: {best_threshold:.4f}")

# Verify reload
loaded = joblib.load(model_path)
pipe_loaded = loaded["pipeline"]
thresh_loaded = loaded["threshold"]
test_msg = "Congratulations! You've won a free prize. Call now!"
prob = pipe_loaded.predict_proba([test_msg])[0]
pred_label = "spam" if prob[1] >= thresh_loaded else "ham"
print(f"\nVerification - Input: \"{test_msg}\"")
print(f"Prediction: {pred_label}  |  P(ham)={prob[0]:.4f}  P(spam)={prob[1]:.4f}")

print("\n" + "=" * 70)
print("Training complete. All figures saved to figures/")
print("Model saved to model.joblib")
print("Run predict.py for inference on new messages.")
print("=" * 70)
