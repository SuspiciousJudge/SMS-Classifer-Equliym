# SMS Spam Detection — Complete Walkthrough

A step-by-step explanation of everything we did, why we did it, and what every term means.

---

## 1. Understanding the Problem

We are building a **binary text classifier** — a program that reads an SMS message (text) and decides one of two outcomes:

- **Ham** — the message is legitimate (not spam)
- **Spam** — the message is unsolicited / junk

This falls under **NLP (Natural Language Processing)**, the branch of AI that deals with human language. Specifically, it is a **supervised learning** problem: we have labeled examples (messages already tagged as spam or ham) and we train a model to learn patterns from them so it can label new, unseen messages.

### Key terminology

| Term | Meaning |
|------|---------|
| **Binary classification** | Predicting one of exactly two classes (spam vs ham) |
| **NLP** | Natural Language Processing — making machines understand text |
| **Supervised learning** | Learning from labeled data (input + correct answer) |
| **Feature** | A measurable property the model uses to make decisions (e.g. word frequency) |
| **Label / Target** | The correct answer we want the model to predict (spam or ham) |

---

## 2. The Dataset

**Source:** UCI SMS Spam Collection  
**Records:** 5,574 SMS messages  
**Format:** Tab-separated — each line has a label (`ham` or `spam`) followed by the message text

```
ham    Go until jurong point, crazy.. Available only in bugis...
spam   Free entry in 2 a wkly comp to win FA Cup final tkts...
```

### What we checked

1. **Shape** — 5,572 rows loaded (2 lines in the original file are metadata), 2 columns
2. **Labels** — only `ham` and `spam` exist, no typos or extra categories
3. **Empty messages** — 0 found (good, no missing data)
4. **Duplicates** — 403 exact duplicate (label + message) rows found

### Class imbalance

| Class | Count | Percentage |
|-------|-------|------------|
| Ham   | 4,825 | ~87% |
| Spam  | 747   | ~13% |

This is an **imbalanced dataset** — there are far more ham messages than spam. This matters because a model that always predicts "ham" would be 87% accurate but completely useless at catching spam. That is why we cannot rely on accuracy alone and must look at **precision**, **recall**, and **F1** (explained later).

---

## 3. Exploratory Data Analysis (EDA)

**EDA** is the process of examining and visualising data before building any model. The goal is to understand patterns, spot problems, and inform design decisions.

### What we explored

#### a) Class balance bar chart
We plotted how many messages belong to each class. This confirmed the ~87/13 imbalance.

#### b) Message length distribution
We calculated the character count of each message and plotted histograms by class:

- **Ham messages:** average ~71 characters, median 53 — short, casual texts
- **Spam messages:** average ~139 characters, median 149 — longer, packed with URLs, phone numbers, promotional language

**Finding 1:** Message length alone is a useful signal — spam tends to be longer.

**Finding 2:** The imbalance means we need metrics beyond accuracy.

#### c) Duplicate investigation

We checked for:
- **Exact duplicates** — same label + same text (403 found)
- **Conflicting duplicates** — same text but different labels (0 found)

### Terminology

| Term | Meaning |
|------|---------|
| **EDA** | Exploratory Data Analysis — understanding data before modelling |
| **Distribution** | How values are spread out (e.g. most ham messages are short, few are long) |
| **Median** | The middle value when data is sorted — less affected by extreme values than the mean |
| **Class imbalance** | One class has far more samples than the other |

---

## 4. Duplicate Handling Policy

**Decision:** Drop all exact duplicate (label + message) rows, keeping the first occurrence.

**Why this matters:**

When we split data into training and test sets, if the same message appears in both, the model has already memorised the answer during training. This is called **data leakage** — the model appears to perform well on the test set but would fail on truly new data.

By removing duplicates *before* splitting, we guarantee no identical message exists in both sets.

After deduplication: **5,169 rows** remain (403 dropped).

---

## 5. Preprocessing and Train/Test Split

### a) Label encoding

Machine learning models work with numbers, not text labels. We converted:
- `ham` → `0`
- `spam` → `1`

### b) Train/test split

We split the data into two parts:

| Set | Size | Purpose |
|-----|------|---------|
| **Training set** | 80% (4,135 messages) | Model learns from this |
| **Test set** | 20% (1,034 messages) | Final evaluation only — model never sees this during training |

We used **stratified splitting** (`stratify=y`), which ensures both sets have the same spam/ham ratio (~13% spam). Without stratification, random chance might put too many or too few spam messages in one set.

`random_state=42` makes the split reproducible — anyone running the code gets the same split.

### c) TF-IDF Vectorization (inside a Pipeline)

Models cannot read raw text. We need to convert text into numbers. **TF-IDF** (Term Frequency–Inverse Document Frequency) is the method we used.

#### How TF-IDF works, step by step:

**Step 1 — Term Frequency (TF):**
Count how often each word appears in a message, normalised by message length.

```
Message: "free free prize call"
TF("free") = 2/4 = 0.50
TF("prize") = 1/4 = 0.25
TF("call") = 1/4 = 0.25
```

**Step 2 — Inverse Document Frequency (IDF):**
Measure how rare a word is across ALL messages. Common words like "the" get low IDF; rare words like "prize" get high IDF.

```
IDF(word) = log(total messages / messages containing the word)
```

If "free" appears in 200 out of 4,000 messages: IDF = log(4000/200) = 3.0
If "the" appears in 3,500 out of 4,000 messages: IDF = log(4000/3500) = 0.13

**Step 3 — TF-IDF = TF × IDF:**
Words that are frequent in a specific message BUT rare across the corpus get the highest score. This highlights words that are distinctive and useful for classification.

#### Why TF-IDF inside a Pipeline?

A **Pipeline** chains preprocessing and modelling into a single object:

```
Pipeline: [TfidfVectorizer] → [Classifier]
```

This is critical because TF-IDF must be **fitted only on training data**. If we fit TF-IDF on the full dataset (train + test), the vocabulary and IDF weights would include information from test messages — this is data leakage.

The Pipeline ensures that during cross-validation, TF-IDF is re-fitted on each training fold alone.

#### TF-IDF parameters we used

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `stop_words="english"` | Remove common English words ("the", "is", "and") that add noise |
| `max_df=0.95` | Ignore words appearing in >95% of messages (too common to be useful) |
| `min_df=2` | Ignore words appearing in fewer than 2 messages (too rare, possibly typos) |

### Terminology

| Term | Meaning |
|------|---------|
| **Train/test split** | Dividing data so the model trains on one part and is evaluated on the other |
| **Stratified split** | Preserving class proportions in both train and test sets |
| **TF-IDF** | A scoring method that rates words by how important they are to a specific document within a collection |
| **Vocabulary** | The set of all unique words the vectorizer knows about |
| **Pipeline** | A chain of processing steps treated as a single unit — fit and predict flow through all steps |
| **Data leakage** | When information from the test set accidentally influences training, inflating performance |
| **random_state** | A seed that makes random operations reproducible |

---

## 6. The Special Reasoning Question

> *Why can fitting TF-IDF before train/test splitting inflate test performance even if the model never sees test labels?*

Even though the model never sees the labels (spam/ham) of test messages, fitting TF-IDF on the full dataset leaks information in three ways:

1. **IDF leakage:** IDF weights reflect word rarity across ALL documents, including test ones. The model implicitly knows the test set's word distribution.

2. **Vocabulary leakage:** Words that only exist in the test set become part of the vocabulary. The model can use these words as features, which it wouldn't have if TF-IDF was fitted on training data alone.

3. **Distribution shift:** A word rare in training but common in test gets a different IDF than it deserves. The model's understanding of word importance is distorted.

**Result:** Test metrics look better than they should. On truly unseen data, performance would be lower.

**Our solution:** TF-IDF lives inside a Pipeline, so it is always fitted on training data only.

---

## 7. Model Development

We trained three models, each representing a different level of complexity:

### a) DummyClassifier (baseline)

**What it does:** Makes random predictions based on class frequencies. It doesn't learn anything from the text.

**Why we use it:** To establish a "floor". Any real model must beat this. If a model performs similarly to Dummy, it hasn't learned anything meaningful.

With strategy `"stratified"`, it predicts spam ~13% of the time (matching the data ratio), giving ~87% accuracy but terrible spam detection.

### b) MultinomialNB (Multinomial Naive Bayes)

**What it does:** A probabilistic classifier based on **Bayes' theorem**. It calculates:

```
P(spam | words in message) ∝ P(words | spam) × P(spam)
```

In plain English: "Given the words in this message, what's the probability it's spam?"

**"Naive" assumption:** It assumes all words are independent of each other. "Free" and "prize" appearing together is treated the same as them appearing separately. This is technically wrong (spam words do cluster), but it works surprisingly well in practice for text classification.

**"Multinomial":** It models word counts/frequencies (as opposed to just word presence), which pairs well with TF-IDF.

**Why it works well for spam:** Spam has very distinctive vocabulary (free, win, prize, call, claim, urgent). NB learns that these words have high probability under the spam class.

### c) LogisticRegression

**What it does:** Finds a linear boundary in the TF-IDF feature space that separates spam from ham. Each word gets a **weight** (coefficient): positive weights push toward spam, negative weights push toward ham. The weighted sum passes through a **sigmoid function** that outputs a probability between 0 and 1.

```
P(spam) = sigmoid(w1×tfidf_free + w2×tfidf_win + w3×tfidf_hello + ... + bias)
```

**"Logistic":** Refers to the logistic (sigmoid) function that converts a raw score into a probability.

**"Regression":** A misnomer — it is actually used for classification, but the underlying math involves regression to estimate probabilities.

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `max_iter=1000` | Maximum optimisation steps (ensures convergence) |
| `C=1.0` | Regularisation strength — controls overfitting (default balance) |

### Terminology

| Term | Meaning |
|------|---------|
| **Baseline** | A simple model used as a reference point — real models must beat it |
| **Bayes' theorem** | A formula for updating probabilities given new evidence |
| **Naive Bayes** | A classifier that applies Bayes' theorem assuming features are independent |
| **Logistic Regression** | A linear model that outputs class probabilities via the sigmoid function |
| **Sigmoid function** | Maps any real number to a value between 0 and 1 (used as probability) |
| **Coefficient / Weight** | How much influence a feature has on the prediction |
| **Regularisation** | A technique to prevent overfitting by penalising large weights |
| **Overfitting** | When a model memorises training data but fails on new data |

---

## 8. Cross-Validation

Instead of evaluating on a single train/test split, we used **5-fold Stratified Cross-Validation** on the training set:

### How it works:

1. The training data (4,135 messages) is split into 5 equal parts (called **folds**)
2. The model trains on 4 folds and tests on the 1 remaining fold
3. This repeats 5 times, each fold taking a turn as the test fold
4. Results are averaged across all 5 runs

```
Fold 1: [TEST] [train] [train] [train] [train]  → scores₁
Fold 2: [train] [TEST] [train] [train] [train]  → scores₂
Fold 3: [train] [train] [TEST] [train] [train]  → scores₃
Fold 4: [train] [train] [train] [TEST] [train]  → scores₄
Fold 5: [train] [train] [train] [train] [TEST]  → scores₅
                                                    ↓
                                              Average = final CV score
```

**"Stratified"** means each fold preserves the ~87/13 ham/spam ratio.

**Why cross-validation?**
- A single split might be lucky or unlucky — CV gives a more reliable estimate
- It uses all data for both training and validation (every sample is tested exactly once)
- The standard deviation across folds tells you how stable the model is

### CV Results

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| DummyClassifier | 0.7703 | 0.1246 | 0.1362 | 0.1301 |
| MultinomialNB | 0.9741 | 0.9929 | 0.8008 | 0.8865 |
| LogisticRegression | 0.9582 | 0.9800 | 0.6822 | 0.8035 |

**Winner: MultinomialNB** — highest F1 score for the spam class.

### Terminology

| Term | Meaning |
|------|---------|
| **Cross-validation (CV)** | Repeatedly splitting data into train/validation sets to get robust performance estimates |
| **K-fold** | Splitting data into K parts and rotating which one is used for validation |
| **Fold** | One of the K subsets of data |
| **Stratified** | Maintaining class proportions in each fold |
| **Variance** | How much results change across different splits — lower is better |

---

## 9. Evaluation Metrics — What They Mean

For spam detection, accuracy alone is misleading. Here are the metrics that matter:

### Confusion Matrix

A 2×2 table showing all prediction outcomes:

```
                    Predicted Ham    Predicted Spam
Actual Ham              TN               FP
Actual Spam             FN               TP
```

| Cell | Name | Meaning | Example |
|------|------|---------|---------|
| **TP** | True Positive | Spam correctly caught | "Win a prize!" → predicted spam ✓ |
| **TN** | True Negative | Ham correctly passed | "See you at 5" → predicted ham ✓ |
| **FP** | False Positive | Ham wrongly blocked | "Free tonight?" → predicted spam ✗ |
| **FN** | False Negative | Spam wrongly allowed | Sneaky spam → predicted ham ✗ |

### Our test-set confusion matrix (optimized model):

```
                  Predicted Ham    Predicted Spam
Actual Ham            898               5
Actual Spam             4             127
```

- **5 false positives** — 5 legitimate messages were incorrectly blocked
- **4 false negatives** — 4 spam messages slipped through

(Baseline MultinomialNB had 0 FP and 25 FN for comparison.)

### Accuracy

```
Accuracy = (TP + TN) / Total = (127 + 898) / 1034 = 0.9913
```

The percentage of all predictions that were correct. Misleading with imbalanced data — a "predict all ham" model scores 87%.

### Precision (spam class)

```
Precision = TP / (TP + FP) = 127 / (127 + 5) = 0.9621
```

"Of all messages the model called spam, how many were actually spam?"

**High precision = few false alarms.** Our optimized model achieved 96.2% precision — slightly lower than the baseline's 100% because the lowered threshold flags a few more borderline messages.

### Recall (spam class)

```
Recall = TP / (TP + FN) = 127 / (127 + 4) = 0.9695
```

"Of all actual spam messages, how many did the model catch?"

**High recall = few missed spam.** Our optimized model caught 97% of spam, missing only 4 messages — up from 81% in the baseline.

### F1 Score

```
F1 = 2 × (Precision × Recall) / (Precision + Recall) = 2 × (0.962 × 0.970) / (0.962 + 0.970) = 0.9658
```

The **harmonic mean** of precision and recall. It balances both — you can't get a high F1 by being good at just one. It's the single best number for evaluating performance on the minority class.

### The Precision–Recall Trade-off

Precision and recall pull in opposite directions:

- **Raise the threshold** (require higher confidence to call something spam) → precision goes up, recall goes down (fewer predictions, but more confident ones)
- **Lower the threshold** → recall goes up, precision goes down (catch more spam, but also block more ham)

The **precision-recall curve** we plotted shows this trade-off visually. The area under it (**Average Precision**) summarises overall performance.

### Which matters more for spam detection?

**It depends on the deployment context.** Blocking a legitimate message (false positive) is generally worse than letting spam through (false negative). However, missing too many spam messages also degrades user trust.

Our optimized model strikes a balance: 96.2% precision with 97.0% recall. The 5 false positives are an acceptable trade-off for catching 21 more spam messages than the baseline (127 vs 106). The classification threshold can be adjusted post-deployment to shift this balance.

### Terminology

| Term | Meaning |
|------|---------|
| **Confusion matrix** | A table showing TP, TN, FP, FN counts |
| **True Positive (TP)** | Correctly identified positive (spam caught) |
| **True Negative (TN)** | Correctly identified negative (ham passed) |
| **False Positive (FP)** | Negative incorrectly called positive (ham blocked) |
| **False Negative (FN)** | Positive incorrectly called negative (spam missed) |
| **Precision** | Of predicted positives, how many are correct |
| **Recall / Sensitivity** | Of actual positives, how many were found |
| **F1 Score** | Harmonic mean of precision and recall |
| **Threshold** | The probability cutoff for classifying as positive (default 0.5) |
| **Average Precision** | Area under the precision-recall curve |

---

## 10. Error Analysis

### False Positives (5 in the optimized model)

5 legitimate messages were incorrectly flagged as spam. This is because the optimized threshold (0.2125) is lower than the default 0.5 — the model flags messages as spam at lower confidence levels.

**Why this is acceptable:** The baseline had 0 FP but missed 25 spam. The optimized model trades 5 FP for catching 21 more spam, reducing total errors from 25 to 9.

### False Negatives (4 messages)

Only 4 spam messages were missed by the optimized model (down from 25 in the baseline). The remaining missed spam tends to use conversational language that closely mimics legitimate messages, making detection inherently difficult.

**Pattern:** The missed spam disguises promotional content as friendly or follow-up messages, lacking the obvious spam keywords (FREE, WINNER, URGENT) that the TF-IDF features pick up most easily.

---

## 11. Optimization — From Baseline to Final Model

The baseline MultinomialNB (F1=0.8945) was a strong start, but we systematically improved it through five optimization steps:

### Step 1: NB alpha tuning

The `alpha` parameter controls Laplace smoothing in Naive Bayes. We tested values from 0.01 to 1.0. The best alpha gave a marginal improvement — NB was near its ceiling.

### Step 2: Enhanced TF-IDF

We added two settings to the TF-IDF vectorizer:
- **`ngram_range=(1, 2)`** — Include bigrams (two-word phrases like "free prize", "call now") alongside single words. Bigrams capture spam-specific phrases.
- **`sublinear_tf=True`** — Apply `1 + log(TF)` instead of raw TF. This dampens the impact of very frequent words, giving rare-but-important words more influence.

### Step 3: Stronger classifiers

We tested **LinearSVC** (Support Vector Machine) — a classifier that finds the optimal hyperplane separating spam from ham in the high-dimensional TF-IDF space. SVM often outperforms NB on text classification when the feature space is rich.

**CalibratedClassifierCV** wraps LinearSVC to produce probability estimates (SVM natively outputs distances, not probabilities), enabling threshold tuning.

### Step 4: Feature engineering — TextFeatures

We created a custom sklearn transformer (`TextFeatures` in `features.py`) that extracts 10 hand-crafted numerical features from each message:

| Feature | Why it helps |
|---------|-------------|
| Message length | Spam is typically longer |
| Digit count | Spam contains phone numbers |
| Uppercase count | Spam uses ALL CAPS |
| Special character count | Spam has more punctuation/symbols |
| Has URL | Spam often includes links |
| Has phone number | Spam solicits calls |
| Exclamation marks | Spam uses ! for urgency |
| All-caps words | "FREE", "WINNER", "URGENT" |
| Upper ratio | Proportion of uppercase characters |
| Digit ratio | Proportion of digits |

These features were combined with TF-IDF via **FeatureUnion** — the model sees both word frequencies AND structural text properties.

### Step 5: Threshold optimization

Instead of using the default 0.5 threshold, we swept the precision-recall curve to find the threshold that maximises F1. The optimal threshold was **0.2125** — lower than default, meaning we classify as spam at lower confidence.

### Result

| Metric | Baseline (MultinomialNB) | Optimized (LinearSVC + features + threshold) |
|--------|--------------------------|----------------------------------------------|
| Accuracy | 0.9758 | **0.9913** |
| Precision | **1.0000** | 0.9621 |
| Recall | 0.8092 | **0.9695** |
| **F1** | 0.8945 | **0.9658** |
| Total errors | 25 | **9** |

The optimized model reduces total errors from 25 to 9 by catching 21 more spam at the cost of 5 false positives.

### Terminology

| Term | Meaning |
|------|---------|
| **SVM (Support Vector Machine)** | A classifier that finds the optimal boundary between classes |
| **LinearSVC** | A linear SVM optimised for speed on large feature spaces |
| **CalibratedClassifierCV** | Wraps a classifier to produce calibrated probability estimates |
| **FeatureUnion** | Combines multiple feature extraction methods into a single feature matrix |
| **Feature engineering** | Creating new input features from raw data to improve model performance |
| **Threshold optimization** | Choosing the classification cutoff to maximise a specific metric |
| **Bigrams** | Two-word phrases used as features (e.g. "free prize") |
| **Sublinear TF** | A dampening function applied to term frequency: `1 + log(TF)` |

---

## 12. The Pipeline — Tying It All Together

The final model is a **scikit-learn Pipeline** object with **FeatureUnion**:

```
Pipeline
  ├── Step 1: FeatureUnion (runs in parallel, concatenates outputs)
  │     ├── Branch A: TfidfVectorizer
  │     │     Converts raw text → TF-IDF matrix (~20,000 features with bigrams)
  │     │
  │     └── Branch B: TextFeatures → StandardScaler
  │           Extracts 10 hand-crafted features, then scales to zero-mean unit-variance
  │
  └── Step 2: CalibratedClassifierCV(LinearSVC)
        Takes concatenated features → outputs calibrated probability
```

### Why a Pipeline is essential

1. **No leakage:** TF-IDF and scaling are always fitted on training data only
2. **Single object:** One `.fit()`, one `.predict()` — no manual step chaining
3. **Serialisable:** Save and load the entire workflow with one file
4. **CV-safe:** During cross-validation, each fold re-fits everything from scratch

### How prediction flows

```
"Win a free prize!"
        │
        ├── TfidfVectorizer.transform()
        │   → [0, 0, ..., 0.42, ..., 0.38, ...]   (sparse vector, ~20K dims)
        │
        ├── TextFeatures.transform()
        │   → [19, 0, 1, 1, 0, 0, 1, 1, 0.05, 0.0]  (10 features)
        │   → StandardScaler → [-0.8, -0.5, ...]       (scaled)
        │
        ├── FeatureUnion: concatenate both
        │
        ▼
   CalibratedClassifierCV(LinearSVC).predict_proba()
   → P(ham) = 0.05,  P(spam) = 0.95
        │
        ▼
   Threshold (0.2125): P(spam) ≥ 0.2125 → Label: SPAM
```

---

## 13. Model Serialization

**Serialization** means saving a trained model to a file so it can be reloaded later without retraining.

We used **joblib** (a Python library optimised for saving large numpy arrays, which sklearn models contain internally). The model is saved as a **dictionary** containing both the pipeline and the optimal threshold:

```python
joblib.dump({"pipeline": pipeline, "threshold": 0.2125}, "model.joblib")

# Loading:
artifact = joblib.load("model.joblib")
pipeline = artifact["pipeline"]
threshold = artifact["threshold"]
```

The saved file (`model.joblib`) contains:
- The fitted TF-IDF vocabulary and IDF weights (with bigram features)
- The trained LinearSVC weights and CalibratedClassifierCV calibration
- The TextFeatures transformer and StandardScaler parameters
- The optimal classification threshold (0.2125)
- All hyperparameters

**Why a dict?** Because our threshold is not 0.5, we need to store it alongside the pipeline. The dict format makes inference code explicit about the threshold being used.

**Important:** Since the pipeline uses a custom `TextFeatures` class, `features.py` must be importable when loading the model. Python's pickle serialization stores the module path of custom classes.

### Terminology

| Term | Meaning |
|------|---------|
| **Serialization** | Converting an in-memory object to a file (and back) |
| **joblib** | A Python library for efficient serialization of numpy/sklearn objects |
| **Pickle** | Python's built-in serialization; joblib is preferred for sklearn models |

---

## 14. Inference — predict.py

**Inference** is the act of using a trained model to make predictions on new data.

`predict.py` does exactly this:

```
python predict.py "Congratulations! You won a free prize!"
```

```
Message:    Congratulations! You won a free prize!
Label:      SPAM
P(spam):    0.9688
Threshold:  0.2125
```

The script loads the dict from `model.joblib`, extracts both the pipeline and threshold, and classifies based on `P(spam) >= threshold` rather than the default 0.5.

### What it handles

| Input | Behaviour |
|-------|-----------|
| Normal text | Returns spam/ham label + probabilities + threshold |
| Empty string `""` | Returns error message, exits gracefully |
| Non-string input | Returns type error message |
| No argument | Enters interactive mode (prompts for input) |

---

## 15. The FastAPI Application — app.py

For the bonus task, we built a web application using **FastAPI**:

### What is FastAPI?

A modern Python web framework for building APIs. It is:
- **Fast** — built on async Python, very high performance
- **Auto-documented** — generates Swagger UI at `/docs` automatically
- **Type-safe** — uses Pydantic models for request/response validation

### Our endpoints

| Method | URL | Purpose |
|--------|-----|---------|
| `GET /` | Web UI — a page with a text box, classify button, and probability bars |
| `POST /predict` | JSON API — accepts `{"message": "..."}`, returns label + probabilities |
| `GET /docs` | Auto-generated Swagger documentation |

### How the API works internally

```
Client sends POST /predict with {"message": "Win a free prize!"}
        │
        ▼
   Pydantic validates the request (must have a "message" string field)
        │
        ▼
   model.predict() and model.predict_proba() run on the message
        │
        ▼
   Response: {"message": "...", "label": "spam", "probability_ham": 0.08, "probability_spam": 0.92}
```

### The Web UI

The UI is a single HTML page served by FastAPI. It uses:
- **Vanilla JavaScript** (no frameworks) to call the `/predict` endpoint via `fetch()`
- **CSS animations** for the result card appearing
- **Probability bars** that visually show the model's confidence
- **Example buttons** to quickly test with pre-written messages

### Terminology

| Term | Meaning |
|------|---------|
| **API** | Application Programming Interface — a way for programs to communicate |
| **REST API** | An API that uses HTTP methods (GET, POST, etc.) and JSON |
| **Endpoint** | A specific URL that accepts requests (e.g. `/predict`) |
| **FastAPI** | A Python web framework for building APIs |
| **Pydantic** | A data validation library — ensures requests have the right structure |
| **Swagger** | An auto-generated documentation page for testing APIs |
| **JSON** | JavaScript Object Notation — a text format for structured data |

---

## 16. Complete File Map

| File | Purpose |
|------|---------|
| `SMSSpamCollection` | Raw dataset (tab-delimited text) |
| `training.ipynb` | Jupyter notebook — full training pipeline with outputs and figures |
| `train.py` | Python script version of the training pipeline |
| `predict.py` | CLI inference script |
| `app.py` | FastAPI web application with UI and API |
| `features.py` | Shared TextFeatures transformer (required for model loading) |
| `optimize.py` | Systematic optimization script (5 experiments) |
| `model.joblib` | Saved pipeline + threshold dict |
| `requirements.txt` | Python dependencies |
| `README.md` | Project documentation |
| `learn.md` | This file — the full walkthrough |
| `figures/` | All generated plots |

---

## 17. Summary — The Full Journey

```
Raw SMS text data (5,574 messages)
        │
        ▼
   [EDA] Explore class balance, lengths, duplicates
        │
        ▼
   [Dedup] Remove 403 exact duplicates → 5,169 messages
        │
        ▼
   [Split] 80/20 stratified split → 4,135 train / 1,034 test
        │
        ▼
   [Baselines] TfidfVectorizer → Classifier (Pipeline)
        │
        ▼
   [CV] 5-fold cross-validation on training set
   ├── DummyClassifier      → F1: 0.13 (baseline)
   ├── MultinomialNB        → F1: 0.89 (best baseline)
   └── LogisticRegression   → F1: 0.80
        │
        ▼
   [Optimize] Systematic improvement
   ├── NB alpha tuning
   ├── Enhanced TF-IDF (bigrams + sublinear TF)
   ├── LinearSVC + CalibratedClassifierCV
   ├── Feature engineering (TextFeatures — 10 hand-crafted features)
   └── Threshold optimization (0.5 → 0.2125)
        │
        ▼
   [Evaluate] Final test: Accuracy 99.1%, Precision 96.2%, Recall 97.0%, F1 96.6%
   (Improvement: 25 errors → 9 errors)
        │
        ▼
   [Save] joblib.dump → model.joblib (pipeline + threshold dict)
        │
        ▼
   [Serve] predict.py (CLI) + app.py (FastAPI web UI + API)
```

Every step was designed to be **leakage-safe** (no test data touched during training), **reproducible** (fixed random seeds), and **defensible** (every decision has a stated reason).
