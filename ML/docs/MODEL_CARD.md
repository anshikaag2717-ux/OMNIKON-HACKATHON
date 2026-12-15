# Student Root: Dataset and Model Card

This document describes the data the dropout-risk model learns from, how that data is prepared, how the model is configured, and how well it performs. Numbers in the evaluation section are copied from `ML/reports/evaluation_report.json`, which `ML/train.py` generates; if they ever disagree, the JSON report is the source of truth.

---

## 1. Dataset

| Item | Value |
| ---- | ----- |
| File | `ML/DATA/student_dropout_dataset.csv` |
| Source | Kaggle, "Student Dropout Prediction Dataset" (meharshanali) |
| Rows | 10,000 (one per student, no duplicate rows, `Student_ID` unique) |
| Columns | 19 (1 identifier, 17 features, 1 target) |
| Target | `Dropout` (1 = dropped out, 0 = did not) |
| Class balance | 2,354 dropouts (23.54%), 7,646 non-dropouts (76.46%) |

### Columns

| Column | Type | Range / values | Missing | Used by model |
| ------ | ---- | -------------- | ------- | ------------- |
| `Student_ID` | integer | 1-10000 | 0 | **No** (identifier) |
| `Age` | number | 17.0-29.6 | 0 | Yes |
| `Gender` | category | Female, Male | 0 | Yes (removal planned for M1) |
| `Family_Income` | number | 25,000-316,601 | 500 | Yes |
| `Internet_Access` | category | Yes, No | 0 | Yes |
| `Study_Hours_per_Day` | number | 0.5-8.98 | 500 | Yes |
| `Attendance_Rate` | number (%) | 38.2-100 | 0 | Yes |
| `Assignment_Delay_Days` | integer | 0-8 | 0 | Yes |
| `Travel_Time_Minutes` | number | 5-74.9 | 0 | Yes |
| `Part_Time_Job` | category | Yes, No | 0 | Yes |
| `Scholarship` | category | Yes, No | 0 | Yes |
| `Stress_Index` | number | 1-10 | 500 | Yes |
| `GPA` | number | 0-4 | 0 | Yes |
| `Semester_GPA` | number | 0-4 | 0 | Yes |
| `CGPA` | number | 0-4 | 0 | Yes |
| `Semester` | category | Year 1, Year 2, Year 3, Year 4 | 0 | Yes |
| `Department` | category | Arts, Business, CS, Engineering, Science | 0 | Yes |
| `Parental_Education` | category | High School, Bachelor, Master, PhD | 511 | Yes |
| `Dropout` | 0/1 | target | 0 | Target |

Ranges and counts come from `ML/eda.ipynb`.

### Known data limitations

* **GPA is on a 0-4 scale.** Inputs on a 10-point scale (common in Indian universities) are outside what the model has seen, and the API does not currently reject them.
* **`GPA`, `Semester_GPA` and `CGPA` are almost the same signal** (correlations 0.96-0.999). The model effectively uses `GPA` and gives the other two near-zero weight.
* **The data shows signs of being synthetic** (unverified; check the Kaggle page): 3,668 rows have `Family_Income` of exactly 25,000 (looks clipped to a minimum), categories are almost evenly balanced, and every column with missing values has a round 500-511 gaps whose dropout rate (22.6-25%) is close to the overall rate. Results may not transfer to real students.
* **No timestamps.** It cannot be confirmed that GPA, CGPA or stress were measured *before* a student dropped out. If they were recorded at or after dropout, the model is partly "predicting" something it has already seen.
* **Categories are fixed.** Departments, semesters and parental-education values outside the lists above are silently ignored by the encoder (all their one-hot columns become 0) rather than rejected.

---

## 2. Preprocessing

All preprocessing lives inside the saved scikit-learn `Pipeline`, so exactly the same steps run during training and during prediction.

| Step | Numeric features | Categorical features |
| ---- | ---------------- | -------------------- |
| Missing values | replaced by the training-split **median** | replaced by the training-split **most frequent** value |
| Transformation | `StandardScaler` (subtract mean, divide by standard deviation) | `OneHotEncoder(handle_unknown="ignore")`: one 0/1 column per category |

* Numeric features (10): Age, Family_Income, Study_Hours_per_Day, Attendance_Rate, Assignment_Delay_Days, Travel_Time_Minutes, Stress_Index, GPA, Semester_GPA, CGPA.
* Categorical features (7): Gender, Internet_Access, Part_Time_Job, Scholarship, Semester, Department, Parental_Education.
* After encoding the model sees **31 columns**.
* `Student_ID` is dropped.
* Imputation and scaling statistics are learned from the **training split only**, so no information from the test set leaks into preprocessing.

---

## 3. Data split

| Split | Rows | How |
| ----- | ---- | --- |
| Train | 8,000 | `train_test_split(test_size=0.2, stratify=Dropout, random_state=42)` |
| Test | 2,000 | the remaining 20%, used **once** for final evaluation |
| Validation (inside train) | 1,600 | a further 80/20 split of the training rows, used only to choose the decision threshold |

"Stratified" means the dropout rate is the same in every part (about 23.5%). The split fingerprint (SHA-256 of the sorted test `Student_ID`s) is stored in the evaluation report and checked by the tests.

---

## 4. Model configuration

| Setting | Value | What it means |
| ------- | ----- | ------------- |
| Algorithm | Logistic Regression (`lbfgs` solver) | a linear model: each feature gets a weight, and the weighted sum becomes a probability |
| `class_weight` | `"balanced"` | dropouts are weighted about 3x during training because they are the minority class. This raises recall, but also **inflates the probabilities** |
| `C` | 1.0 | default regularisation strength |
| `max_iter` | 1000 | |
| `random_state` | 42 | |

### Risk levels used by the API

| Model output | Risk level |
| ------------ | ---------- |
| < 0.40 | Low |
| 0.40 to < 0.60 | Medium |
| >= 0.60 | High |

The 0.60 cut-off was chosen in `training.ipynb` as the threshold with the best F1 score on the validation split. The 0.40 cut-off has no documented justification.

---

## 5. Evaluation

All numbers below were produced by `python ML/train.py` on the 2,000-student test split (471 dropouts), except where stated. Full detail, including the confusion matrices, validation threshold table, calibration table and coefficients, is in `ML/reports/evaluation_report.json`.

### Reproducibility

* Re-training with `train.py` gives the same model as the saved `models/dropout_model.joblib`: the largest difference in predicted probability across the test set is 3.6 x 10^-14 (floating-point rounding).
* Two runs of `train.py` produce identical reports (apart from the timestamp).
* The test metrics equal those printed in `training.ipynb`.

### Ranking quality (does the model put dropouts above non-dropouts?)

| Metric | Value | Meaning |
| ------ | ----- | ------- |
| ROC-AUC (test) | 0.8204 | 0.5 = random, 1.0 = perfect ranking |
| ROC-AUC, 5-fold CV on the training split | 0.8212 +/- 0.0097 | similar to the test value, so the result is stable |
| PR-AUC (test) | 0.5878 | a random model would score about 0.236 (the dropout rate) |
| **GPA-only baseline ROC-AUC** | **0.8018** | a model using only GPA. The other 16 features add about 0.02 |

### Decisions at the configured threshold (0.60)

| Metric | Value |
| ------ | ----- |
| Precision | 0.5308 (53% of flagged students actually dropped out) |
| Recall | 0.6582 (66% of dropouts were flagged; 34% were missed) |
| F1 | 0.5877 |
| Accuracy | 0.7825 (always predicting "no dropout" scores 0.7645) |
| Flagged students | 584 of 2,000 (29.2%) |
| Confusion matrix | 310 true positives, 274 false positives, 161 false negatives, 1,255 true negatives |

On the validation split, 0.60 had the highest F1 (0.599); `train.py` re-derives this and records it.

### Risk bands on the test split

| Band | Students | Actual dropouts | Observed dropout rate |
| ---- | -------- | --------------- | --------------------- |
| Low (< 0.40) | 1,039 | 79 | 7.6% |
| Medium (0.40-0.60) | 377 | 82 | 21.8% |
| High (>= 0.60) | 584 | 310 | 53.1% |

The Medium band's dropout rate (21.8%) is about the same as the overall rate (23.6%), so "Medium" currently carries little information.

### The model's "probabilities" are not real probabilities

Because of `class_weight="balanced"`, the model's outputs are too high:

* average model output on the test set: **0.418**, while the actual dropout rate is **0.236**
* students scored 0.9-1.0 dropped out **79%** of the time; students scored 0.5-0.6 dropped out **27%** of the time
* Brier score: 0.1743 (lower is better)

So "93.51% risk" in the API should be read as "very high relative risk", not "a 93.5% chance of dropping out". The project has decided to show a relative risk score instead (planned for M1).

---

## 6. Intended use and cautions

* **Intended use:** helping advisors decide which students to check in with first. The score is a prompt for a conversation, not a decision about a student.
* **Not intended for:** automatic decisions, penalties, admissions, or any use without a human reviewing the student's situation.
* **Sensitive features:** `Gender` is currently a model input and appears in explanations (for example "Male" listed as risk-reducing). It will be removed in M1.
* **Explanations** are coefficient x standardised value. They show which inputs pushed a score up or down relative to the average training student, not causes of dropout.
* **Data validity:** see "Known data limitations" above. The model has not been validated on real students from any institution.

---

## 7. How to reproduce

```bash
pip install -r ML/requirements.txt
python ML/train.py --require-match      # retrain, evaluate, compare with the saved model
pip install -r ML/requirements-dev.txt
python -m pytest ML/tests               # reproducibility and pipeline tests
```

Environment used: Python 3.14.3, scikit-learn 1.9.0, pandas 3.0.5, numpy 2.5.2, joblib 1.5.3.
