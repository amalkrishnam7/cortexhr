# Model Card — Chatbot Intent Classifier

## 1. Model Overview

**Model Name:** CortexHR Chatbot Intent Classifier  
**Model Version:** `chatbot-nlu-v1`  
**Model Type:** Natural Language Understanding (NLU) — Intent Classification  
**Task:** HR query intent classification  
**Framework:** Scikit-learn  
**Status:** Experimental / Internal Prototype

The chatbot is designed to understand employee HR-related questions by identifying the intent of a user's message. It combines machine-learning-based intent classification with FAQ responses and predefined direct replies for common conversational interactions.

The system supports HR-related queries involving policies, leave, attendance, payroll, employee information, benefits, and other workforce-related topics.

---

## 2. Intended Use

### Primary Intended Use
- Classify employee queries into predefined HR intents.
- Identify the type of HR information requested.
- Route questions to the corresponding FAQ or predefined response.
- Support employee self-service HR information retrieval.

### Out-of-Scope Uses
- Making employment decisions.
- Approving or rejecting leave requests.
- Making payroll decisions.
- Evaluating employee performance.
- Making disciplinary decisions.
- Replacing human HR support.

---

## 3. Dataset Information

| Dataset | Records |
|---|---:|
| Training dataset | 858 |
| Test dataset | 132 |
| HR FAQ dataset | 30 |
| Number of training intents | 33 |

### Dataset Files

- `chatbot_nlu_training.csv`
- `chatbot_test_set.csv`
- `hr_faq.csv`

### Dataset Fields

**Training dataset**
- `example_id`
- `text`
- `intent`
- `entities`

**Test dataset**
- `test_id`
- `text`
- `expected_intent`
- `expected_entities`

**FAQ dataset**
- `faq_id`
- `question`
- `answer`
- `category`
- `policy_source`

### Data Quality Review

- No duplicate rows were found in the training dataset.
- No duplicate rows were found in the test dataset.
- No duplicate rows were found in the FAQ dataset.
- Training and test text and intent fields were complete.
- Entity annotations were sparsely populated in the training and test datasets.

Missing entity annotations:
- Training dataset: 694
- Test dataset: 106

Entity extraction is not the primary evaluated task of this model.

---

## 4. Preprocessing

Text preprocessing includes:

- Lowercasing.
- Removing leading and trailing whitespace.
- Normalizing whitespace.
- Correcting selected common typographical errors.

Selected corrections include:

- `plesae` → `please`
- `qucik` → `quick`
- `bneefits` → `benefits`

Empty text records are removed before training and evaluation.

---

## 5. Model Architecture and Configuration

The model uses a Scikit-learn Pipeline consisting of TF-IDF text feature extraction and Logistic Regression classification.

### TF-IDF Configuration

| Parameter | Value |
|---|---|
| ngram_range | `(1, 2)` |
| strip_accents | `unicode` |
| sublinear_tf | `True` |

The vectorizer captures individual words and two-word combinations to represent HR query text numerically.

### Logistic Regression Configuration

| Parameter | Value |
|---|---|
| max_iter | `2000` |
| class_weight | `None` |
| random_state | `42` |

Logistic Regression predicts one of the predefined intent classes based on the extracted TF-IDF features.

### Pipeline

Raw employee query → Text preprocessing → TF-IDF feature extraction → Logistic Regression → Predicted intent → FAQ/direct response handling

---

## 6. Evaluation

The model was evaluated on a separate test dataset containing 132 samples.

### Overall Performance

| Metric | Result |
|---|---:|
| Accuracy | 75.76% |
| Macro Precision | 0.78 |
| Macro Recall | 0.76 |
| Macro F1-score | 0.75 |
| Weighted Precision | 0.78 |
| Weighted Recall | 0.76 |
| Weighted F1-score | 0.75 |

### Evaluation Method

- Evaluation was performed using a held-out test dataset.
- Accuracy was used to measure overall intent classification correctness.
- Precision, recall, and F1-score were calculated for each intent.
- Macro and weighted averages were used to assess aggregate performance.

### Evaluation Limitations

Each intent has four test samples. Consequently, individual intent scores can change substantially with only one additional correct or incorrect prediction.

The current results are preliminary and should not be interpreted as proof of reliable performance across all real-world employee queries.

---

## 7. Confidence Threshold

The chatbot configuration uses a confidence threshold of:

`0.55`

Predictions below the configured threshold may require fallback handling instead of returning a confident intent-based response.

The threshold has not been established as an optimal value through a comprehensive threshold calibration study.

---

## 8. FAQ and Direct Response Handling

The chatbot combines intent classification with an FAQ system.

FAQ categories include HR-related information such as:

- Leave
- Policy
- Working time
- Exit
- Expenses
- Benefits
- Statutory information
- Contacts

Certain conversational intents are handled using predefined direct replies, including:

- Greeting
- Thanks
- Goodbye
- Help
- Out-of-scope queries
- Chitchat

The intent classification model and FAQ/direct-reply logic work together to provide the chatbot response.

---

## 9. Fairness and Responsible Use

The chatbot is intended to provide informational assistance to employees.

### Risks

- Incorrect intent classification may provide an irrelevant answer.
- Employee queries may be ambiguous.
- Unrepresented language variations may reduce prediction accuracy.
- Limited training data may lead to poor generalization.
- Incorrect FAQ mapping may result in outdated or misleading information.

### Mitigation

- Keep the system informational rather than decision-making.
- Provide fallback handling for low-confidence predictions.
- Allow employees to contact HR when answers are unclear.
- Review FAQ information periodically.
- Monitor classification errors and expand training data.

No comprehensive demographic fairness assessment or subgroup performance evaluation has been completed.

---

## 10. Limitations

- Small training dataset relative to real-world language variation.
- Only 33 predefined intents are supported.
- Test samples are limited to 132 records.
- Only four test examples are available per intent.
- Performance on unseen employee phrasing is not guaranteed.
- The model does not independently understand HR policies.
- It relies on predefined intents, FAQs, and responses.
- Entity extraction performance has not been comprehensively evaluated.
- Accuracy may decline when HR policies or employee query patterns change.

---

## 11. Deployment and Artifacts

**Model artifact:**

`models/chatbot_intent.joblib`

**Evaluation reports:**

- `reports/day9/classification_report.txt`
- `reports/day9/confusion_matrix.csv`
- `reports/day9/confusion_matrix.png`
- `reports/day9/top_confused_intents.txt`
- `reports/day9/misclassified_examples.csv`

**Model version:** `chatbot-nlu-v1`

**Confidence threshold:** `0.55`

---

## 12. Future Improvements

- Increase the number and diversity of training examples.
- Collect additional real-world employee query variations.
- Improve intents with weak classification performance.
- Investigate commonly confused intents.
- Calibrate confidence thresholds using validation data.
- Improve fallback and clarification responses.
- Evaluate entity extraction separately.
- Monitor performance after deployment.
- Introduce regular evaluation and retraining procedures.

---

## 13. Human Oversight

The chatbot should be treated as an HR information-support system, not an authoritative HR decision-maker.

Employees should be able to seek clarification from human HR personnel whenever responses are incomplete, uncertain, outdated, or related to sensitive employment matters.
