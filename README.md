# Tata Play – Customer Analytics and AI Capstone Project

## Project Overview

This project presents an end-to-end customer analytics and artificial intelligence solution using Tata Play subscriber and customer-support data. It combines data preparation, SQL analysis, machine learning, customer segmentation, revenue prediction and LLM-powered applications to explore how data-driven techniques can support customer understanding and retention decision-making.

The project is organised into four main parts:

- **Part A:** Data Preparation, Cleaning and SQL Analysis
- **Part B:** Churn Prediction and Model Development
- **Part C:** Customer Segmentation and Revenue Prediction
- **Part D:** LLM Applications and Retention Copilot

## Reproduce

### Requirements

- Python 3
- Dependencies listed in `requirements.txt`
- A Python environment capable of running the project scripts and notebooks

### Environment Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Project Execution

The project is organised into four parts:

1. **Part A:** Data preparation, cleaning and SQL analysis.
2. **Part B:** Churn prediction and model development.
3. **Part C:** Customer segmentation and revenue prediction.
4. **Part D:** LLM applications and retention copilot.

The execution of individual scripts and notebooks should follow their dependencies and the project folder structure.

The LLM client uses the offline mock API by default. Optional live API mode can be configured through environment variables. API credentials should be stored securely and must not be committed to the repository.

---

# Part A – Data Preparation, Cleaning and SQL Analysis

## 1. Data Auditing

The initial datasets were inspected to identify missing values, duplicate records, inconsistent categories and data-quality issues.

| Dataset | Initial rows | Columns |
|---|---:|---:|
| Subscribers | 2,415 | 17 |
| Recharges | 13,055 | 6 |

Key data-quality issues identified:

- 15 duplicate subscriber records.
- 60 duplicate recharge records.
- Missing values in age, payment mode and next-cycle recharge amount.
- Inconsistent city names and auto-renew values.
- Invalid age values.
- Non-numeric recharge amounts.
- 10 recharge records associated with unknown subscriber IDs.

## 2. Data Cleaning

Data cleaning was performed using Python and Pandas.

The cleaning process included:

- Removing exact duplicate records.
- Standardising city names.
- Normalising auto-renew values.
- Converting invalid age values into missing values.
- Converting recharge amounts into numeric format.
- Handling missing recharge amounts using the subscriber's monthly recharge amount.
- Converting recharge dates into datetime format.
- Removing recharge records associated with unknown subscriber IDs.

## 3. Cleaning Results

| Metric | Result |
|---|---:|
| Clean subscribers | 2,400 |
| Clean recharge records | 12,985 |
| Unique subscriber IDs | 2,400 |
| Churned subscribers | 514 |
| Non-churned subscribers | 1,886 |
| Successful recharges | 11,442 |
| Failed recharges | 1,422 |
| Pending recharges | 121 |
| Successful recharge revenue | ₹6,457,573 |

The cleaned subscriber dataset contained 104 missing age values and 114 missing payment-mode values.

## 4. Database Creation

A SQLite database was created using the cleaned datasets.

The database contains three tables:

- `subscribers`
- `recharges`
- `plans`

The database contains 2,400 subscriber records, 12,985 recharge records and 6 plan records.

## 5. SQL Analysis

SQL queries were executed to analyse subscriber behaviour, recharge activity and revenue.

The analysis included:

- Revenue analysis by subscription plan.
- Identification of subscribers who had never completed a successful recharge.
- City-wise subscriber analysis.
- Running totals of recharge amounts for individual subscribers.

Key findings:

- 76 subscribers had never completed a successful recharge.
- The city-level analysis identified differences in subscriber distribution across locations.
- A running recharge total was calculated for subscriber TP00010, reaching ₹2,490.

## 6. Conclusion

The data preparation process produced cleaned subscriber and recharge datasets and a structured SQLite database. SQL analysis provided an initial understanding of subscriber activity, recharge performance and revenue patterns. These datasets were subsequently used for predictive modelling and customer segmentation.

---
# Part B – Churn Prediction and Model Development

## 1. Objective and Business Problem Framing

The objective of Part B was to develop a machine learning model that identifies subscribers at risk of churn using historical subscriber and recharge information. The purpose is to help the Tata Play retention team prioritise subscribers for proactive retention activities.

The prediction uses information available up to 31 March 2026 to predict subscriber churn in April 2026.

| Business question | Definition |
|---|---|
| Decision | Which subscribers should be prioritised for retention intervention? |
| Actor | Tata Play retention team |
| Action | Contact high-risk subscribers and provide appropriate retention support or offers. |
| Target column | `churned` |
| Target type | Binary classification (1 = churned, 0 = not churned) |
| False-negative cost | ₹1,200 |
| False-positive cost | ₹300 |

A false negative occurs when an actual churner is incorrectly classified as a non-churner, potentially resulting in a missed retention opportunity. A false positive occurs when a non-churner is incorrectly classified as a churner, potentially resulting in an unnecessary retention intervention.

The assumed business cost was calculated as:

**Total cost = (False Negatives × ₹1,200) + (False Positives × ₹300)**

These cost values are scenario assumptions used to compare model decisions. They are not verified actual Tata Play financial costs.

## 2. Target Variable and Class Distribution

The target variable was `churned`, representing whether a subscriber churned.

| Class | Subscribers |
|---|---:|
| Churned | 514 |
| Non-churned | 1,886 |
| **Total** | **2,400** |

The churn rate was 21.42%.

Since the dataset contains more non-churned subscribers than churned subscribers, accuracy alone is insufficient to evaluate the model. Precision, recall, F1-score and business cost were also considered.

## 3. Feature Engineering

A six-month recharge observation window ending on 31 March 2026 was used to generate additional behavioural features from subscriber and recharge information.

The engineered features included:

- `n_success_6m`: Number of successful recharges during the previous six months.
- `n_failed_6m`: Number of failed recharges during the previous six months.
- `recency_days`: Number of days since the subscriber's last successful recharge.

The model used 12 numerical features and four categorical features.

### Numerical features

1. `tenure_months`
2. `age`
3. `add_on_count`
4. `monthly_recharge_inr`
5. `hours_watched_per_week`
6. `hd_hours_per_week`
7. `sports_hours_per_week`
8. `channels_watched`
9. `support_calls_90d`
10. `n_success_6m`
11. `n_failed_6m`
12. `recency_days`

### Categorical features

1. `city`
2. `plan_id`
3. `payment_mode`
4. `auto_renew`

### Target Leakage Prevention

Two columns were excluded from the final prediction features:

- `next_cycle_recharge_inr`: This value relates to the next recharge cycle and is not available at the intended prediction time.
- `closure_request_logged`: This field is recorded as part of the subscriber's leaving or closure process and can reveal information about the churn outcome.

Including these fields would allow the model to use information that would not be available when making an actual retention prediction.

## 4. Data Splitting and Preprocessing

The dataset was divided using stratified sampling to maintain the churn-class distribution across the three subsets.

| Dataset | Records |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Testing | 480 |
| **Total** | **2,400** |

The split was performed using a fixed random state of 42.

### Preprocessing pipeline

The preprocessing pipeline included:

- Median imputation for numerical missing values.
- Standard scaling for numerical features.
- Most-frequent imputation for categorical missing values.
- One-hot encoding for categorical features using `handle_unknown="ignore"`.

The preprocessing pipeline produced 31 model input features.

The imputer, scaler and encoder were fitted using training data only. The fitted transformations were then applied to validation and test data without refitting.

## 5. Target Leakage Experiment

A controlled experiment was performed to understand how target leakage affects churn prediction performance.

Two experiments were conducted using the same data split, Random Forest algorithm and evaluation metrics.

| Experiment | Accuracy | Churn F1-score |
|---|---:|---:|
| With leakage features | 0.983 | 0.961 |
| Without leakage features | 0.823 | 0.514 |

The model with leakage achieved substantially higher scores because it had access to information unavailable at the intended prediction time.

The `next_cycle_recharge_inr` field contains future-cycle information, while `closure_request_logged` is associated with the subscriber's leaving process. Consequently, the leakage model would not provide a valid estimate of performance in a real prediction scenario.

Both columns were therefore excluded from the final modelling pipeline.

## 6. Model Development and Comparison

Four initial classification approaches were evaluated:

- Majority Baseline classifier.
- Logistic Regression.
- Decision Tree.
- Random Forest.

The models were compared using training and validation performance.

| Model | Training accuracy | Training F1 | Validation accuracy | Validation precision | Validation recall | Validation F1 |
|---|---:|---:|---:|---:|---:|---:|
| Majority Baseline | 0.786 | 0.000 | 0.785 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.833 | 0.531 | 0.833 | 0.646 | 0.495 | 0.560 |
| Decision Tree | 1.000 | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| Random Forest | 1.000 | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

The Majority Baseline achieved 78.5% accuracy but an F1-score of zero because it did not identify churned subscribers. Logistic Regression achieved the highest validation F1-score among the initial models.

The Decision Tree and Random Forest achieved perfect training accuracy and training F1, while their validation performance was lower. This indicated potential overfitting.

## 7. Decision Tree Depth Analysis

A depth-sweep experiment was performed to examine the relationship between Decision Tree complexity and validation performance.

The maximum depth was varied from 1 to 10.

| Maximum depth | Training accuracy | Validation accuracy | Validation F1 |
|---:|---:|---:|---:|
| 1 | 0.815 | 0.777 | 0.434 |
| 2 | 0.832 | 0.810 | 0.413 |
| 3 | 0.839 | 0.806 | 0.408 |
| 4 | 0.844 | 0.800 | 0.422 |
| 5 | 0.862 | 0.796 | 0.529 |
| 6 | 0.883 | 0.798 | 0.545 |
| 7 | 0.908 | 0.777 | 0.488 |
| 8 | 0.924 | 0.752 | 0.489 |
| 9 | 0.944 | 0.758 | 0.468 |
| 10 | 0.957 | 0.746 | 0.440 |

Depth 6 achieved the highest validation F1-score of 0.545 among the tested depths.

As depth increased beyond 6, training accuracy continued to increase while validation performance generally declined. This indicates that deeper trees were increasingly fitting the training data without achieving better generalisation.

## 8. Hyperparameter Tuning

GridSearchCV with five-fold Stratified Cross-Validation was used to tune Logistic Regression and Random Forest.

The F1-score was selected as the cross-validation scoring metric because identifying churned subscribers was important in this imbalanced classification problem.

### 8.1 Logistic Regression

The following parameter grid was evaluated:

- `C`: 0.01, 0.1, 1, 10, 100.

This produced five parameter combinations and 25 cross-validation fits.

| Metric | Result |
|---|---:|
| Best C | 100 |
| Mean CV F1 | 0.507 |
| CV F1 standard deviation | 0.035 |

### 8.2 Random Forest

The following parameter grid was evaluated:

- `n_estimators`: 50, 100, 150.
- `max_depth`: 3, 4, 5, 6, 8.
- `max_features`: 3, 4, 5.

The grid contained:

3 × 5 × 3 = **45 parameter combinations**

With five-fold cross-validation:

45 × 5 = **225 fits**

| Metric | Result |
|---|---:|
| Best number of estimators | 100 |
| Best maximum depth | 8 |
| Best maximum features | 5 |
| Mean CV F1 | 0.439 |
| CV F1 standard deviation | 0.061 |

### 8.3 Tuned Model Validation Results

| Model | Validation accuracy | Validation precision | Validation recall | Validation F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.829 | 0.633 | 0.485 | 0.549 |
| Random Forest | 0.844 | 0.733 | 0.427 | 0.540 |

Logistic Regression achieved a slightly higher validation F1-score, while Random Forest achieved higher precision and validation accuracy.

## 9. Threshold Selection and Business Cost Analysis

The probability threshold was evaluated using validation data to determine how different classification decisions affected the assumed business cost.

The cost calculation was:

**Total cost = (FN × ₹1,200) + (FP × ₹300)**

The selected validation thresholds were:

| Model | Threshold | TN | FP | FN | TP | Validation cost |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.20 | 265 | 112 | 19 | 84 | ₹56,400 |
| Random Forest | 0.30 | 308 | 69 | 27 | 76 | ₹53,100 |

### Business benchmark comparison

Two simple strategies were also evaluated.

| Strategy | Validation cost |
|---|---:|
| No retention offers | ₹123,600 |
| Offer every subscriber | ₹113,100 |
| Logistic Regression at threshold 0.20 | ₹56,400 |
| Random Forest at threshold 0.30 | ₹53,100 |

Random Forest at a threshold of 0.30 produced the lowest validation cost among the evaluated approaches.

### Model Selection Justification

Although tuned Logistic Regression achieved a slightly higher validation F1-score of 0.549 compared with 0.540 for Random Forest, Random Forest produced a lower estimated validation business cost. At a threshold of 0.30, Random Forest achieved a validation cost of ₹53,100, compared with ₹56,400 for Logistic Regression at its selected threshold of 0.20. Random Forest also achieved higher validation precision, while Logistic Regression achieved higher validation recall. Considering the cost-based objective and the validation results, Random Forest was selected as the final model. The selected threshold was fixed before evaluating the held-out test dataset.

## 10. Final Random Forest Test Evaluation

The tuned Random Forest model was selected for final evaluation using the held-out test dataset.

The selected model parameters were:

- `n_estimators = 100`
- `max_depth = 8`
- `max_features = 5`

The probability threshold was fixed at 0.30 based on the validation experiment.

### Test confusion matrix

| Actual / Predicted | Predicted non-churn | Predicted churn |
|---|---:|---:|
| Actual non-churn | 310 | 67 |
| Actual churn | 29 | 74 |

### Final test metrics

| Metric | Test result |
|---|---:|
| True negatives | 310 |
| False positives | 67 |
| False negatives | 29 |
| True positives | 74 |
| Accuracy | 0.800 |
| Precision | 0.525 |
| Recall | 0.718 |
| F1-score | 0.607 |

The final test business cost was:

(29 × ₹1,200) + (67 × ₹300)

= ₹34,800 + ₹20,100

= **₹54,900**

### Test business benchmarks

| Strategy | Test cost |
|---|---:|
| No retention offers | ₹123,600 |
| Offer every subscriber | ₹113,100 |
| Final Random Forest model | ₹54,900 |

The final model produced a lower estimated cost than either benchmark under the assumed cost structure.

## 11. Feature Importance

Feature importance was extracted from the fitted Random Forest model to identify the features contributing most to its predictions.

| Feature | Importance |
|---|---:|
| Support calls | 0.196122 |
| Recharge recency | 0.090646 |
| Tenure | 0.081846 |
| Successful recharges in six months | 0.078591 |
| HD viewing hours | 0.066802 |
| Hours watched per week | 0.066477 |
| Sports hours per week | 0.060509 |
| Age | 0.048598 |
| Failed recharges in six months | 0.045714 |
| Auto-renew No | 0.042079 |

Support calls in the previous 90 days had the highest feature importance, followed by recharge recency and subscriber tenure.

Feature importance represents the model's use of features when making predictions. It does not establish that a feature causes churn.

## 12. Logistic Regression Coefficient Interpretation

The coefficients from the tuned Logistic Regression model were examined to understand the direction of association between input features and predicted churn.

| Feature | Coefficient | Odds ratio |
|---|---:|---:|
| Auto-renew Yes | -1.3237 | 0.2661 |
| Support calls in 90 days | +1.0747 | 2.9291 |
| City Kolkata | -0.5677 | 0.5668 |
| Payment mode NetBanking | -0.5278 | 0.5899 |
| Tenure months | -0.5112 | 0.5998 |
| Payment mode UPI | -0.3500 | 0.7047 |
| Auto-renew No | +0.2890 | 1.3351 |
| Recharge recency | +0.2727 | 1.3135 |
| Failed recharges in six months | +0.2111 | 1.2350 |

Positive coefficients are associated with higher predicted churn odds, while negative coefficients are associated with lower predicted churn odds, holding the other model inputs constant.

The numerical features were standardised, so their coefficients correspond to a one-standard-deviation increase. Categorical features were one-hot encoded without dropping a reference category. Therefore, their individual coefficients should not be interpreted as simple comparisons against a single reference category.

The coefficients and odds ratios describe model associations, not causal relationships.

## 13. Test-Set Isolation and Model Validation

The dataset was split into training, validation and test subsets using stratified sampling and a fixed random state of 42.

The following safeguards were used:

- The imputer was fitted using training rows only.
- The scaler was fitted using training rows only.
- The categorical encoder was fitted using training rows only.
- Hyperparameter tuning was performed using training data and cross-validation.
- Validation data was used for model comparison and threshold selection.
- The selected threshold of 0.30 was fixed before final test evaluation.
- Test rows were not used to fit preprocessing transformations, tune hyperparameters or search for the probability threshold.

This separation helped maintain an independent final test evaluation.

The saved model was reloaded and its test predictions were compared with the original predictions. The probability comparison returned `True`, confirming that the saved model reproduced the original predictions.

## 14. Model Saving and Output Files

The trained Random Forest model was saved as:

`outputs/churn_model.joblib`

The test predictions were saved as:

`outputs/test_scores.csv`

The test score file contained 480 records.

The saved model was successfully reloaded and its predicted probabilities matched the original predictions.

## 15. Conclusion

Part B developed and evaluated machine learning models to identify subscribers at risk of churn. The leakage experiment demonstrated why prediction-time information must be separated from future or post-churn information. Model comparison, tree-depth analysis and hyperparameter tuning were used to assess predictive performance and overfitting.

Random Forest was selected based on its lower validation business cost under the assumed false-negative and false-positive costs. At a fixed probability threshold of 0.30, the final model achieved a test recall of 0.718, an F1-score of 0.607 and an estimated test cost of ₹54,900.

The results demonstrate how churn prediction can support retention prioritisation, while further validation with real operational data and verified business costs would be required before production deployment.

# Part C – Customer Segmentation and Revenue Prediction

## 1. Objective

Part C focused on identifying customer segments using clustering techniques and developing a model to predict subscriber recharge revenue.

## 2. Customer Segmentation Using K-Means

K-Means clustering was evaluated using cluster counts ranging from K=2 to K=8.

| Number of clusters | Inertia | Silhouette score |
|---:|---:|---:|
| 2 | 3,728.219 | 0.420 |
| 3 | 2,812.958 | 0.346 |
| 4 | 2,193.933 | 0.340 |
| 5 | 1,781.092 | 0.343 |
| 6 | 1,502.476 | 0.344 |
| 7 | 1,292.830 | 0.364 |
| 8 | 1,191.417 | 0.336 |

Although K=2 achieved the highest silhouette score, K=4 was selected to provide a more detailed and interpretable customer segmentation.

## 3. Customer Segment Profiles

The four identified customer segments were:

| Segment | Subscribers | Average tenure (months) | Average weekly viewing hours | Average recharge (₹) | Churn rate |
|---|---:|---:|---:|---:|---:|
| Regular Viewers | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| Established Subscribers | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| Premium | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

The At-Risk segment had the highest churn rate at 32.78%, while the Premium segment had the lowest churn rate at 10.62%.

A new subscriber with four months of tenure and 15 weekly viewing hours was assigned to the At-Risk cluster. Its distance from the assigned cluster centre was 0.1529.

## 4. Correlation Analysis

Strong positive relationships were identified among several viewing-related features.

| Feature pair | Correlation |
|---|---:|
| Viewing hours and HD hours | 0.979 |
| Viewing hours and sports hours | 0.947 |
| Viewing hours and channels watched | 0.938 |
| HD hours and sports hours | 0.927 |
| HD hours and channels watched | 0.921 |
| Sports hours and channels watched | 0.891 |

These correlations indicate substantial relationships among subscriber viewing behaviour variables.

## 5. Recharge Revenue Prediction

A regression task was performed to predict recharge revenue among non-churned subscribers with available target values.

The dataset contained 1,886 eligible subscribers and was divided into:

| Dataset | Records |
|---|---:|
| Training | 1,508 |
| Testing | 378 |
| **Total** | **1,886** |

Linear Regression, Ridge Regression and Lasso Regression were evaluated.

The models achieved approximately:

| Metric | Result |
|---|---:|
| R² | 0.993 |
| MAE | 20.16 |
| RMSE | 24.7 |

Ridge Regression with alpha 0.01 and Lasso Regression with alpha 0.1 were also evaluated.

The coefficient stability analysis showed that Ridge Regression with alpha 30 reduced coefficient variability compared with Linear Regression.

## 6. Retention Priority Analysis

The churn prediction probabilities and predicted recharge values were combined to identify the 15 subscribers with the highest revenue at risk.

| Metric | Result |
|---|---:|
| Priority subscribers selected | 15 |
| Actual churned subscribers among the 15 | 12 |
| Total predicted revenue at risk | ₹8,716.53 |

The priority selection identified 12 actual churned subscribers among the 15 selected records, exceeding the requirement of at least nine.

The output files were saved as:

- `outputs/retention_priority.csv`
- `outputs/segments.csv`
- `outputs/ridge_recharge_model.joblib`

## 7. Conclusion

The segmentation analysis identified four distinct subscriber groups with different viewing, recharge and churn characteristics. The At-Risk segment showed the highest churn rate, making it an important group for retention attention. Revenue prediction and priority analysis further supported the identification of subscribers with potentially higher revenue exposure.

---

# Part D – LLM Applications and Retention Copilot

## Task 1 – Reliable LLM Client

### Implementation

Created `llm_client.py` in the project root directory to communicate with the offline mock LLM API.

The client:

- Sends chat messages with Authorization and Content-Type headers.
- Uses the model `openai/gpt-4o-mini`.
- Handles HTTP errors.
- Retries HTTP 429 errors up to three times using exponential backoff.
- Warns when the response is truncated due to the token limit.
- Supports optional live API configuration through environment variables.

### Validation Results

| Test | Result |
|---|---|
| Missing Authorization | HTTP 401 |
| Incorrect URL | HTTP 404 |
| Token limit | Truncation warning verified |
| Conversation without history | Name not remembered |
| Conversation with history | Name retrieved correctly |
| Rate-limit retry | 30 successful responses |
| Total API requests | 33 |
| Rate-limit retries | 3 |

### Configuration

Default mode uses the offline mock API.

For optional live mode, set:

- `LLM_MODE=live`
- `OPENROUTER_API_KEY=your_api_key`

The API key is stored in an environment variable and is not included in source code.

---

## Task 2 – Prompt Design and Few-Shot Classification

### 1. Objective

The objective of this task was to evaluate how prompt design and few-shot examples influence the accuracy of customer-support ticket classification. Three prompting approaches were tested using the offline mock LLM.

### 2. Dataset

The original dataset contained 150 customer-support tickets. Four unreadable tickets containing only `...` were excluded, leaving 146 readable tickets for classification.

The original dataset contained four categories:

| Category | Number of tickets |
|---|---:|
| Billing | 53 |
| Plan Change | 37 |
| Signal | 35 |
| Cancellation | 25 |
| **Total** | **150** |

The category distribution represents the original dataset of 150 tickets, whereas classification experiments were performed on the 146 readable tickets after excluding four unreadable records.

Thirteen labelled examples from `few_shot_examples.csv` were used for the few-shot experiment.

### 3. Prompting Approaches

Three prompting strategies were evaluated:

- **Weak prompt:** Used a simple instruction: "TICKET CLASSIFIER. Classify the ticket."
- **Strong zero-shot prompt:** Defined the classifier's role, task, four permitted categories and output constraints. The model was instructed to return only the category label.
- **Few-shot prompt:** Used the strong zero-shot instructions together with 13 labelled ticket examples in the required Ticket/Label format.

Each experiment started with `mock_llm.reset()` to ensure reproducible API rate-limit behaviour.

### 4. Experimental Results

| Evaluation metric | Weak prompt | Zero-shot | Few-shot |
|---|---:|---:|---:|
| Valid labels | 0/146 | 146/146 | 146/146 |
| Correct predictions | 0/146 | 123/146 | 142/146 |
| Accuracy | 0.00% | 84.25% | 97.26% |
| Recovered rate limits | 18 | 18 | 18 |

The few-shot approach achieved the highest classification accuracy of 97.26%, correctly classifying 142 out of 146 tickets. This was an improvement of 13.01 percentage points compared with the strong zero-shot approach.

All three experiments successfully recovered from 18 rate-limited requests through the retry mechanism.

### 5. Analysis of Misclassified Tickets

The few-shot classifier incorrectly classified four tickets:

| Ticket ID | Actual category | Predicted category |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

The errors involved multiple intents, overlapping keywords and negation. For example, T0110 and T0136 contained the phrase "I do not want to cancel", but the mock classifier detected the word "cancel" and assigned the cancellation category.

**Suggested improvement:** Classification could be improved by introducing intent prioritisation, understanding negation and using contextual rules to distinguish the customer's main request from secondary issues.

### 6. Chain-of-Thought Prompting

Chain-of-thought prompting can be useful for complex tasks that require multiple reasoning steps, where additional reasoning may improve decision quality. However, it is unnecessary for this classification task because the four categories are predefined and a concise category label is sufficient, making additional reasoning tokens an unnecessary cost.

### 7. Output Files

The classification results were saved to:

`outputs/ticket_classification.csv`

The file contains the following columns:

- `ticket_id`
- `true_category`
- `zero_shot`
- `few_shot`

### 8. Conclusion

The experiment demonstrated that prompt design and labelled examples can substantially improve classification performance. The few-shot approach achieved 97.26% accuracy, compared with 84.25% for strong zero-shot prompting and 0% valid labels for the weak prompt. The remaining errors highlight the limitations of keyword-based classification when customer tickets contain multiple intents or negated expressions.

---

## Task 3 – Structured Ticket Extraction Using Pydantic

Pydantic was used to extract structured information from customer-support tickets and validate the generated outputs against a predefined schema.

The extraction process included handling invalid JSON responses, schema validation errors and API rate limits.

### Extraction Results

| Metric | Result |
|---|---:|
| Total tickets processed | 150 |
| Valid extractions | 146 |
| Tickets requiring manual review | 4 |
| First-attempt errors | 32 |
| Invalid JSON errors | 16 |
| Schema validation errors | 16 |
| Recovered rate-limit errors | 23 |
| Total API requests | 209 |

### Additional Extracted Information

| Metric | Result |
|---|---:|
| Tickets requesting a refund | 31 |
| Tickets with missing subscriber IDs | 75 |

### Key Observations

- 146 out of 150 tickets were successfully extracted and validated.
- Four tickets were marked for manual review.
- Invalid JSON and schema validation errors were handled during the extraction process.
- Rate-limit errors were recovered through retry handling.
- The validated extraction results were saved in JSONL format.

**Output:** `outputs/ticket_extractions.jsonl`

---

## Task 4(a–c) – RAG Pipeline Implementation

### 1. Objective

The objective of this task was to develop a Retrieval-Augmented Generation (RAG) pipeline that retrieves relevant company policy information and uses it to answer customer questions.

### 2. Policy Document Processing

Five policy documents were used as the knowledge base.

The documents were processed and divided into text chunks for retrieval.

The selected chunking configuration was:

- Chunk size: 400
- Chunk overlap: 60

This configuration generated 14 chunks.

### 3. Vector Database and Retrieval

Chroma was used as the vector database, with cosine similarity for comparing retrieved content against user questions.

The retrieval process involved:

1. Processing the policy documents.
2. Splitting the documents into chunks.
3. Generating vector representations.
4. Storing the chunks in Chroma.
5. Retrieving the most relevant chunks for a user question.
6. Supplying the retrieved policy context to the LLM.

### 4. Grounded Response Generation

The retrieved policy information was supplied as context to the LLM.

The grounded prompt instructed the model to answer using the retrieved policy information and to return a predefined fallback response when sufficient information was unavailable.

A similarity threshold of 0.32 was used to reject questions with insufficient retrieval similarity.

### 5. Evaluation

The retrieval and answer-generation approach was evaluated using 16 policy questions, consisting of 12 answerable and four unanswerable questions.

The retrieval and answer-generation evaluation results are documented in Task 4(d).

The effect of chunk size and overlap is documented in Task 4(e).

### 6. Conclusion

The RAG pipeline connected policy documents with an LLM-based question-answering process. By retrieving relevant policy information and supplying it as context, the system was designed to produce policy-grounded answers and avoid responding when the available information was insufficient.

---

## Task 4(d) – Grounded vs. Ungrounded Answer Evaluation

The RAG pipeline was evaluated using 16 policy questions, consisting of 12 answerable questions and four unanswerable questions.

### Retrieval Results

| Metric | Result |
|---|---:|
| Total evaluation questions | 16 |
| Top-1 retrieval hits | 11/16 |
| Top-3 retrieval hits | 12/16 |
| Mean Top-1 similarity | 0.4317 |

### Grounded Answer Results

- All 12 answerable questions returned answers containing the expected policy facts.
- All four unanswerable questions returned the predefined fallback response: `I don't have enough information to answer that.`
- A similarity threshold of 0.32 was used to reject questions with insufficient retrieval similarity.

### Ungrounded Answer Results

The ungrounded prompt was tested without supplying retrieved policy context. All 16 questions produced unsupported responses. The model repeatedly generated an unrelated response mentioning a three-working-day processing time and an INR 500 fee, including for questions unrelated to company policies.

### Key Observation

The comparison demonstrates the importance of grounding LLM responses in retrieved policy documents. The grounded approach provided policy-supported answers and correctly rejected questions outside the available information, whereas the ungrounded approach produced unsupported information.

**Output:** `outputs/rag_eval.csv`

---

## Task 4(e) – Chunk Size Comparison

Two chunking configurations were evaluated to examine how chunk size and overlap affect retrieval and grounded answer generation.

### Configurations Tested

- Configuration 1: Chunk size 400, overlap 60.
- Configuration 2: Chunk size 200, overlap 30.

### Evaluation Results

| Metric | 400 / 60 | 200 / 30 |
|---|---:|---:|
| Total chunks | 14 | 30 |
| Top-3 retrieval hits | 12/16 | 11/16 |
| Answerable questions | 12 | 12 |
| Grounded exact fact matches | 12/12 | 10/12 |
| Exact fact match accuracy | 100% | 83.33% |

### Key Observations

- The smaller chunk configuration generated more chunks, increasing the total from 14 to 30.
- The 400/60 configuration achieved more Top-3 retrieval hits.
- The larger chunks also achieved more exact fact matches in grounded answers.
- In this evaluation, the 400/60 configuration performed better than the 200/30 configuration.

### Conclusion

Based on the results from the 16-question evaluation set, the 400/60 configuration was retained because it achieved better retrieval and grounded exact fact matching performance.

**Output:** `outputs/chunking_comparison.csv`

---

## Task 5 – Retention Copilot

### 1. Objective

The objective of this task was to develop a retention copilot that combines churn predictions, subscriber information, customer segmentation and retention policies to generate personalised retention recommendations.

### 2. Implementation

The retention copilot was implemented in `src/copilot.py`.

The implementation:

- Loaded subscriber and recharge information from the SQLite database.
- Used the trained churn prediction model to calculate churn probabilities.
- Assigned subscribers to High, Medium and Low risk bands.
- Retrieved subscriber tenure, failed recharge counts and customer segment information.
- Used the retention policy document as context for generating recommendations.
- Applied Pydantic validation to check the generated response structure.
- Saved the retention briefs in JSONL format.

### 3. Execution Results

A total of 15 priority subscribers were processed.

| Risk band | Number of subscribers |
|---|---:|
| High | 14 |
| Medium | 1 |
| Low | 0 |
| **Total** | **15** |

### 4. Recommended Retention Actions

| Recommended action | Number of subscribers |
|---|---:|
| Auto-renew setup call and 7-day grace extension | 4 |
| 15% loyalty discount on the next three recharges | 4 |
| Free add-on pack for 2 months | 6 |
| Monitor account without an offer | 1 |
| **Total** | **15** |

### 5. Policy Compliance and Manual Checks

The recommendations were generated using the conditions specified in `retention_offers_policy.txt`.

- Subscribers with three or more failed recharges in the previous six months were assigned the auto-renew setup call and grace extension.
- High-risk subscribers with at least 12 months of tenure were assigned the loyalty discount, unless the failed-recharge condition applied.
- High-risk subscribers with less than 12 months of tenure were assigned a free add-on pack.
- The Medium-risk subscriber without a closure request received a monitoring recommendation.

The database did not contain sufficient offer-history information to verify whether a subscriber had accepted an offer within the previous 180 days. Therefore, this eligibility check was flagged for manual verification.

The retention desk must also verify whether another offer is already active and whether a coupon is being used. Final approval remains with the retention desk.

### 6. Output

The generated retention briefs were saved in:

`outputs/retention_briefs.jsonl`

Each record contains:

- Subscriber ID
- Risk band
- Recommended action
- Policy source
- Churn probability
- Tenure
- Failed recharge count
- Segment name
- Closure request status
- Offer eligibility note
- Approval status

### 7. Conclusion

The retention copilot successfully generated 15 subscriber-specific retention briefs using churn predictions and the documented retention policy. The results demonstrate how predictive analytics and LLM-based recommendations can support targeted customer retention. Manual eligibility verification and retention desk approval remain necessary before offers are issued.

---

# Overall Project Conclusion

The project combined data preparation, SQL analysis, machine learning, customer segmentation, revenue prediction and LLM-based applications.

Part A established cleaned datasets and a structured database for analysis. Part B developed a churn prediction model to identify subscribers with a higher likelihood of leaving. Part C used customer segmentation and revenue prediction to understand subscriber behaviour and prioritise retention opportunities. Part D explored reliable LLM communication, prompt engineering, structured extraction, retrieval-augmented generation and personalised retention recommendations.

Together, these components demonstrate how data analytics, predictive modelling and LLM-based systems can support customer understanding and retention decision-making.

---

# Limitations and Next Steps

## Limitations

- **Churn model validation:** The model was evaluated using the available dataset. Its performance should be further assessed using new subscriber data.
- **Limited RAG evaluation:** The RAG pipeline was evaluated using 16 policy questions. A larger and more diverse evaluation set would provide a broader assessment of retrieval and answer quality.
- **Mock LLM environment:** The offline mock LLM supports controlled testing but does not establish the performance of a live LLM API in a production environment.
- **Offer-history availability:** The available database did not contain sufficient offer-history information to automatically verify 180-day offer eligibility.
- **Manual approval:** Retention recommendations require manual eligibility verification and final approval from the retention desk.

## Next Steps

- Validate the churn prediction model using additional subscriber data.
- Expand RAG evaluation using a larger set of policy questions, including ambiguous and unanswerable queries.
- Evaluate the LLM applications using a live API in a controlled environment.
- Integrate offer-history data to improve automated retention-offer eligibility checks.
- Evaluate the effectiveness of retention recommendations using actual campaign outcomes.

 # Author Details
 **Author:** Poojitha Kore  
**Programme:** MSc Data Science, AI & Digital Business  
**Institution:** GISMA University of Applied Sciences  
**Project:** Tata Play – Customer Analytics and AI Capstone Project
