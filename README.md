# Customer Churn Prediction and Retention Optimisation

**Student:** Krishna Tomar
**Programme:** B.Tech CSE (Data Science & Artificial Intelligence), 3rd Semester
**GitHub:** https://github.com/TheKrishna247/Customer-Churn-Prediction  
**Full report:** [`Churn_Prediction_Retention_Report.pdf`](Churn_Prediction_Retention_Report.pdf)

---

## Summary: problem, solution and results

**The problem:** Of 10,127 credit-card customers, 1,627 (**16.07%**) left the bank. A bank cannot call everyone, so it needs to know *which* customers are about to leave and contact them first.

**How we solved it:**

- Cleaned the data and removed columns that would leak the answer (ID, two target-derived Naive Bayes columns, a redundant balance column).
- Built a leakage-free pipeline (imputation, scaling, one-hot encoding) and tuned four models with 5-fold cross-validation: Logistic Regression, Decision Tree, Random Forest and XGBoost.
- Selected XGBoost, tested it once on 2,026 unseen customers, and ranked them into High / Medium / Low risk tiers.

**What we achieved (test set, 2,026 customers):**

| Measure | Result |
|---|---|
| Accuracy | **97.29%** |
| Churners correctly caught (recall) | **91.08%** (296 of 325) |
| Precision of churn predictions | **91.93%** (26 false alarms) |
| F1 score / ROC-AUC | **0.915** / **0.993** |
| Improvement over the Logistic Regression baseline (CV F1) | 0.648 to **0.912** |
| "Predict nobody leaves" baseline | 83.93% accuracy but **0%** of churners found |
| Top 10% highest-risk customers (202) | **99%** were real churners |
| Contacting the top 20% (405 customers) | reaches **96%** of all churners, about **4.8x** better than random contact |

**Important caveat:** the behaviour data covers the same period as the churn label, so the model finds customers who already look disengaged rather than predicting churn early. The retention actions are proposals and have not been tested.

---

## 1. Project objective

The goal of this project was to explore the Bank Churners dataset, build models that predict whether a credit-card customer is existing or attrited, and use the best model to decide which customers a bank should contact first to keep them. Exploratory data analysis (EDA) helps us understand the data before making decisions. Preprocessing makes the data usable by machine learning algorithms. Model comparison and error analysis show how well the predictions can be trusted.

The target column is `Attrition_Flag` (existing customer = 0, attrited customer = 1).

## 2. Dataset overview

The dataset contains **10,127 rows and 23 columns**. It includes customer details, account information, transaction measurements, the churn label, and two Naive Bayes score columns. The two score columns are derived from the target and are excluded from model inputs to avoid giving a model information that comes from the answer.

The `CLIENTNUM` column identifies a customer. It is useful for reference but is not a meaningful measurement of customer behavior, so it is excluded from model inputs too. `Avg_Open_To_Buy` is also excluded, because it is exactly `Credit_Limit - Total_Revolving_Bal` (largest difference 0.0) and adds no new information.

| Property | Value |
|---|---|
| Rows / columns | 10,127 / 23 |
| Missing values | None |
| Duplicate rows | 0 |
| Numerical features | 14 (13 used by the models) |
| Categorical features | 5 (`Gender`, `Education_Level`, `Marital_Status`, `Income_Category`, `Card_Category`) |
| Target | `Attrition_Flag` |

Summary of the numerical features:

| Feature | Mean | Std | Min | Median | Max |
|---|---:|---:|---:|---:|---:|
| Customer_Age | 46.33 | 8.02 | 26 | 46 | 73 |
| Months_on_book | 35.93 | 7.99 | 13 | 36 | 56 |
| Total_Relationship_Count | 3.81 | 1.55 | 1 | 4 | 6 |
| Months_Inactive_12_mon | 2.34 | 1.01 | 0 | 2 | 6 |
| Contacts_Count_12_mon | 2.46 | 1.11 | 0 | 2 | 6 |
| Credit_Limit | 8,632 | 9,089 | 1,438 | 4,549 | 34,516 |
| Total_Revolving_Bal | 1,163 | 815 | 0 | 1,276 | 2,517 |
| Total_Trans_Amt | 4,404 | 3,397 | 510 | 3,899 | 18,484 |
| Total_Trans_Ct | 64.86 | 23.47 | 10 | 67 | 139 |
| Total_Ct_Chng_Q4_Q1 | 0.71 | 0.24 | 0 | 0.70 | 3.71 |
| Avg_Utilization_Ratio | 0.27 | 0.28 | 0 | 0.18 | 1.00 |

## 3. Main graph: target distribution

The target count plot shows that existing customers are much more common than attrited customers.

```mermaid
xychart-beta
    title "Customer attrition distribution"
    x-axis [Existing, Attrited]
    y-axis "Number of customers" 0 --> 9000
    bar [8500, 1627]
```

| Target class | Customers | Percentage |
|---|---:|---:|
| Existing Customer | 8,500 | 83.93% |
| Attrited Customer | 1,627 | 16.07% |

**What it tells us:** The classes are imbalanced: about five existing customers appear for every attrited customer. A model could get a seemingly high accuracy by mostly predicting "Existing Customer", while still missing many customers who leave. Predicting "no churn" for everyone would already be about 84% accurate.

**Why it is useful:** This plot provides context for model evaluation. Accuracy is therefore considered alongside precision, recall, F1-score, ROC-AUC and the confusion matrix. The train/test split uses stratification so both sets keep the same class ratio, and the models give extra weight to the churn class.

## 4. What we did and why

### 4.1 Loaded and inspected the data

We loaded `BankChurners.csv`, displayed a random sample, printed the column names, checked data types and row counts with `info()`, and reviewed numerical summary statistics with `describe()`.

**Why:** This first check confirms the file loaded correctly, shows the dataset's size and types, and gives a quick view of the numerical ranges. It helps catch unexpected columns, incorrect data types, and implausible values early.

**What we found:** There are 10,127 records and 23 columns. The numeric measurements include customer age, credit limit, transaction amount, transaction count, and utilization ratio. Several columns are categorical, such as gender, education, income, card category, and attrition status.

### 4.2 Checked missing values and duplicate rows

We counted missing values and exact duplicate rows. The output showed **no missing values and no duplicate rows**. Imputers are still included in the preprocessing pipeline as a safeguard in case a different copy of the data has gaps.

**Why:** Missing values can prevent some analyses or model steps from working. Duplicate rows can make repeated observations count more than once and distort results.

**Usefulness:** This check tells us whether data-cleaning steps are necessary. Here, the dataset is complete as provided, and cleaning did not change its size.

### 4.3 Removed columns that should not be model inputs

Three groups of columns were excluded:

| Column(s) | Reason |
|---|---|
| `CLIENTNUM` | Only an identifier, not a behavior measurement |
| Two `Naive_Bayes_Classifier_*` columns | Scores produced using the attrition label, so they would leak the answer |
| `Avg_Open_To_Buy` | Exactly `Credit_Limit - Total_Revolving_Bal`, so it is redundant |

**Why:** A model that sees target-derived columns can look excellent on paper and still be useless in practice. Removing them keeps the evaluation honest.

### 4.4 Examined numerical feature distributions

Histograms were created for the numerical features, followed by boxplots. The customer ID and the target-derived columns were excluded from these plots because they are not ordinary behavioral measurements.

**Why:** Histograms show the shape and spread of a feature, including skew and concentration. Boxplots give a compact view of the median, quartiles, and values far from the central range.

**Usefulness:** These plots help identify features that may need closer inspection, guide the choice of scaling, and provide an initial view of possible outliers. Credit limit and transaction amount are clearly right-skewed. A point outside a boxplot's whiskers is only a statistical flag; it is not automatically a data error.

### 4.5 Examined relationships between numerical features

A correlation heatmap was used to visualize pairwise linear relationships among the numerical features.

**What we found:** `Total_Trans_Ct` and `Total_Trans_Amt` are strongly correlated (about 0.81), as are `Customer_Age` and `Months_on_book` (about 0.79). `Credit_Limit` and `Avg_Open_To_Buy` are almost perfectly correlated (about 0.996), which supports dropping `Avg_Open_To_Buy`.

**Why:** Highly related features can contain overlapping information. Correlation is a useful first check for redundancy and can help explain patterns before modeling.

**Usefulness:** The heatmap is a compact way to scan many pairs at once. Correlation does not prove that one feature causes another, and a low correlation does not rule out a more complex relationship. It also warns us that feature-importance values for related features should be read with care.

![Correlation heatmap](figures/correlation_heatmap.png)

### 4.6 Compared churn across categories

For each categorical feature, the notebook calculated the percentage of customers in each attrition class within that category and plotted the attrited-customer percentage.

**Why:** Raw counts can be misleading when categories have different numbers of customers. Percentages make category-level churn rates easier to compare.

**Examples from the output:**

- Churn was 17.36% for women and 14.62% for men.
- Education groups ranged from 15.20% for College and High School to 21.06% for Doctorate.
- Marital-status rates ranged from 15.13% for Married to 17.22% for Unknown.
- Income-category rates ranged from 13.48% for `$60K - $80K` to 17.33% for `$120K +`.
- Card-category rates ranged from 14.77% for Silver to 25.00% for Platinum.

```mermaid
xychart-beta
    title "Churn rate (%) by card category"
    x-axis [Platinum, Gold, Blue, Silver]
    y-axis "Churn rate (%)" 0 --> 30
    bar [25.00, 18.10, 16.10, 14.77]
```

**Usefulness:** These charts help identify groups for further investigation and communicate the patterns in an understandable way. Some categories are small: only 20 customers hold a Platinum card, so its 25% rate rests on 5 churners and is not stable. These are descriptive associations and do not show that the category causes churn.

### 4.7 Compared numerical features by attrition status

Boxplots were drawn for each numerical feature with separate boxes for existing and attrited customers. The average values per group show where the differences are:

| Feature (mean) | Existing | Attrited | Difference |
|---|---:|---:|---:|
| Total_Trans_Ct | 68.67 | 44.93 | -35% |
| Total_Trans_Amt | 4,655 | 3,095 | -34% |
| Total_Revolving_Bal | 1,257 | 673 | -46% |
| Avg_Utilization_Ratio | 0.30 | 0.16 | -46% |
| Total_Ct_Chng_Q4_Q1 | 0.74 | 0.55 | -26% |
| Total_Relationship_Count | 3.91 | 3.28 | -16% |
| Months_Inactive_12_mon | 2.27 | 2.69 | +18% |
| Contacts_Count_12_mon | 2.36 | 2.97 | +26% |
| Customer_Age | 46.26 | 46.66 | +1% |

**Why:** This allows a direct comparison of the two target groups, including their medians, spread, and unusual values.

**Usefulness:** Attrited customers transact less, carry smaller balances, hold fewer products and have been inactive and contacted more. Age is almost identical in both groups. A feature that looks different between groups may be helpful for prediction, but a visual difference alone does not establish that a feature is important in a model.

### 4.8 Detected possible outliers with the IQR rule

For each numerical feature, the notebook calculated the first quartile (Q1), third quartile (Q3), and interquartile range (IQR = Q3 - Q1). It flagged values below `Q1 - 1.5 x IQR` or above `Q3 + 1.5 x IQR`.

The largest flagged percentages in the full dataset were:

| Feature | IQR flags | Percentage |
|---|---:|---:|
| Credit_Limit | 984 | 9.72% |
| Avg_Open_To_Buy | 963 | 9.51% |
| Total_Trans_Amt | 896 | 8.85% |
| Contacts_Count_12_mon | 629 | 6.21% |
| Total_Amt_Chng_Q4_Q1 | 396 | 3.91% |

**Why:** IQR provides a consistent, simple way to find unusually distant values without assuming a normal distribution.

**Usefulness:** The summary helps prioritize which features to inspect. In this banking dataset, high credit limits or transaction amounts may be legitimate customer behavior, so the IQR result should not be treated as proof of an error.

### 4.9 Split the data and decided to keep the flagged rows

The target was mapped to numbers (`Existing Customer` = 0 and `Attrited Customer` = 1). The data was split 80/20 with stratification (`random_state=42`). The IQR check was then repeated on the **training data only**, using the continuous features.

| Stage | Result |
|---|---|
| Training set | 8,101 rows |
| Test set (kept unchanged) | 2,026 rows |
| Training rows flagged by IQR | 2,170 (26.79%) |
| Churn rate, all training rows | 16.07% |
| Churn rate, flagged rows | 13.55% |
| Churn rate if flagged rows were removed | 17.0% |

**Decision: all rows were kept.** Removing the flagged rows would discard more than a quarter of the training data, including real churners, and would change the class balance from 16.07% to 17.0%. High credit limits and transaction amounts are also genuine customer behavior, and the tree-based models are not sensitive to outliers.

**Why split first:** The test set is meant to represent unseen data. Calculating any threshold using it would let test information influence preprocessing.

### 4.10 Built the preprocessing pipeline

The preprocessing is placed **inside a scikit-learn `Pipeline`** together with each model:

- **Median imputation** for numerical values, if missing values occur later.
- **StandardScaler** for numerical features, which centers values around a mean of 0 and scales them to a standard deviation of 1.
- **Most-frequent imputation** for categorical values, if missing values occur later.
- **One-hot encoding** to turn categories into binary indicator columns. `handle_unknown='ignore'` allows the transformer to handle a category that did not appear in training. "Unknown" is kept as its own category.

| Column type | Count |
|---|---:|
| Numerical features | 13 |
| Categorical features | 5 |
| Model input columns after encoding | 36 |

**Why:** Many machine learning methods work better when numeric inputs are on comparable scales, and models need categorical values represented numerically. Because the pipeline is fitted on training folds only, no information from the validation or test data leaks into the learned scaling or categories.

### 4.11 Chose and explained the models

| Model | How it works | Role |
|---|---|---|
| Logistic Regression | Combines features with learned weights and gives a churn score between 0 and 1 | Simple baseline |
| Decision Tree | Splits customers with a series of yes/no questions | Easy-to-read rules |
| Random Forest | Bagging: many trees on random samples of rows and features, combined by voting | Reduces variance of one tree |
| XGBoost | Boosting: each new tree corrects the errors of the earlier trees, with regularisation | Usually strongest on tabular data |

Linear regression was not used because it predicts a continuous number, while churn is a yes/no problem.

**Class imbalance:** all four models give more weight to churners (`class_weight='balanced'`, or `scale_pos_weight` for XGBoost).

### 4.12 Tuned the models with cross-validation

`GridSearchCV` tried each listed setting using **5-fold stratified cross-validation on the training data only**. The best setting is the one with the highest **F1 score for churners**, which balances precision and recall.

| Model | Best hyperparameters |
|---|---|
| Logistic Regression | `C = 0.1` |
| Decision Tree | `max_depth = 10`, `min_samples_leaf = 1` |
| Random Forest | `n_estimators = 200`, `max_depth = None`, `min_samples_leaf = 3` |
| XGBoost | `n_estimators = 300`, `max_depth = 5`, `learning_rate = 0.1` |

**Why:** Tuning on the training data only keeps the test set untouched for the final check. F1 is used instead of accuracy because of the class imbalance.

### 4.13 Compared the models

| Model | CV accuracy | CV precision | CV recall | CV F1 | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | 0.9712 | 0.9012 | 0.9224 | **0.9116** | 0.9931 |
| Random Forest | 0.9575 | 0.8836 | 0.8479 | 0.8653 | 0.9866 |
| Decision Tree | 0.9317 | 0.7549 | 0.8526 | 0.8006 | 0.9081 |
| Logistic Regression | 0.8511 | 0.5231 | 0.8503 | 0.6475 | 0.9255 |

```mermaid
xychart-beta
    title "Cross-validation F1 score by model"
    x-axis ["XGBoost", "Random Forest", "Decision Tree", "Logistic Regression"]
    y-axis "F1 (churn class)" 0 --> 1
    bar [0.9116, 0.8653, 0.8006, 0.6475]
```

**What it tells us:** XGBoost has the highest F1 and was selected. Logistic Regression has good recall but very low precision, meaning it flags many customers who would have stayed.

### 4.14 Evaluated the selected model on the test set

Only the selected model (XGBoost) was evaluated on the test set, using the default 0.5 prediction rule.

| Metric | Value |
|---|---:|
| Accuracy | 0.9729 |
| Precision (churn) | 0.9193 |
| Recall (churn) | 0.9108 |
| F1 (churn) | 0.9150 |
| ROC-AUC | 0.9933 |

| | Predicted Existing | Predicted Attrited |
|---|---:|---:|
| **Actual Existing** | 1,675 (TN) | 26 (FP) |
| **Actual Attrited** | 29 (FN) | 296 (TP) |

The model caught **296 of 325** churners, missed 29, and raised 26 false alarms.

![Confusion matrix](figures/confusion_matrix.png)
![ROC curve](figures/roc_curve.png)

> **Note:** in an earlier version of the project a model had already been scored on this same test split, so it is not a completely unseen test set. The model choice itself used cross-validation only.

### 4.15 Error analysis and feature importance

Median values of key features for each prediction outcome:

| Feature (median) | Caught churner (TP) | Correct stayer (TN) | False alarm (FP) | Missed churner (FN) |
|---|---:|---:|---:|---:|
| Total_Trans_Ct | 43 | 71 | 49 | 51 |
| Total_Trans_Amt | 2,395 | 4,127 | 2,144.5 | 2,134 |
| Total_Ct_Chng_Q4_Q1 | 0.5255 | 0.722 | 0.56 | 0.639 |
| Total_Revolving_Bal | 0 | 1,333 | 596 | 1,227 |
| Total_Relationship_Count | 3 | 4 | 4 | 4 |
| Months_Inactive_12_mon | 3 | 2 | 2.5 | 2 |
| Contacts_Count_12_mon | 3 | 2 | 3 | 3 |

**What we found:** Missed churners look more like staying customers (more transactions and a higher revolving balance than caught churners). False alarms look more like churners (fewer transactions and a lower balance than correctly identified stayers). The missed group is only 29 customers, so this is an indication, not proof.

![Top 10 feature importances (XGBoost)](figures/feature_importance.png)

**Usefulness:** Built-in importance shows what the model relied on. It can be misleading when features are related (for example transaction count and amount) and it does not show what causes churn. The `Platinum` value should be read with caution because that group has only 20 customers.

### 4.16 Ranked customers for retention

Test customers were ranked by the model's churn score: the top 10% are **High** risk, the next 20% **Medium**, and the remaining 70% **Low**. These cut-offs are a proposed choice. The score is used only for ranking and should not be read as the exact chance of churn. The actual labels are used only to check the tiers.

| Risk tier | Customers | Actual churners | Churn rate | Median Trans_Ct | Median Revolving_Bal | Suggested action |
|---|---:|---:|---:|---:|---:|---|
| High | 202 | 200 | 99.0% | 42 | 0 | Personal contact about low card use; offer a usage incentive |
| Medium | 405 | 125 | 30.9% | 51 | 1,001 | Usage reminders or a small reward; monitor activity |
| Low | 1,419 | 0 | 0.0% | 73 | 1,341 | Normal service and regular re-scoring |

```mermaid
xychart-beta
    title "Share of all churners reached by contacting the top of the ranked list (%)"
    x-axis ["Top 10%", "Top 20%", "Top 30%"]
    y-axis "Churners reached (%)" 0 --> 100
    bar [61.5, 96.0, 100.0]
```

| Contact top | Customers contacted | Churners reached | % of all churners reached | % of contacted who churned |
|---|---:|---:|---:|---:|
| 10% | 202 | 200 | 61.5 | 99.0 |
| 20% | 405 | 312 | 96.0 | 77.0 |
| 30% | 607 | 325 | 100.0 | 53.5 |

**Usefulness:** A bank can contact only a limited number of customers. This table helps choose a contact size based on budget. It does **not** show how many customers would actually be retained, and the suggested actions are group-level proposals that have **not** been tested. The full ranked list is saved in `retention_priority.csv`.

## 5. Overall workflow

```mermaid
flowchart TD
    A[Load BankChurners.csv] --> B[Inspect shape, types and summary]
    B --> C[Check missing values and duplicates]
    C --> D[Drop ID, target-derived and redundant columns]
    D --> E[Explore target, distributions, correlations and churn by group]
    E --> F[Flag possible outliers with IQR and keep them]
    F --> G[Stratified 80/20 train-test split]
    G --> H[Pipeline: impute, scale, one-hot encode]
    H --> I[GridSearchCV with 5-fold stratified CV on 4 models]
    I --> J[Select XGBoost by cross-validation F1]
    J --> K[Evaluate once on the test set]
    K --> L[Error analysis and feature importance]
    L --> M[Rank customers into High / Medium / Low risk tiers]
    M --> N[Suggested retention actions]
```

## 6. Project structure

```
Customer-Churn-Prediction/
├── Churn_Prediction_Retention.ipynb        # full analysis from EDA to retention tiers
├── BankChurners.csv                        # dataset
├── model_comparison.csv                    # cross-validation results for the four models
├── retention_priority.csv                  # ranked test customers with risk tier and action
├── requirements.txt                        # Python dependencies
├── Churn_Prediction_Retention_Report.pdf   # project report
├── README.md
└── figures/                                # plots saved by the notebook
```

### How to run

```bash
git clone https://github.com/TheKrishna247/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
pip install -r requirements.txt
jupyter notebook Churn_Prediction_Retention.ipynb
```

Run all cells from top to bottom. Keep `BankChurners.csv` in the same folder as the notebook. The notebook sets `random_state=42` throughout, but results can still differ slightly across library versions.

## 7. Limitations and future work

**Limitations**

- **Same-period behaviour:** the behaviour features cover the same period as the churn label, so the model finds customers who already look disengaged. It is not proven to give early warning.
- The data is a single snapshot.
- Some early EDA used the full dataset before the split.
- The test split had been used to score a model in an earlier version, so the test numbers may be slightly optimistic.
- `Gender` is a model input and fairness was not checked.
- KNN, SVM and AdaBoost were tried in an earlier run and left out. AdaBoost scored close to XGBoost (CV F1 0.908), so XGBoost should not be described as clearly the best boosting method.
- Hyperparameter grids were small and the default 0.5 prediction rule was used.
- The retention actions are untested, and the tier results apply to this test set only.

**Future work**

- Predict later churn from earlier-period behaviour to build a true early-warning model.
- Tune the decision threshold using the cost of missed churners and false alarms.
- Add customer value and contact cost to rank customers by expected benefit, not risk alone.
- Calibrate probabilities and explain individual predictions with SHAP.
- Check fairness across gender and age groups, and try wider hyperparameter grids.
- Test the retention actions on a treatment group and compare with a control group.

## 8. Conclusion

The analysis shows that the dataset is complete, contains 10,127 records, and has a class imbalance with 16.07% attrited customers. After removing identifier, target-derived and redundant columns, a leakage-free pipeline was built and four models were tuned with cross-validation. XGBoost was selected and reached an F1 of 0.915 and a ROC-AUC of 0.993 on the test set, catching 296 of 325 churners. Transaction count, revolving balance and number of products were the features it relied on most.

Customers were then ranked into risk tiers, and contacting the top 20% would reach 96% of the churners in the test set. The main points to remember are that the behaviour data overlaps with the churn period, so the model detects disengagement rather than predicting it early, and that the retention actions are proposals that still need to be tested.
