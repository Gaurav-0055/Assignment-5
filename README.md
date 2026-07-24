# Assignment-5
# Employee Attrition Prediction using Decision Tree and Random Forest Classification

| Field | Details |
|---|---|
| Name | Gaurav Gour |
| Registration No. | 23BSA10096 |
| Application No. | IN26011516 |
| Batch No. | 1A |
| Assignment | AI-ML Assignment – 5 |

---

## Objective

The objective of this assignment is to predict employee attrition (whether an employee is likely to leave the organization) using demographic, professional, and work-related attributes. Two classification models — a **Decision Tree Classifier** and a **Random Forest Classifier** — were developed and their performances were compared to identify which approach better predicts employee attrition.

---

## Dataset Link

**IBM HR Analytics Employee Attrition & Performance Dataset** (Kaggle)
https://www.kaggle.com/datasets/pavansubhasht/ibm-hranalytics-attrition-dataset

> Note: The dataset is not included in this repository. Please download it directly from the Kaggle link above and place it in the project directory before running the notebook.

---

## Libraries Used

- `pandas` — data loading and manipulation
- `numpy` — numerical operations
- `matplotlib` — plotting
- `seaborn` — statistical visualizations
- `scikit-learn` (`sklearn`) —
  - `train_test_split` — splitting data into training and testing sets
  - `LabelEncoder` — encoding categorical variables
  - `DecisionTreeClassifier` — Decision Tree model
  - `RandomForestClassifier` — Random Forest model
  - `accuracy_score`, `precision_score`, `recall_score`, `f1_score` — evaluation metrics
  - `confusion_matrix`, `ConfusionMatrixDisplay` — confusion matrix visualization
  - `classification_report` — detailed per-class metrics

---

## Methodology

1. **Data Understanding**
   - Loaded the dataset using Pandas and inspected the first five records.
   - Identified numerical features, categorical features, and the target variable (`Attrition`).
   - Reviewed dataset info and summary statistics for both numerical and categorical columns.

2. **Data Preprocessing**
   - Checked for missing values (none found in the dataset).
   - Removed non-informative columns: `EmployeeCount`, `StandardHours`, `Over18`, and `EmployeeNumber` (constant or purely identifier columns with no predictive value).
   - Encoded all categorical variables, including the target (`Attrition`), using `LabelEncoder`.
   - Split the dataset into 80% training data and 20% testing data using a stratified split to preserve class proportions.

3. **Model Development**
   - Trained a **Decision Tree Classifier** on the training set.
   - Trained a **Random Forest Classifier** with **100 estimators** on the same training set.
   - Generated predictions from both models on the held-out test set.

4. **Model Evaluation and Comparison**
   - Evaluated both models using Accuracy, Precision, Recall, and F1-Score.
   - Generated confusion matrices for both models.
   - Generated a feature importance plot for the Random Forest model to identify the strongest predictors of attrition.

5. **Conclusion**
   - Compared model performance and discussed the trade-offs between the two approaches.

---

## Results

### Overall Performance Metrics

| Model          | Accuracy | Precision | Recall   | F1-Score |
|----------------|:--------:|:---------:|:--------:|:--------:|
| Decision Tree  | 0.7823   | 0.3191    | 0.3191   | 0.3191   |
| Random Forest  | 0.8435   | 0.5455    | 0.1277   | 0.2069   |

### Classification Reports

**Decision Tree**

| Class        | Precision | Recall | F1-Score | Support |
|--------------|:---------:|:------:|:--------:|:-------:|
| No           | 0.87      | 0.87   | 0.87     | 247     |
| Yes          | 0.32      | 0.32   | 0.32     | 47      |
| **Accuracy** |           |        | **0.78** | 294     |
| Macro Avg    | 0.59      | 0.59   | 0.59     | 294     |
| Weighted Avg | 0.78      | 0.78   | 0.78     | 294     |

**Random Forest**

| Class        | Precision | Recall | F1-Score | Support |
|--------------|:---------:|:------:|:--------:|:-------:|
| No           | 0.86      | 0.98   | 0.91     | 247     |
| Yes          | 0.55      | 0.13   | 0.21     | 47      |
| **Accuracy** |           |        | **0.84** | 294     |
| Macro Avg    | 0.70      | 0.55   | 0.56     | 294     |
| Weighted Avg | 0.81      | 0.84   | 0.80     | 294     |

### Confusion Matrices

**Decision Tree**

|              | Predicted: No | Predicted: Yes |
|--------------|:--------------:|:---------------:|
| **Actual: No**  | 215 | 32 |
| **Actual: Yes** | 32  | 15 |

**Random Forest**

|              | Predicted: No | Predicted: Yes |
|--------------|:--------------:|:---------------:|
| **Actual: No**  | 242 | 5  |
| **Actual: Yes** | 41  | 6  |

Confusion matrices for both models and a feature importance plot for the Random Forest model are available in the notebook (`Assignment-5.ipynb`).

### Feature Importance (Random Forest, Top 5)

| Rank | Feature          | Importance Score |
|:----:|------------------|:-----------------:|
| 1    | MonthlyIncome    | ≈ 0.073 |
| 2    | Age              | ≈ 0.069 |
| 3    | TotalWorkingYears| ≈ 0.066 |
| 4    | HourlyRate       | ≈ 0.054 |
| 5    | DailyRate        | ≈ 0.053 |

The full top-15 ranking, including `MonthlyRate`, `DistanceFromHome`, `YearsAtCompany`, `OverTime`, `NumCompaniesWorked`, `PercentSalaryHike`, `YearsWithCurrManager`, `JobRole`, `EnvironmentSatisfaction`, and `YearsInCurrentRole`, is available in the notebook.

---

## Model Comparison

- **Random Forest achieved higher overall accuracy (84.35%) than the Decision Tree (78.23%)** and also achieved substantially higher precision on the minority ("Yes"/attrition) class (0.55 vs. 0.32), indicating that when Random Forest predicts an employee will leave, it is correct more often.
- **The Decision Tree achieved higher recall on the minority class (0.32 vs. 0.13)**, meaning it identified a larger proportion of actual attrition cases, though at the cost of more false positives and lower overall accuracy.
- **Random Forest is heavily biased toward the majority ("No") class**, correctly classifying 242 of 247 non-attrition cases but only 6 of 47 attrition cases — a direct consequence of class imbalance in the dataset (247 "No" vs. 47 "Yes" in the test set) combined with the ensemble's tendency to favor the majority class when trees are trained on bootstrapped samples.
- **The Decision Tree, while less accurate overall, is comparatively more balanced between classes**, since a single tree is more prone to fitting the boundaries of the minority class directly, at the expense of overfitting noise.
- Taken together, Random Forest is the stronger model on aggregate metrics (accuracy, F1-score, precision), but for a business use case where **catching potential attrition cases (recall) matters more than overall accuracy**, the class imbalance would need to be addressed (e.g., via class weighting or resampling) before deploying either model in practice.

### Bonus: Hyperparameter Tuning Experiment

The `max_depth` parameter of the Decision Tree was tuned from its default (unlimited depth) to `max_depth = 5`.

| Configuration                        | Accuracy |
|---------------------------------------|:--------:|
| Default Decision Tree                 | 0.7823   |
| Tuned Decision Tree (max_depth = 5)   | 0.8435   |

Restricting `max_depth` to 5 improved test accuracy from 78.23% to 84.35%. By limiting how deep the tree can grow, the model is prevented from memorizing noise in the training data and instead learns broader, more generalizable decision rules — directly reducing overfitting, which is the primary weakness of unconstrained Decision Trees.

---

## Conclusion

In this project, both a Decision Tree and a Random Forest classifier were trained to predict employee attrition using the IBM HR Analytics dataset. Based on the evaluation metrics, the **Random Forest model performed better overall**, achieving higher accuracy (84.35% vs. 78.23%), a higher F1-score, and considerably higher precision on the attrition class compared to the single Decision Tree. However, the Decision Tree achieved better recall on the minority class, illustrating that "better" depends on which metric is prioritized for the business problem at hand.

Random Forest often outperforms a single Decision Tree because it builds many trees on different bootstrapped samples and random subsets of features, then aggregates their predictions through majority voting. This ensemble approach reduces the variance and overfitting that individual decision trees are prone to, since no single noisy or unrepresentative tree can dominate the final prediction, resulting in a more stable and generalizable model.

A key limitation of Decision Trees is that they are highly sensitive to small changes in the training data — a slightly different sample can produce a completely different tree structure, making the model unstable and prone to overfitting when grown to full depth without pruning or depth constraints.

A limitation of Random Forest, on the other hand, is reduced interpretability: while a single Decision Tree can be visualized and explained rule by rule, a forest of 100 trees behaves more like a black box, making it harder to explain individual predictions to non-technical stakeholders, even though aggregate feature importance scores partially compensate for this. Random Forests are also more computationally expensive to train and use for inference, and, as observed in this dataset, can be more susceptible to bias toward the majority class under class imbalance if not explicitly addressed.
