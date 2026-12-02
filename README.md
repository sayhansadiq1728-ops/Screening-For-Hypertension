# Screening-For-Hypertension
This project uses the Framingham Heart Study (4,434 people) to build ML models that predict hypertension without measuring blood pressure. Logistic Regression performed best, identifying 78% of hypertensive cases, and a simple model using only age, BMI and heart rate worked almost as well.
# Hypertension Prediction without Blood-Pressure Measurement

## 1. Project Overview
This project uses machine learning to predict whether a person has hypertension (high blood pressure) **without using any blood-pressure readings**, based on demographic, lifestyle and clinical information.

The aim is to support screening in primary care: identifying people who are most likely to be hypertensive so that blood-pressure checks can be prioritised for them.

The project uses the Framingham Heart Study teaching dataset and compares **Logistic Regression**, **Random Forest** and **Gradient Boosting** classification models. It also investigates whether hyperparameter tuning, decision-threshold adjustment and feature selection can improve performance.

## 2. Dataset
**Dataset:** Framingham Heart Study (NHLBI teaching dataset)

- **Source:** [Kaggle – Framingham Heart Study](https://www.kaggle.com/datasets/shreyjain601/framingham-heart-study)
- **Raw records:** 11,627 examination records from 4,434 participants (39 columns)
- **Records used:** 4,434 (one baseline examination per participant)
- **Task:** Binary classification
- **Target:** `PREVHYP` (0 = No hypertension, 1 = Hypertension)
- **Class balance:** approximately 68% no hypertension / 32% hypertension
- **Licence:** [CC0: Public Domain](https://creativecommons.org/publicdomain/zero/1.0/)

The dataset contains health measurements and history for participants of the Framingham Heart Study, a long-running cardiovascular cohort study in Massachusetts, USA. Features include age, sex, BMI, cholesterol, glucose, heart rate, smoking status, education, diabetes and previous heart disease or stroke.

The NHLBI teaching version is anonymised for educational use and is not intended for research publication.

## 3. Methodology
The dataset was explored and prepared before training and evaluating the machine learning models.

The main steps included:

- **Removing repeated records:** each participant appears up to three times (one row per examination). Only the first examination (`PERIOD = 1`) was kept, so that no person appears in both the training and test sets.
- **Preventing data leakage:** blood-pressure columns (`SYSBP`, `DIABP`, `BPMEDS`) were removed because they define hypertension. Identifiers and future follow-up outcomes (e.g. `DEATH`, `STROKE`, `HYPERTEN`, `TIME*` columns) were also removed, as they would not be known at screening time.
- **Data quality checks:** checking for missing values, duplicate records, impossible values and inconsistent smoking records.
- **Splitting the data** into 80% training data and 20% testing data. Stratification maintained the proportion of hypertensive participants in both sets, and `random_state=42` ensured a reproducible split.
- **Exploratory data analysis** on the training set only, including class balance, box plots, a correlation heatmap and a confounding check between smoking and age.
- **Pre-processing inside a scikit-learn Pipeline:** median imputation for missing values and standard scaling (for Logistic Regression), so that pre-processing is learned only from training data.
- **Training** Logistic Regression, Random Forest and Gradient Boosting models, using class weighting to address the class imbalance.
- **Tuning** all models with `GridSearchCV` and five-fold stratified cross-validation, using F1-score to select the best configuration.
- **Evaluating** the models on the test set using accuracy, precision, recall, F1-score and ROC-AUC, with confusion matrices and ROC curves.
- **Further analysis:** comparing performance on seen (training) and unseen (test) data to check for overfitting, feature importance (coefficients, impurity and permutation importance), decision-threshold tuning, and a simplified model using only the three most important features.

## 4. Models and Results
Three tuned models were evaluated on the test dataset (887 participants):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.687 | 0.510 | 0.717 | 0.596 | 0.773 |
| Random Forest | 0.664 | 0.487 | 0.766 | 0.595 | 0.765 |
| Gradient Boosting | 0.660 | 0.482 | 0.759 | 0.590 | 0.765 |

All three models reached a similar performance level, suggesting that the available features limit performance rather than the choice of algorithm. Hyperparameter tuning greatly improved the Random Forest, which overfitted with default settings (training F1 = 1.000 vs cross-validated F1 = 0.417).

**Logistic Regression was selected as the final model** because it achieved the highest ROC-AUC and is the easiest to interpret. With a tuned decision threshold of 0.45, it identified **78% of hypertensive participants** in the test set.

Age, BMI and resting heart rate were the most important features. A simplified model using only these three features performed almost as well as the full model (ROC-AUC 0.767 vs 0.773).

## 5. Repository Contents
| File | Description |
|---|---|
| `Hypertension_Prediction.ipynb` | Annotated Google Colab notebook containing all code, outputs and figures |
| `README.md` | Project overview and instructions for running the code |

## 6. How to Run
### Google Colab
1. Download `archive.zip` from this repository, or visit the [Framingham Heart Study dataset on Kaggle](https://www.kaggle.com/datasets/shreyjain601/framingham-heart-study), click **Download** and keep the file zipped (rename it to `archive.zip` if necessary).
2. Ensure the ZIP file contains `Framingham Dataset.csv`.
3. Open [Google Colab](https://colab.research.google.com/) and select **File → Open notebook → GitHub**.
4. Enter the repository URL: `https://github.com/YOUR-USERNAME/YOUR-REPO-NAME`
5. Select `Hypertension_Prediction.ipynb` and open it.
6. Open the **Files** panel on the left-hand side of Colab and upload `archive.zip`.
7. Select **Runtime → Run all** to run the notebook from beginning to end.

The notebook will extract and load the dataset automatically. The full run takes approximately 5–10 minutes, mainly due to hyperparameter tuning.

**Note:** files uploaded to Colab are deleted when the session ends. If the session disconnects, upload `archive.zip` again and select **Runtime → Run all**.

## 8. Acknowledgements
- Data: Framingham Heart Study, National Heart, Lung, and Blood Institute (NHLBI), via Kaggle.
