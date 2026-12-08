# Heart Failure Data Analysis and Prediction

[![CI](https://github.com/SameeulKhondokerJisan/heart-failure-data-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/SameeulKhondokerJisan/heart-failure-data-analysis/actions/workflows/ci.yml)

Exploratory analysis of 12 clinical features of 299 heart-failure patients (correlations, distributions, summary statistics), followed by three classifiers that predict death during the follow-up period.

## Dataset

- **File**: `heart_failure_clinical_records_dataset.csv` (299 patients)
- **Source**: [Kaggle, Heart Failure Prediction dataset](https://www.kaggle.com/code/karnikakapoor/heart-failure-prediction-ann/input)
- **Features**: `age`, `anaemia`, `creatinine_phosphokinase`, `diabetes`, `ejection_fraction`, `high_blood_pressure`, `platelets`, `serum_creatinine`, `serum_sodium`, `sex`, `smoking`, `time`
- **Target**: `DEATH_EVENT` (binary)

## Method

The features are standardised and split 70/30 (`random_state=25`). Support vector machine, k-nearest neighbours and logistic regression models are trained and evaluated with a confusion matrix and a classification report.

## Results

Test-set accuracy (90 patients):

| Model | Accuracy |
|---|---|
| Logistic Regression | 0.84 |
| Support Vector Machine | 0.78 |
| K-Nearest Neighbors | 0.72 |

The test set is small, so these figures have wide uncertainty.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook heart_failure.ipynb
```

## Reproducibility check

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The test runs the notebook from top to bottom and checks that the three accuracies above come out again. GitHub Actions runs it on every push and pull request.

## Tech stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter

## Author

Sameeul Khondoker Jisan · [Portfolio](https://sameeulkhondokerjisan.github.io/my-portfolio/) · [LinkedIn](https://www.linkedin.com/in/mrkhondoker/)
