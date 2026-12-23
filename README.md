# Employee Attrition Prediction

Tests whether HR, survey and attendance data can predict which employees leave.

**Result:** no model reliably identified leavers.

## Data

Synthetic data modelled on the IBM HR Analytics structure. 4,410 employees, joined on `EmployeeID`.

## Method

1. Average daily working hours from the attendance files.
2. Remove constant columns and one-hot encode categories.
3. Drop `EmployeeID` from the model features.
4. Split 80/20, stratified by attrition.
5. Impute and scale using the training data, then apply SMOTE to the training data only.
6. Compare five classifiers on the untouched test set.

## Results

Test set: 882 employees, of whom 146 left. Precision, recall and F1 are for leavers.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest | 0.83 | 0.00 | 0.00 | 0.00 |
| Decision Tree | 0.70 | 0.19 | 0.26 | 0.22 |
| SVC | 0.71 | 0.16 | 0.17 | 0.16 |
| KNN | 0.47 | 0.17 | 0.54 | 0.25 |
| Logistic Regression | 0.50 | 0.15 | 0.42 | 0.22 |

Predicting that nobody leaves would also score about 0.83 accuracy. The attrition labels appear largely unrelated to the features.

## How to run

```bash
pip install -r requirements.txt
```

Then open the notebook and run all cells.
