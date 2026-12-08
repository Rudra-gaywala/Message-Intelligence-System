# Message Intelligence --- Spam Classification Practical

## Project overview

This Jupyter Notebook (`pr_4.ipynb`) contains a machine-learning
practical based on the **Message Intelligence Dataset**. Its goal is to
classify messages using the `spam_label` target.

The notebook currently includes: - Short theory answers on conditional
probability, Bayes' theorem, Naive Bayes assumptions, K-Nearest
Neighbors (KNN), Support Vector Machine (SVM), and classifier types. -
Dataset loading and exploratory inspection. - Feature/target separation,
train-test splitting, missing-value imputation, and feature scaling. -
KNN classification, experiments with different values of K,
distance-metric comparisons, and a misclassification count. - SVM
implementation with Linear and RBF kernels.

## Dataset

The notebook loads this CSV file:

``` text
Message_Intelligence_Dataset_5200 - Message_Intelligence_Dataset_5200.csv.csv
```

Place the dataset in the same directory as the notebook, or update the
path in the `pd.read_csv()` cell.

The notebook uses `spam_label` as the target. It removes `message_id`,
`message_text`, and `timestamp` from the input features, and uses the
remaining columns as numeric predictors.

## Notebook workflow

### Part A --- Theory

Brief answers covering: 1. Conditional probability. 2. Bayes' theorem
and its role in classification. 3. The conditional-independence
assumption in Naive Bayes. 4. The working principles of KNN and SVM. 5.
Distance-based, probabilistic, and margin-based classifiers.

### Part B --- Dataset loading and preparation

The notebook: 1. Imports NumPy, pandas, and selected scikit-learn tools.
2. Loads the CSV dataset. 3. Inspects the data using `head()`,
`isnull().sum()`, `info()`, and `describe()`. 4. Separates predictors
(`x`) and target (`y`). 5. Splits the data into training and testing
sets using an 80:20 split and `random_state=42`. 6. Imputes missing
values with the median, fitting the imputer on training data only. 7.
Scales features with `StandardScaler`, fitting the scaler on training
data only. 8. Prints the shapes of the resulting training and testing
arrays.

### Part C --- K-Nearest Neighbors

The notebook: - Trains a KNN classifier with `n_neighbors=5`. -
Generates predictions and calculates accuracy. - Experiments with K
values of 3, 5, 7, 9, 11, 15, and 21. - Compares Euclidean, Manhattan,
and Chebyshev distance metrics using K=5. - Identifies and counts
test-set misclassifications for the K=5 model.

### Part D --- Support Vector Machine

The visible notebook cells implement: - An SVM classifier with a Linear
kernel. - An SVM classifier with an RBF kernel.

**Scope note:** The uploaded notebook currently ends after creating the
RBF-kernel SVM model. Polynomial-kernel SVM, support-vector/margin
analysis, Naive Bayes implementation, full model comparison, and final
reporting are not present in this notebook version.

## Requirements

Install the following Python packages:

``` bash
pip install numpy pandas scikit-learn jupyter
```

## How to run

1.  Download or copy `pr_4.ipynb` into your working folder.

2.  Place the dataset CSV in the same folder.

3.  Install the required packages.

4.  Open a terminal in that folder and start Jupyter:

    ``` bash
    jupyter notebook
    ```

5.  Open `pr_4.ipynb`.

6.  Run the notebook cells from top to bottom.

You can also open the notebook in Visual Studio Code with the Jupyter
extension installed.

## Important implementation notes

-   The train-test split is performed before imputation and scaling,
    which helps prevent preprocessing data leakage.
-   The imputer and scaler are fitted on the training data and then
    applied to the test data.
-   `r2_score` appears in the KNN section. Since this is a
    classification task, prefer classification metrics such as
    **accuracy, precision, recall, and F1-score** when evaluating
    classifier performance.
-   The notebook's KNN misclassification check uses the predictions from
    the K=5 model (`y_pred_knn`).

## Project structure

``` text
project-folder/
├── pr_4.ipynb
├── Message_Intelligence_Dataset_5200 - Message_Intelligence_Dataset_5200.csv.csv
└── README.md
```

## Target label

The notebook uses `spam_label` as the target variable. Check the dataset
or its documentation for the exact meaning of each encoded label (for
example, which numeric value represents spam and which represents
legitimate messages).
