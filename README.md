# Message Intelligence - Spam Classification Practical

## Project Overview

This project focuses on building machine learning classification models using the Message Intelligence Dataset.

The main objective is to classify messages as Spam or Ham using different machine learning algorithms.

## Dataset

Dataset Name: Message Intelligence Dataset

Total Records: 5200

Target Variable: `spam_label`

Input Features:
- message_length
- word_count
- num_urls
- num_digits
- num_special_chars
- spam_keyword_score
- legit_keyword_score
- sender_activity_score
- sender_account_age_days
- messages_sent_last_24h
- hour_of_day
- day_of_week

## Project Workflow

### Part A: Theory
- Conditional Probability
- Bayes' Theorem
- Naive Bayes Classifier
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Types of Classification Algorithms

### Part B: Dataset Understanding and Preparation
- Load the dataset using Pandas.
- Identify input features and target variable.
- Handle missing values using SimpleImputer.
- Apply feature scaling using StandardScaler.
- Split the dataset into training and testing sets.
- Training data: 80%
- Testing data: 20%

### Part C: K-Nearest Neighbors (KNN)
- Implement KNN classifier.
- Experiment with different K values.
- Compare distance metrics:
  - Euclidean
  - Manhattan
  - Chebyshev
- Identify misclassified messages.

### Part D: Support Vector Machine (SVM)
- Implement Linear Kernel.
- Implement RBF Kernel.
- Implement Polynomial Kernel.
- Analyze support vectors and margin separation.
- Compare SVM performance with KNN.

### Part E: Naive Bayes Classifier
- Implement Gaussian Naive Bayes.
- Implement Bernoulli Naive Bayes.
- Calculate conditional probabilities.
- Apply Bayes' Theorem.
- Compare theoretical probabilities with model predictions.

### Part F: Model Comparison and Evaluation

Evaluate models using:
- Accuracy
- Precision
- Recall
- F1 Score

Compare:
- KNN
- SVM
- Gaussian Naive Bayes
- Bernoulli Naive Bayes

### Part G: Final Analysis and Reporting
- Analyze strengths and weaknesses of classifiers.
- Understand probability assumptions in Naive Bayes.
- Compare interpretability and performance.
- Provide business recommendations for real-world deployment.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook
- Matplotlib

## Machine Learning Algorithms

1. K-Nearest Neighbors (KNN)
2. Support Vector Machine (SVM)
3. Gaussian Naive Bayes
4. Bernoulli Naive Bayes

## Model Evaluation Results

| Model | Accuracy |
|---|---:|
| KNN | 100% |
| SVM Linear | 100% |
| SVM RBF | 100% |
| SVM Polynomial | 100% |
| Gaussian Naive Bayes | 99.90% |
| Bernoulli Naive Bayes | 100% |

Note: These are results from the current train-test experiment.
Further validation using cross-validation is recommended.

## Installation

Install the required libraries:

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
