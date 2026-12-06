# CodeAlpha Data Science Internship – Project Report

**Intern name:** [Your full name]  
**Domain:** Data Science  
**Organization:** CodeAlpha  
**Tools:** Python, Pandas, NumPy, Matplotlib, Scikit-learn

---

# Task 1: Iris Flower Classification

## 1. Objective
Build a machine-learning classification model that predicts an Iris flower species from four measurements.

## 2. Dataset
The dataset contains sepal length, sepal width, petal length, petal width and species. It contains three classes: setosa, versicolor and virginica.

## 3. Methodology
1. Load and inspect the dataset.
2. Check missing values.
3. Separate input features and target.
4. Split into 80% training and 20% testing data.
5. Train a Random Forest Classifier.
6. Evaluate using accuracy, precision, recall, F1-score and a confusion matrix.

## 4. Results
After running `iris_classification.py`, insert the actual accuracy and attach `outputs/iris_confusion_matrix.png`.

**Accuracy:** [Enter your run's score]  
**Observation:** [Explain which classes were predicted correctly and whether any were confused.]

## 5. Conclusion
The project demonstrates supervised classification using flower measurements. The model can classify the three Iris species based on the provided features.

---

# Task 2: Sales Prediction using Python

## 1. Objective
Predict sales using advertising expenditure across TV, radio and newspaper channels.

## 2. Dataset
The ISLR Advertising dataset has 200 observations and includes TV, radio, newspaper and sales columns. Spending and sales are represented in thousands in the commonly distributed dataset.

## 3. Methodology
1. Load the Advertising dataset.
2. Inspect rows, columns and missing values.
3. Clean numeric columns.
4. Explore feature correlations.
5. Split into 80% training and 20% testing data.
6. Train a Linear Regression model.
7. Evaluate with MAE, RMSE and R-squared.
8. Plot actual vs predicted sales.

## 4. Results
After running `sales_prediction.py`, enter the printed metrics and attach `outputs/sales_actual_vs_predicted.png`.

**MAE:** [Enter result]  
**RMSE:** [Enter result]  
**R-squared:** [Enter result]  
**Observation:** [Describe how close predictions are to actual sales.]

## 5. Conclusion
The project demonstrates regression for estimating sales from advertising budgets. The results describe patterns in this educational dataset and should not be interpreted as proof of causation.

---

# Overall Learning
I learned how to load and clean datasets, explore data, split training and testing sets, train machine-learning models, evaluate predictions and communicate results with graphs.
