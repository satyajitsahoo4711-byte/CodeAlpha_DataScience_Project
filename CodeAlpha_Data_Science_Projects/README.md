# CodeAlpha Data Science Internship Projects

This repository contains two beginner-friendly projects:
1. Iris Flower Classification (classification)
2. Sales Prediction using Python (regression)

## Tools
Python, Pandas, NumPy, Matplotlib, Scikit-learn, Joblib.

## Setup (Windows)
1. Install Python 3.10 or newer.
2. Open Command Prompt in this folder.
3. Create an environment: `python -m venv .venv`
4. Activate it: `.venv\\Scripts\\activate`
5. Install libraries: `pip install -r requirements.txt`
6. Run a project:
   - `python iris_classification.py`
   - `python sales_prediction.py`

The Iris dataset is included in `data/iris.csv`.
The Sales project downloads the public ISLR Advertising dataset the first time it runs.
Internet is required for that first download. Dataset source:
https://github.com/ibvandersluis/islr/blob/master/Advertising.csv

## Project 1: Iris Flower Classification
Inputs: sepal length, sepal width, petal length, petal width.
Target: species (setosa, versicolor, virginica).
Model: Random Forest Classifier.
Outputs: accuracy, classification report, confusion matrix image, saved model.

## Project 2: Sales Prediction
Inputs: TV, radio and newspaper advertising budgets.
Target: sales.
Model: Linear Regression.
Outputs: MAE, RMSE, R-squared, actual-vs-predicted graph, saved model.

## Important
Run the scripts before writing final performance numbers in your report. Model scores can vary slightly with library versions.
The Advertising dataset is a small educational dataset. Its results show association in this dataset and do not prove that advertising alone causes sales changes.

## Suggested GitHub repository
`CodeAlpha_DataScience_Projects`

Upload the complete contents of this folder to a public GitHub repository. Do not upload `.venv/` or other unnecessary environment files.
