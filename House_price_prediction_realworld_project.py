# ============================================================
# HOUSE PRICE PREDICTION USING LINEAR REGRESSION
# REAL-WORLD DATA SCIENCE PROJECT
# ============================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =========================
# LOAD DATASET
# =========================


df = pd.read_csv("AmesHousing.csv")

# =========================
# RENAME COLUMNS
# =========================

df = df.rename(columns={

    'SalePrice': 'Sale Price',

    'Gr Liv Area': 'Ground Living Area',

    'Overall Qual': 'Overall Quality',

    'Overall Cond': 'Overall Condition',

    'Year Built': 'Year Built',

    'Year Remod/Add': 'Year Remodeled',

    'Garage Area': 'Garage Area',

    'Garage Cars': 'Garage Capacity',

    'TotRms AbvGrd': 'Total Rooms Above Ground',

    'Bedroom AbvGr': 'Bedrooms Above Ground',

    'Full Bath': 'Full Bathrooms',

    'Half Bath': 'Half Bathrooms',

    'BsmtFin SF 1': 'Basement Finished Area',

    'Total Bsmt SF': 'Total Basement Area',

    '1st Flr SF': 'First Floor Area',

    '2nd Flr SF': 'Second Floor Area',

    'Lot Area': 'Lot Area',

    'Mas Vnr Area': 'Masonry Veneer Area'

})

# =========================
# VIEW DATASET
# =========================

print("\nFIRST 5 ROWS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nDATASET INFORMATION")
print(df.info())

# =========================
# CHECK MISSING VALUES
# =========================

print("\nMISSING VALUES")
print(df.isnull().sum())

# =========================
# KEEP ONLY NUMERICAL COLUMNS
# =========================

df = df.select_dtypes(include=np.number)

# =========================
# REMOVE MISSING VALUES
# =========================

df = df.dropna()

print("\nNEW DATASET SHAPE")
print(df.shape)

# =========================
# DESCRIPTIVE STATISTICS
# =========================

print("\nSTATISTICAL SUMMARY")
print(df.describe())

# ============================================================
# VISUALIZATIONS
# ============================================================

# =========================
# GRAPH 1
# SALE PRICE DISTRIBUTION
# =========================

plt.figure(figsize=(10,6))

sns.histplot(
    df['Sale Price'],bins=40, kde=True)

plt.title("Distribution of House Sale Prices",fontsize=16)

plt.xlabel( "Sale Price", fontsize=12)

plt.ylabel("Number of Houses",fontsize=12)

plt.tight_layout()

plt.show()

# =========================
# GRAPH 2
# GROUND LIVING AREA VS SALE PRICE
# =========================

plt.figure(figsize=(10,6))

sns.scatterplot(
    x=df['Ground Living Area'],
    y=df['Sale Price']
)

plt.title("Ground Living Area vs Sale Price",fontsize=16)

plt.xlabel("Ground Living Area",fontsize=12)

plt.ylabel("Sale Price",fontsize=12)

plt.tight_layout()

plt.show()

# =========================
# GRAPH 3
# OVERALL QUALITY DISTRIBUTION
# =========================

plt.figure(figsize=(10,6))

sns.countplot( x=df['Overall Quality'])

plt.title( "Distribution of Overall House Quality",fontsize=16)

plt.xlabel("Overall Quality Rating",fontsize=12)

plt.ylabel("Count",fontsize=12)

plt.tight_layout()

plt.show()

# =========================
# GRAPH 4
# TOP FEATURES AFFECTING SALE PRICE
# =========================

top_corr = df.corr(numeric_only=True)['Sale Price'].sort_values( ascending=False)[1:11]

plt.figure(figsize=(12,6))

sns.barplot(x=top_corr.values,y=top_corr.index)

plt.title("Top Features Affecting House Sale Price",fontsize=16)

plt.xlabel("Correlation Value",fontsize=12)

plt.ylabel(  "Features",fontsize=12)

plt.tight_layout()

plt.show()

# ============================================================
# FEATURE SELECTION
# ============================================================

X = df.drop("Sale Price", axis=1)

y = df["Sale Price"]

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAINING DATA SHAPE")
print(X_train.shape)

print("\nTESTING DATA SHAPE")
print(X_test.shape)

# ============================================================
# BUILD LINEAR REGRESSION MODEL
# ============================================================

model = LinearRegression()

model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY")

# ============================================================
# PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)

print("\nPREDICTED VALUES")
print(y_pred[:10])

# ============================================================
# MODEL EVALUATION
# ============================================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION")

print("\nMean Absolute Error:")
print(mae)

print("\nMean Squared Error:")
print(mse)

print("\nRoot Mean Squared Error:")
print(rmse)

print("\nR2 Score:")
print(r2)

# ============================================================
# GRAPH 5
# ACTUAL VS PREDICTED VALUES
# ============================================================

plt.figure(figsize=(10,6))

plt.scatter(y_test, y_pred)

plt.title("Actual vs Predicted House Prices",fontsize=16)

plt.xlabel( "Actual Prices", fontsize=1)

plt.ylabel("Predicted Prices",fontsize=12)

plt.tight_layout()

plt.show()

# ============================================================
# GRAPH 6
# RESIDUAL DISTRIBUTION
# ============================================================

residuals = y_test - y_pred

plt.figure(figsize=(10,6))

sns.histplot(residuals,bins=40, kde=True)

plt.title("Residual Distribution",fontsize=16)

plt.xlabel("Residual Values",fontsize=12)

plt.ylabel( "Frequency", fontsize=12)

plt.tight_layout()

plt.show()

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

coefficients = pd.DataFrame({

    'Feature Name': X.columns,

    'Coefficient Value': model.coef_

})

coefficients = coefficients.sort_values(
    by='Coefficient Value',
    ascending=False
)

print("\nTOP IMPORTANT FEATURES")
print(coefficients.head(15))

# ============================================================
# INSIGHTS
# ============================================================

print("\nPROJECT INSIGHTS")

print("1. Houses with larger living areas tend to have higher prices.")

print("2. Overall house quality strongly impacts sale price.")

print("3. Garage capacity positively affects house value.")

print("4. Houses with larger basement areas are usually more expensive.")

print("5. Newly built houses generally have higher sale prices.")

# ============================================================
# CONCLUSION
# ============================================================

print("\nCONCLUSION")

print("Successfully developed a Linear Regression model for predicting house prices.")

print("Performed data cleaning, visualization, feature analysis, and prediction.")

print("This project demonstrates a real-world application of Data Science in the real estate industry.")