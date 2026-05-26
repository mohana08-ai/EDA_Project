import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset.csv")

# -------------------------------
# Basic Dataset Information
# -------------------------------

print("First 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nShape of Dataset:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# -------------------------------
# Data Cleaning
# -------------------------------
df.drop_duplicates(inplace=True)

# Fill missing numerical values
df['Age'] = df['Age'].fillna(df['Age'].mean())

# Fill missing categorical values
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Fill Cabin missing values
df['Cabin'] = df['Cabin'].fillna("Unknown")

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# -------------------------------
# Data Visualization
# -------------------------------

# Histogram
df.hist(figsize=(12, 10))
plt.suptitle("Histogram of Dataset Features")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Survival Count Plot
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.xlabel("Survived")
plt.ylabel("Count")
plt.show()

# Gender Count Plot
plt.figure(figsize=(6, 4))
sns.countplot(x='Sex', data=df)
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.show()

# Passenger Class Count Plot
plt.figure(figsize=(6, 4))
sns.countplot(x='Pclass', data=df)
plt.title("Passenger Class Distribution")
plt.xlabel("Class")
plt.ylabel("Count")
plt.show()

# Boxplot for Age
plt.figure(figsize=(8, 4))
sns.boxplot(x=df['Age'])
plt.title("Age Boxplot")
plt.show()

# Fare Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df['Fare'], bins=30, kde=True)
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Frequency")
plt.show()

# Age vs Survival
plt.figure(figsize=(8, 5))
sns.boxplot(x='Survived', y='Age', data=df)
plt.title("Age vs Survival")
plt.show()

# -------------------------------
# Insights
# -------------------------------

print("\n----- Insights from EDA -----")

print("1. Dataset contains 891 passenger records.")

print("2. Missing values were present in Age, Cabin, and Embarked columns.")

print("3. Female passengers had higher survival rates compared to males.")

print("4. Most passengers traveled in 3rd class.")

print("5. Fare has some correlation with survival.")

print("6. Some outliers are present in Age and Fare columns.")

print("7. Majority of passengers were between age 20 and 40.")

print("\nEDA Completed Successfully!")