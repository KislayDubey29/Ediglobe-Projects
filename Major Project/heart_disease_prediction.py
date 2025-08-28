import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the dataset
# Ensure 'heart.csv' is in the same folder
try:
    df = pd.read_csv('heart.csv')
    print("Dataset Loaded Successfully!\n")
except FileNotFoundError:
    print("Error: heart.csv not found.")

# Quick Data Analysis
print(df.head())
print("\nMissing values:\n", df.isnull().sum())

# Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Feature Correlation Map')
plt.show()

# Data Preprocessing
X = df.drop('target', axis=1)  # Assuming 'target' is the column to predict
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model 1: Logistic Regression
lr = LogisticRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
print(f"Logistic Regression Accuracy: {accuracy_score(y_test, lr_pred) * 100:.2f}%")

# Model 2: Random Forest (Best for this dataset)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
print(f"Random Forest Accuracy: {accuracy_score(y_test, rf_pred) * 100:.2f}%")

# Final Report
print("\nClassification Report (Random Forest):\n")
print(classification_report(y_test, rf_pred))