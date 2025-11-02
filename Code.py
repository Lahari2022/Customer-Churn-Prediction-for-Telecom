import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report
import os

# 1. Download dataset using kagglehub
dataset_path = kagglehub.dataset_download("blastchar/telco-customer-churn")
print("Dataset downloaded to:", dataset_path)

# 2. Set the correct CSV filename
csv_file = os.path.join(dataset_path, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Using CSV file:", csv_file)

# 3. Load Dataset
df = pd.read_csv(csv_file)

# 4. Data Cleaning
df.replace(" ", np.nan, inplace=True)
df = df.dropna()
df.drop(['customerID'], axis=1, inplace=True)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'])

# Encode target variable
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# One-hot encode categorical variables
categorical = df.select_dtypes(include=['object']).columns.tolist()
df = pd.get_dummies(df, columns=categorical, drop_first=True)

# 5. EDA
sns.countplot(x='Churn', data=df)
plt.title('Churn Distribution')
plt.show()

sns.boxplot(x='Churn', y='MonthlyCharges', data=df)
plt.title('Monthly Charges vs Churn')
plt.show()

sns.boxplot(x='Churn', y='tenure', data=df)
plt.title('Tenure vs Churn')
plt.show()

# 6. Split Data
X = df.drop('Churn', axis=1)
y = df['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 7. Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 8. Decision Tree Classifier
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train_scaled, y_train)
y_pred_dt = dt.predict(X_test_scaled)
print("Decision Tree Results:")
print(classification_report(y_test, y_pred_dt))

# 9. Gradient Boosting Classifier
gb = GradientBoostingClassifier(random_state=42)
gb.fit(X_train_scaled, y_train)
y_pred_gb = gb.predict(X_test_scaled)
print("Gradient Boosting Results:")
print(classification_report(y_test, y_pred_gb))

# 10. Hyperparameter Tuning for Gradient Boosting
param_grid = {
    'n_estimators': [100, 200],
    'learning_rate': [0.1, 0.05],
    'max_depth': [3, 4, 5],
    'min_samples_split': [2, 5]
}
grid = GridSearchCV(GradientBoostingClassifier(random_state=42), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid.fit(X_train_scaled, y_train)

print("Best parameters:", grid.best_params_)
best_gb = grid.best_estimator_
y_pred_best_gb = best_gb.predict(X_test_scaled)
print("Best Gradient Boosting Results:")
print(classification_report(y_test, y_pred_best_gb))

# 11. Feature Importance Plot
importances = best_gb.feature_importances_
indices = np.argsort(importances)[::-1]
features = X.columns

plt.figure(figsize=(12, 6))
plt.title("Top 15 Feature Importances")
plt.bar(range(15), importances[indices][:15])
plt.xticks(range(15), [features[i] for i in indices][:15], rotation=90)
plt.tight_layout()
plt.show()
