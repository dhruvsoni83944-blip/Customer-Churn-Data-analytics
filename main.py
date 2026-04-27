import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- DATA LOAD ----------------
df = pd.read_csv("data.csv")

print("First 5 rows:\n", df.head())
print("\nInfo:\n")
print(df.info())

# ---------------- CLEANING ----------------

# Convert Churn to numeric
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Fill missing values
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].mean())

# ---------------- ADVANCED CLEANING ----------------

# Drop unnecessary column
df.drop("customerID", axis=1, inplace=True)

# Convert categorical → numerical
df = pd.get_dummies(df, drop_first=True)

# ---------------- ML MODEL ----------------

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix


X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

# Results
print("\nAccuracy:", accuracy_score(y_test, pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, pred))

# Show some predictions
print("\nSample Predictions:", pred[:10])

# ---------------- GRAPH (LAST MEIN) ----------------

sns.countplot(x="Churn", data=df)
plt.title("Churn Count")
plt.show()

print("\nEND")