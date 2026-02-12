import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

data = {
    "Salary": [30000, 50000, 40000, 60000, 35000, 45000, 70000, 38000],
    "Years": [1, 5, 2, 7, 1, 3, 8, 2],
    "Satisfaction": [2, 4, 3, 5, 2, 4, 5, 3],
    "Overtime": [1, 0, 1, 0, 1, 0, 0, 1],  # Yes=1, No=0
    "Leave": [1, 0, 1, 0, 1, 0, 0, 1]     # Output
}

df = pd.DataFrame(data)
df

df.info()

df.describe()

X = df.drop("Leave", axis=1)  # Input
y = df["Leave"]              # Output

print("Input Data:")
print(X)

print("\nOutput Data:")
print(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Predicted Values:", y_pred)
print("Actual Values:   ", y_test.values)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# New Employee Data
# Salary, Years, Satisfaction, Overtime

new_employee = np.array([[42000, 2, 3, 1]])  # Example

prediction = model.predict(new_employee)

if prediction[0] == 1:
    print("Employee Will Leave ❌")
else:
    print("Employee Will Stay ✅")
