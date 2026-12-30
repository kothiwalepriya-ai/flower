# Import libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = RandomForestClassifier(random_state=42)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Check accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model trained successfully!")
print("Accuracy:", accuracy)

# Predict a new flower
prediction = model.predict([[5.1, 3.5, 1.4, 0.2]])

print("Predicted flower:", iris.target_names[prediction[0]])


import pandas as pd

# Load dataset
data = pd.read_csv("Iris.csv")

# Display first 5 rows
print(data.head())

# Display dataset information
print(data.info())

# Display dataset shape
print(data.shape)