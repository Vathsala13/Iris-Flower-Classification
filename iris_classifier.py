
# IRIS FLOWER CLASSIFICATION
# Machine Learning Project

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import ConfusionMatrixDisplay

import matplotlib.pyplot as plt
import joblib

# Load Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

print("IRIS FLOWER CLASSIFICATION")
print("--------------------------")

print("Dataset loaded successfully!")
print("Total samples:", len(X))
print("Flower categories:", iris.target_names)

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Create machine learning model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

print("\nModel training completed!")

# Predict test data
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=iris.target_names
    )
)

# Confusion matrix visualization
ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=iris.target_names
)

plt.title("Iris Flower Classification")
plt.savefig("confusion_matrix.png")
plt.show()

# Test a new flower
new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

print("\nNew Flower Measurements:", new_flower)
print("Predicted Flower:", iris.target_names[prediction[0]])

# Save trained model
joblib.dump(model, "iris_model.pkl")

print("\nTrained model saved successfully!")
print("Project completed!")


# Load the saved model
loaded_model = joblib.load("iris_model.pkl")

# Test the loaded model
test_flower = [[5.1, 3.5, 1.4, 0.2]]

result = loaded_model.predict(test_flower)

print("\nTesting Saved Model:")
print("Predicted Flower:", iris.target_names[result[0]])
print("Saved model loaded successfully!")
