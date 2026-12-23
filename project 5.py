
# BREAST CANCER CLASSIFICATION USING ANN

# 1. Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# 2. Load Dataset
data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset Loaded Successfully!")
print("Total Records:", X.shape[0])
print("Total Features:", X.shape[1])

# 3. Convert Dataset into DataFrame
df = pd.DataFrame(X, columns=data.feature_names)
df["target"] = y

print("\nFirst 5 Records:")
print(df.head())

print("\nTarget Distribution:")
print(df["target"].value_counts())


# 4. Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", X_train.shape[0])
print("Testing Records:", X_test.shape[0])


# 5. Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 6. Build Artificial Neural Network
model = Sequential([
    Dense(16, activation="relu", input_shape=(30,)),
    Dropout(0.2),
    Dense(8, activation="relu"),
    Dense(1, activation="sigmoid")
])

# 7. Compile Model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nANN Model Summary:")
model.summary()


# 8. Train Model
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=16,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)


# 9. Evaluate Model
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print("\nModel Evaluation")
print("Test Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")


# 10. Make Predictions
y_probability = model.predict(X_test)
y_pred = (y_probability >= 0.5).astype(int).flatten()

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Malignant", "Benign"]
))


# 11. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Malignant", "Benign"],
    yticklabels=["Malignant", "Benign"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Breast Cancer Classification")
plt.tight_layout()
plt.show()


# 12. Accuracy and Loss Graph
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()


# 13. Predict a New Sample
sample = X_test[0].reshape(1, -1)

prediction = model.predict(sample, verbose=0)

if prediction[0][0] >= 0.5:
    print("\nPrediction: Benign (Class 1)")
else:
    print("\nPrediction: Malignant (Class 0)")

print("Prediction Probability:", prediction[0][0])

print("\nProject Completed Successfully!")
