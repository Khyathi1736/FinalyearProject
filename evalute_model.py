import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Load model
model = load_model('best_model.h5')

# Your validation generator (same as training)
val_data = ...  # reuse your generator code

y_true = []
y_pred = []

print("Evaluating model...")

# Loop through validation data
for i in range(len(val_data)):
    x_batch, y_batch = val_data[i]

    preds = model.predict(x_batch)

    y_true.extend(np.argmax(y_batch, axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# -----------------------------
# 1. Accuracy
# -----------------------------
accuracy = np.mean(y_true == y_pred)
print("Accuracy:", accuracy)

# -----------------------------
# 2. Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:\n", cm)

# -----------------------------
# 3. Classification Report
# -----------------------------
classes = ['akiec','bcc','bkl','df','mel','nv','vasc']

report = classification_report(y_true, y_pred, target_names=classes)
print("\nClassification Report:\n", report)

# -----------------------------
# 4. Plot Confusion Matrix
# -----------------------------
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix")
plt.colorbar()

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()