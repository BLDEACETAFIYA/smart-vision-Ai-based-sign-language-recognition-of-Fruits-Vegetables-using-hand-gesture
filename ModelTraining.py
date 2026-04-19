import sys
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
from sklearn import metrics

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

PATH = os.path.join('data')
actions = np.array(os.listdir(PATH))
sequences, frames = 30, 20
label_map = {label: num for num, label in enumerate(actions)}

landmarks, labels = [], []

for action in actions:
    for sequence in range(sequences):
        temp = []
        for frame in range(frames):
            file_path = os.path.join(PATH, action, str(sequence), f"{frame}.npy")

            if not os.path.exists(file_path):
                print("❌ Missing:", file_path)
                temp = []  # invalidate sequence
                break

            npy = np.load(file_path)

            if npy.shape[0] != 126:   # wrong landmark size check
                print("❌ Wrong shape:", file_path, "shape =", npy.shape)
                temp = []
                break

            temp.append(npy)

        # Only append FULL sequences
        if len(temp) == frames:
            landmarks.append(temp)
            labels.append(label_map[action])
        else:
            print(f"⚠️ Skipped incomplete sequence: action={action}, seq={sequence}")

# Convert to arrays
X = np.array(landmarks)
Y = to_categorical(labels).astype(int)

print("Final X shape:", X.shape)
print("Final Y shape:", Y.shape)

# Prevent empty data crash
if len(X) == 0:
    raise ValueError("❌ No valid training data found. Check data/ folder.")

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.10, random_state=34, stratify=Y
)

# Reshape for Conv2D
X_train = X_train.reshape((-1, frames, 126, 1))
X_test = X_test.reshape((-1, frames, 126, 1))

# Model
model = Sequential([
    Input(shape=(frames, 126, 1)),
    Conv2D(32, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dense(len(actions), activation='softmax')
])

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

model.fit(X_train, Y_train, epochs=30)

model.save('my_model_2D.h5')

# Predictions
pred = np.argmax(model.predict(X_test), axis=1)
test = np.argmax(Y_test, axis=1)

accuracy = metrics.accuracy_score(test, pred)
print("\nTest Accuracy:", accuracy)

# ---------------------------
# CONFUSION MATRIX & REPORT
# ---------------------------

# Confusion Matrix
cm = confusion_matrix(test, pred)
print("\nConfusion Matrix:\n", cm)

# Classification Report
print("\nClassification Report:\n")
print(classification_report(test, pred, target_names=actions))

# Plot Confusion Matrix WITHOUT seaborn
plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation='nearest',cmap='YlOrRd')
plt.colorbar()

# Add labels
plt.xticks(np.arange(len(actions)), actions, rotation=45)
plt.yticks(np.arange(len(actions)), actions)

# Add numbers inside cells
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black")

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()
