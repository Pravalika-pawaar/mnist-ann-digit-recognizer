
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt


# 1. Set random seeds for reproducibility
tf.keras.utils.set_random_seed(42)


# 2. Load MNIST dataset
(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.mnist.load_data()
)

print("Training images:", x_train.shape)
print("Testing images:", x_test.shape)


# 3. Preprocess the images
# Flatten 28x28 images into 784 features
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# Normalize pixel values between 0 and 1
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

print("Minimum pixel value:", x_train.min())
print("Maximum pixel value:", x_train.max())


# 4. Build the ANN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(784,)),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        64,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        10,
        activation="softmax"
    )
])


# 5. Compile the model
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# 6. Display model architecture
model.summary()


# 7. Early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)


# 8. Save the best model during training
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath="mnist_ann.keras",
    monitor="val_accuracy",
    mode="max",
    save_best_only=True
)


# 9. Train the ANN
history = model.fit(
    x_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.1,
    callbacks=[
        early_stopping,
        checkpoint
    ],
    shuffle=True
)


# 10. Evaluate on unseen test data
test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=1
)

print("\nFinal Test Results")
print("------------------")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")


# 11. Generate predictions
predictions = model.predict(
    x_test,
    verbose=0
)

predicted_digits = np.argmax(
    predictions,
    axis=1
)


# 12. Display sample predictions
print("\nSample Predictions")
print("------------------")

for i in range(10):

    print(
        f"Actual: {y_test[i]} | "
        f"Predicted: {predicted_digits[i]}"
    )


# 13. Create confusion matrix
confusion_matrix = tf.math.confusion_matrix(
    y_test,
    predicted_digits,
    num_classes=10
).numpy()

print("\nConfusion Matrix:")
print(confusion_matrix)


# 14. Calculate accuracy for each digit
print("\nAccuracy for Each Digit")
print("-----------------------")

for digit in range(10):

    total = np.sum(
        confusion_matrix[digit]
    )

    correct = confusion_matrix[digit, digit]

    digit_accuracy = (correct / total) * 100

    print(
        f"Digit {digit}: {digit_accuracy:.2f}%"
    )


# 15. Plot training and validation accuracy
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid()

plt.show()


# 16. Plot training and validation loss
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid()

plt.show()


# 17. Visualize confusion matrix
plt.figure(figsize=(8, 6))

plt.imshow(
    confusion_matrix,
    cmap="Blues"
)

plt.title("MNIST Confusion Matrix")
plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")

plt.xticks(range(10))
plt.yticks(range(10))

plt.colorbar()

for i in range(10):
    for j in range(10):

        plt.text(
            j,
            i,
            confusion_matrix[i, j],
            ha="center",
            va="center"
        )

plt.tight_layout()
plt.show()


print("\nANN model training and evaluation completed!")
print("Best model saved as mnist_ann.keras")
