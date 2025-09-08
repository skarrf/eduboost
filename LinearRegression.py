# CS 131 - Group 18 Project
# EduBoost: Student Performance
# Lwin Moe and Patrick Luong
# LINEAR regression

import numpy as np
import matplotlib
from matplotlib import pyplot as plt

import pandas as pd
from random import randint
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

train = pd.read_csv('./clean_train.csv').drop(['Grade'], axis=1).drop(['Internet_Access_at_Home'], axis=1)
test = pd.read_csv('./clean_test.csv').drop(['Grade'], axis=1).drop(['Internet_Access_at_Home'], axis=1)

# y = 0 column; x = 1 -> 14 columns; y = 0 -> 4000 rows
x_train = train.drop(['Total_Score'], axis=1)
y_train = train['Total_Score']

x_test = test.drop(['Total_Score'], axis=1)
y_test = test['Total_Score']

x_train = np.array(x_train)
y_train = np.array(y_train)
x_test = np.array(x_test)
y_test = np.array(y_test)
# google says: np.array(data_list) for matrix multiplication

w = np.zeros(x_train.shape[1])  # w_old, now a vector (one weight per feature)
rate = 0.0000000001
epochs = 150

training_loss_graph = []
validation_loss_graph = []

for i in range(0, epochs):
    # split the data between train and validation first
    split_x_train, split_x_validate, split_y_train, split_y_validate = train_test_split(
        x_train, y_train, test_size=0.1, random_state=42)

    for j in range(0, len(split_x_train)):
        prediction = split_x_train[j].dot(w)  # xw
        # loss = # (y - mx)^2
        error = prediction - split_y_train[j]
        derivative = 2 * error * split_x_train[j]  # 2(y - y_hat) * x_j (gradient vector)
        w = w - rate * derivative  # w_new

    # after epoch, calculate the loss then add to graph list
    training_loss = np.mean((split_y_train - split_x_train.dot(w)) ** 2)  # (y - mx)^2
    validation_loss = np.mean((split_y_validate - split_x_validate.dot(w)) ** 2)  # (y - mx)^2

    training_loss_graph.append(training_loss)
    validation_loss_graph.append(validation_loss)

    print(f"Epoch {i}: Training Loss: {training_loss:.4f}, Validation Loss: {validation_loss:.4f}")

# testing phase

test_prediction = x_test.dot(w)
test_loss = np.mean((y_test - x_test.dot(w)) ** 2)  # (y - mx)^2

mae = mean_absolute_error(y_test, test_prediction)
mse = mean_squared_error(y_test, test_prediction)
residuals = np.array(y_test) - np.array(test_prediction)
l2_norm = np.linalg.norm(residuals)

print(f"Weights after last epoch [{epochs}]: {w}")
print(f"Final Test Loss: {test_loss:4f}")
print(f"Mean Absolute Error (MAE): {mae:4f}")
print(f"Mean Squared Error (MSE): {mse:4f}")
print(f"L2-Norm: {l2_norm:4f}")

plt.plot(range(epochs), training_loss_graph, label='Training Loss')
plt.plot(range(epochs), validation_loss_graph, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training Loss vs Validation Loss')
plt.legend()
plt.show()
