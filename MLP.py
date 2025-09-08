# MLP

# Sklearn
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold

# Tensorflow
import keras
import tensorflow as tf
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential, Model

# Plotting tools
import matplotlib.pyplot as plt

# Other modules
import pandas as pd
import numpy as np

import json

train = pd.read_csv('./clean_train.csv').drop(['Grade'], axis=1).drop(['Internet_Access_at_Home'], axis=1)
test = pd.read_csv('./clean_test.csv').drop(['Grade'], axis=1).drop(['Internet_Access_at_Home'], axis=1)

# y = 0 column; x = 1 -> 14 columns; y = 0 -> 4000 rows
x_train = train.drop(['Total_Score'], axis=1)
y_train = train['Total_Score']

x_test = test.drop(['Total_Score'], axis=1)
y_test = test['Total_Score']

# turn into arrays for matrix multiplication
x_train = np.array(x_train)
y_train = np.array(y_train)
x_test = np.array(x_test)
y_test = np.array(y_test)

w = 0 # w_old
rate = 0.00001
epochs = 100

training_loss_graph = []
validation_loss_graph = []

# shuffle the entire training set
indices = np.random.permutation(len(x_train))
x_shuffled = x_train[indices]
y_shuffled = y_train[indices]

# for each model, make 5 KFolds, validate 80 20 for each,
# 10 epochs, mean 10 epoch losses for 1 fold,
# mean 5 fold losses for 1 model (save this loss)
# kfold.split(x_shuffled) holds the 5 shuffled arrays
kfold = KFold(n_splits=5, shuffle=True, random_state=42)

mean_train_loss = []
mean_val_loss = []
temp_val_loss = []
model_val_losses = [] # saves the final val_loss of each model type
current_fold = 1
width = 0
depth = 0

class MLP:
  def __init__(self, model_module: dict) -> None:
    """ Initialization

    Args:
      model_module (dict): A dictionary containing the model hyperparameters
    Returns:
      (None)
    """
    self.module = model_module

    # Build Neural Network
    self.model = self.build_mlp()

    # Compile the model
    self.model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=rate), loss='mse', metrics=['mae', 'mse'])

  def build_mlp(self) -> Sequential:
    """ Build the MLP model

    Args:
      (None)
    Returns:
      (tf.keras.models.Sequential): A fully connected neural network - MLP model
    """

    def build_block(model: Sequential, module: dict) -> None:
      """ Build a block/hidden-layer of the MLP model

      Args:
        model (tf.keras.models.Sequential): An under-construction neural network
        module (dict): A dictionary containing the model hyperparameters
      Returns:
        (tf.keras.models.Sequential): A neural network with Input and Hidden layers
      """

      model.add(
          Dense(
              units=self.module['hidden_layer']['num_nodes'],
              activation=self.module['hidden_layer']['activation']
          )
      )

    model = Sequential(layers=None, trainable=True, name='Multi-layer_Perceptron')

    # Input layer
    input_shape = x_train.shape[1] if module['input_layer']['shape'] == "None" else module['input_layer']['shape']
    model.add(Input(shape=(input_shape,)))

    # Hidden layers
    for _ in range(self.module['hidden_layer']['num_layers']):
      build_block(model, self.module)

    # Output layer
    model.add(Dense(1, activation='linear'))

    return model


# making the 4 models
with open('mlp_module1.json', 'r') as a:
  module = json.load(a) # MLP Model 1 (32 nodes, 2 layers)
mlp1 = MLP(module)

with open('mlp_module2.json', 'r') as b:
  module = json.load(b) # MLP Model 2 (32 nodes, 4 layers)
mlp2 = MLP(module)

with open('mlp_module3.json', 'r') as c:
  module = json.load(c) # MLP Model 3 (64 nodes, 2 layers)
mlp3 = MLP(module)

with open('mlp_module4.json', 'r') as d:
  module = json.load(d) # MLP Model 4 (64 nodes, 4 layers)
mlp4 = MLP(module)


# MLP Model 1 (32 nodes, 2 layers)
print("MLP Model 1 (32 nodes, 2 layers)")

for train_indices, val_indices in kfold.split(x_train):
  model = mlp1.build_mlp()

  # Compile the model
  model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=rate), loss='mse', metrics=['mae', 'mse'])

  # Train the model
  history = model.fit(
    x=x_train[train_indices],
    y=y_train[train_indices],
    epochs=20,
    #batch_size=8,
    #validation_split=0.2,
    verbose=0,
    callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)]
  )

  # Evaluate the model, print mean_train_loss and mean_val_loss for each fold
  val_loss = model.evaluate(x_train[val_indices], y_train[val_indices])
  mean_train_loss.append(np.mean(history.history['loss'])) # save to print 20 fold train losses
  mean_val_loss.append(val_loss[0]) # save to print 20 fold val losses  
  temp_val_loss.append(val_loss[0])
model_val_losses.append(np.mean(temp_val_loss))
temp_val_loss.clear()

# MLP Model 2 (32 nodes, 4 layers)
print("MLP Model 2 (32 nodes, 4 layers)")

for train_indices, val_indices in kfold.split(x_train):
  model = mlp2.build_mlp()

  # Compile the model
  model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=rate), loss='mse', metrics=['mae', 'mse'])

  # Train the model
  history = model.fit(
    x=x_train[train_indices],
    y=y_train[train_indices],
    epochs=20,
    #batch_size=8,
    #validation_split=0.2,
    verbose=0,
    callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)]
  )

  val_loss = model.evaluate(x_train[val_indices], y_train[val_indices])  
  mean_train_loss.append(np.mean(history.history['loss'])) # save to print 20 fold train losses
  mean_val_loss.append(val_loss[0]) # save to print 20 fold val losses  
  temp_val_loss.append(val_loss[0])
model_val_losses.append(np.mean(temp_val_loss))
temp_val_loss.clear()

# MLP Model 3 (64 nodes, 2 layers)
print("MLP Model 3 (64 nodes, 2 layers)")

for train_indices, val_indices in kfold.split(x_train):
  model = mlp3.build_mlp()

  # Compile the model
  model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=rate), loss='mse', metrics=['mae', 'mse'])

  # Train the model
  history = model.fit(
    x=x_train[train_indices],
    y=y_train[train_indices],
    epochs=20,
    #batch_size=8,
    #validation_split=0.2,
    verbose=0,
    callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)]
  )

  val_loss = model.evaluate(x_train[val_indices], y_train[val_indices])  
  mean_train_loss.append(np.mean(history.history['loss'])) # save to print 20 fold train losses
  mean_val_loss.append(val_loss[0]) # save to print 20 fold val losses  
  temp_val_loss.append(val_loss[0])
model_val_losses.append(np.mean(temp_val_loss))
temp_val_loss.clear()

# MLP Model 4 (64 nodes, 4 layers)
print("MLP Model 4 (64 nodes, 4 layers)")

for train_indices, val_indices in kfold.split(x_train):
  model = mlp4.build_mlp()

  # Compile the model
  model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=rate), loss='mse', metrics=['mae', 'mse'])

  # Train the model
  history = model.fit(
    x=x_train[train_indices],
    y=y_train[train_indices],
    epochs=20,
    #batch_size=8,
    #validation_split=0.2,
    verbose=0,
    callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)]
  )

  val_loss = model.evaluate(x_train[val_indices], y_train[val_indices])  
  mean_train_loss.append(np.mean(history.history['loss'])) # save to print 20 fold train losses
  mean_val_loss.append(val_loss[0]) # save to print 20 fold val losses  
  temp_val_loss.append(val_loss[0])
model_val_losses.append(np.mean(temp_val_loss))
temp_val_loss.clear()


# print fold train val losses, choose best model, train, validate, test, plot
for i in range(0, 20):
  if (i == 0): # model 1
    width, depth = 32, 2
  elif (i == 5): # model 2
    width, depth = 32, 4
  elif (i == 10): # model 3
    width, depth = 64, 2
  elif (i == 15): # model 4
    width, depth = 64, 4
  print(f"Hyperparameters: ({width} width, {depth} depth) -- Fold {current_fold} mean_train_loss: {mean_train_loss[i]:.4f} -- Fold {current_fold} mean_val_loss: {mean_val_loss[i]:.4f}")
  current_fold += 1
  if (current_fold > 5):
    current_fold = 1

if (model_val_losses.index(min(model_val_losses)) == 0):
  width = 32
  depth = 2
  model = mlp1.build_mlp()
  model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=rate), loss='mse', metrics=['mae', 'mse'])
elif (model_val_losses.index(min(model_val_losses)) == 1):
  width = 32
  depth = 4
  model = mlp2.build_mlp()
  model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=rate), loss='mse', metrics=['mae', 'mse'])
elif (model_val_losses.index(min(model_val_losses)) == 2):
  width = 64
  depth = 2
  model = mlp3.build_mlp()
  model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=rate), loss='mse', metrics=['mae', 'mse'])
elif (model_val_losses.index(min(model_val_losses)) == 3):
  width = 64
  depth = 4
  model = mlp4.build_mlp()
  model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=rate), loss='mse', metrics=['mae', 'mse'])
print(f"Best Hyperparameters: ({width} width, {depth} depth)")


history = model.fit(
  x=x_shuffled,
  y=y_shuffled,
  epochs=100,
  #batch_size=8,
  validation_split=0.1, # 90 10 split
  verbose=0,
  callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)]
)

test_loss, mae, mse = model.evaluate(x_test, y_test)
test_prediction = model.predict(x_test)
residuals = y_test.flatten() - test_prediction.flatten()
l2_norm = np.linalg.norm(residuals)

print(f"Final Test Loss: {test_loss:.4f}")
print(f"Mean Absolute Error (MAE): {mae:4f}")
print(f"Mean Squared Error (MSE): {mse:4f}")
print(f"L2-Norm: {l2_norm:4f}")

# Plot training & validation loss values
plt.figure(figsize=(10, 5))
# plt.yscale('log') # log y
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper right')
plt.show()




