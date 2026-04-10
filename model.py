# ######################################################################################################
# Name: Andres Contreras Alvarez
# Assignment: Neural Networks
# Purpose: Apply a neural network model to a selected dataset and evaluate its performance. The script
#          includes data loading, preprocessing, model building, training, and evaluation steps. In this
#          case, an obesity dataset from UCI Machine Learning Repository is used to predict obesity
#          levels based on various features.
# ######################################################################################################

import os
import matplotlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import config as cfg
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# Begin silencing operations.
if cfg.SILENCE:
    from silenceStdError import SilenceStdErr as silence
else:
    from silenceStdError import nullcontext as silence

if cfg.SILENCE:
    import silence_tensorflow.auto

# more silencing of TensorFlow messages by setting environment variable and absl logging level
if cfg.SILENCE:
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = cfg.LOGLEVEL
    from absl import logging as absl_logging
    absl_logging.set_verbosity(absl_logging.ERROR)

# import TensorFlow here because it must be after silence_tensorflow
import tensorflow as tf

# Further silence TensorFlow messages by setting environment variable and absl logging level
if cfg.SILENCE:
    tf.get_logger().setLevel('ERROR')

# 1. Load Data
train = pd.read_csv("train_" + cfg.DATAFILE)
test = pd.read_csv("test_" + cfg.DATAFILE)

# 2. Split features / labels
X_train = train.drop(columns=['Obesity'])
y_train = train['Obesity']

X_test = test.drop(columns=['Obesity'])
y_test = test['Obesity']

# 3. Build the model
model = tf.keras.models.Sequential()
model.add(tf.keras.layers.InputLayer(input_shape=(X_train.shape[1],)))
model.add(tf.keras.layers.Dense(cfg.HIDDEN1, kernel_initializer='he_uniform', activation='relu'))
if cfg.HIDDEN2 > 0:
    model.add(tf.keras.layers.Dense(cfg.HIDDEN2, kernel_initializer='he_uniform', activation='relu'))
model.add(tf.keras.layers.Dense(cfg.OUTPUTS, activation='softmax'))

# compile the keras model using silence_stderr to suppress TensorFlow messages
with silence():
    history = model.compile(loss=cfg.LOSS, optimizer=cfg.OPTIMIZER, metrics=cfg.METRICS)
model.summary()

# 4. Train the model using silence_stderr to suppress TensorFlow messages
with silence():
    history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=cfg.EPOCHS,
    batch_size=cfg.BATCHSIZE,
    verbose=cfg.VERBOSE
    )
model.summary()

# 5. Show the training history if there is any
# history.history is a dictionary with keys 'loss', 'val_loss', and any metrics specified
# each key contains a list of values for each epoch
if len(history.history['loss']) and len(history.history['val_loss']):
    matplotlib.pyplot.plot(history.history['loss'], label='train')
    matplotlib.pyplot.plot(history.history['val_loss'], label='test')
    matplotlib.pyplot.legend()
    matplotlib.pyplot.title('Model Loss')
    matplotlib.pyplot.savefig('training_history.png')

# 6. Print all stats and confusion matrix
_, train_acc = model.evaluate(X_train, y_train, verbose=0)
_, test_acc = model.evaluate(X_test, y_test, verbose=0)
print('Train Accuracy: %.3f, Test Accuracy: %.3f' % (train_acc, test_acc))
# predictions (probabilities -> class indices)
y_prob = model.predict(X_test)
y_pred = np.argmax(y_prob, axis=1)
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 7. Create and save the confusion matrix with labeled axes
labels = [
    'Insufficient_Weight', 'Normal_Weight', 'Obesity_Type_I', 'Obesity_Type_II', 'Obesity_Type_III', 'Overweight_Level_I', 'Overweight_Level_II'
]
fig, ax = plt.subplots(figsize=(10, 8))
disp_dt = ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=labels,
    cmap='Greens',
    values_format='d',
    ax=ax
)
# Make annotations (numbers) a bit smaller so they fit
for txt in ax.texts:
    txt.set_fontsize(10)
# Rotate x labels and shrink fonts
plt.setp(ax.get_xticklabels(), rotation=35, ha='right', fontsize=10)
plt.setp(ax.get_yticklabels(), fontsize=10)

ax.set_xlabel('Predicted label', fontsize=12)
ax.set_ylabel('True label', fontsize=12)
plt.title('Confusion Matrix (Neural Network)', fontsize=14)
plt.tight_layout()
# Save the figure
plt.savefig("neural_network_confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.close()