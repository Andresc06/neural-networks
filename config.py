# ######################################################################################################
# Name: Andres Contreras Alvarez
# Assignment: Neural Networks
# Purpose: Apply a neural network model to a selected dataset and evaluate its performance. The script
#          includes data loading, preprocessing, model building, training, and evaluation steps. In this
#          case, an obesity dataset from UCI Machine Learning Repository is used to predict obesity
#          levels based on various features.
# ######################################################################################################

DATAFILE = 'obesity_data.csv'
HEATMAPFILE = 'correlation_heatmap.png'
CORRELATIONFILE = 'correlation_matrix.csv'
SHOWHEATMAP = True
CORRELATIONTHRESHOLD = 0.80
SCALER = 'standard'  # options: 'standard', 'minmax01', 'minmax-11'
TESTSIZE = 0.2
RANDOMSTATE = 42
SILENCE = True  # whether to silence TensorFlow messages
LOGLEVEL = '3'  # or any {'0', '1', '2', '3'}
HIDDEN1 = 32
HIDDEN2 = 16
OUTPUTS = 7
LOSS = 'sparse_categorical_crossentropy'
OPTIMIZER = 'adam'
METRICS = ['accuracy']
EPOCHS = 50
BATCHSIZE = 16
VERBOSE = 1