# ######################################################################################################
# Name: Andres Contreras Alvarez
# Assignment: Neural Networks
# Purpose: Apply a neural network model to a selected dataset and evaluate its performance. The script
#          includes data loading, preprocessing, model building, training, and evaluation steps. In this
#          case, an obesity dataset from UCI Machine Learning Repository is used to predict obesity
#          levels based on various features.
# ######################################################################################################

import config as cfg
import pandas as pd
from ucimlrepo import fetch_ucirepo

"""
Load the obesity dataset from UCI Machine Learning Repository
and save it as a CSV file named 'obesity_data.csv'.
"""
# Obesity dataset ID in UCI ML Repository
# URL: https://archive.ics.uci.edu/dataset/544/obesity
# ID: 544
# The dataset contains information about obesity levels in individuals based on various features.
# The task is to predict the obesity level based on these features.

# fetch dataset
print("Fetching obesity dataset...", end="")
obesity_predictor = fetch_ucirepo(id=544)
print("Done.")

# Combine features and target(s)
df = pd.concat([obesity_predictor['data']['features'], obesity_predictor['data']['targets']], axis=1)
df.columns = list(obesity_predictor['data']['features'].columns) + list(obesity_predictor['data']['targets'].columns)

# Save to CSV
df.to_csv(cfg.DATAFILE, index=False)
print("Obesity dataset saved as:", cfg.DATAFILE)
