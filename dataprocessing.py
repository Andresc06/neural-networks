# ######################################################################################################
# Name: Andres Contreras Alvarez
# Assignment: Neural Networks
# Purpose: Apply a neural network model to a selected dataset and evaluate its performance. The script
#          includes data loading, preprocessing, model building, training, and evaluation steps. In this
#          case, an obesity dataset from UCI Machine Learning Repository is used to predict obesity
#          levels based on various features.
# ######################################################################################################

import config as cfg
import functions as fns
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# load the dataset
print("\nLoading dataset", cfg.DATAFILE , "...", end="")
df = pd.read_csv(cfg.DATAFILE)
print("done", end="\n\n")

# For convenience, we change column names for better readability
df.columns = [ 
    "Gender", "Age", "Height", "Weight", "Family_Obesity",
    "HighCal_Food", "Fruit_Veg", "Main_Meals", "Snacks",
    "Smoke", "Water", "Cal_Monitor", "Phys_Act",
    "Tech_Time", "Alcohol", "Transport", "Obesity"
]

# report missing values
df = df.replace("?", pd.NA) # replace '?' with NaN if any
fns.nan_report(df)
print()

# drop duplicates if any
print('Dropping duplicated values...')
df.drop_duplicates(keep='first', inplace=True)
# print the count of unique rows after dropping duplicates
print(f"Number of unique rows after dropping duplicates: {df.shape[0]}\n")

# display each column's data type to help with preprocessing decisions (e.g., encoding categorical variables)
print("Data types of each column:")
print(df.dtypes)
print()

# print summary statistics for numerical features
print("Summary statistics for numerical features:")
print(df.describe())
print()

# print summary statistics for categorical features
print("Summary statistics for categorical features:")
print(df.describe(include=['object']))
print()

# print summary statistics for target label
print("Summary statistics for obesity label:")
print(df['Obesity'].value_counts(normalize=True))
print()

# Shape of dataset and preview of head/tail
print("Dataset shape:", df.shape)
print(df.head())
print(df.tail())

# visualize data distributions and relationships
fns.visualize_data(df, 'obesity_data')

# one-hot encode categorical features, drop the first category to avoid multicollinearity
print("One-hot encoding categorical features...")
# drop the target column temporarily to avoid encoding it
target = df['Obesity']
df = df.drop(columns=['Obesity'])
# Here we use dtype=int to ensure the resulting one-hot columns are of integer type (0/1) instead of boolean
df = pd.get_dummies(df, drop_first=True, dtype=int)
print("After one-hot encoding categorical features:")
print(df.head(), end="\n\n")

# get correlation matrices
correlation_matrix = df.corr()

# save correlation matrix to CSV
correlation_matrix.to_csv(cfg.CORRELATIONFILE)

# make and save a heatmap of the feature-only correlation matrix
fns.correlation_heatmap(correlation_matrix, show_plot=cfg.SHOWHEATMAP)
print("Correlation matrix heatmap saved as:", cfg.HEATMAPFILE, end="\n\n")

#drop highly correlated features (correlation > cfg.CORRELATIONTHRESHOLD)
shape_before = df.shape
dropped, df = fns.remove_highly_correlated_features(df, correlation_matrix, threshold=cfg.CORRELATIONTHRESHOLD)
print("Identified highly correlated features (correlation >", cfg.CORRELATIONTHRESHOLD, "):", end="")
if not dropped:
    print("None", end="\n\n")
else:
    print("\nDropping highly correlated features:", dropped, end="\n\n")
    print("Shape before dropping highly correlated features:", shape_before)
    print("Shape after dropping highly correlated features:", df.shape, end="\n\n")

# get numerical features only
numerical_df = df.select_dtypes(include=['float64'])
# scale numerical features
print("Scaling numerical features using", cfg.SCALER, "scaler...")
if cfg.SCALER == "standard":
    print("Scaling numerical features to have mean 0 and variance 1...")
elif cfg.SCALER == "minmax01":
    print("Scaling numerical features to be in the range 0,1...")
elif cfg.SCALER == "minmax-11":
    print("Scaling numerical features to be in the range -1,1...")
df = fns.scaler(numerical_df, df)
print("After scaling numerical features, showing mins and maxs of numerical features:")
print(df[numerical_df.columns].agg(['min', 'max']).T, end="\n\n")

# encode the target label back into the dataframe
le = LabelEncoder()
# e.g. 0: 'Insufficient_Weight', 1: 'Normal_Weight', 2: 'Obesity_Type_I', 3: 'Obesity_Type_II', 4: 'Obesity_Type_III', 5: 'Overweight_Level_I', 6: 'Overweight_Level_II'
Y = le.fit_transform(target) 
df['Obesity'] = Y

# save the processed dataset to a new CSV file
df.to_csv("cleaned_" + cfg.DATAFILE, index=False)
print("Cleaned dataset saved as 'cleaned_" + cfg.DATAFILE + "'.", end="\n\n")

# Train-test split: separate features and label, then stratify by the label
# X will contain all feature columns, y contains the encoded integer labels
# Simple train/test split on the full processed dataframe (features + target)
train_df, test_df = train_test_split(
    df,
    test_size=cfg.TESTSIZE,
    random_state=cfg.RANDOMSTATE,
    stratify=df['Obesity']
)

train_df.to_csv("train_" + cfg.DATAFILE, index=False)
test_df.to_csv("test_" + cfg.DATAFILE, index=False)
print("Train and test datasets saved as 'train_" + cfg.DATAFILE + "' and 'test_" + cfg.DATAFILE + "'.")
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape, end="\n\n")
print("Train target distribution:")
print(train_df['Obesity'].value_counts(normalize=True), end="\n\n")
print("Test target distribution:")
print(test_df['Obesity'].value_counts(normalize=True), end="\n\n")
print()
