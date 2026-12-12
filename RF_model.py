#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 17 21:28:12 2026

@author: alex
"""

import pandas as pd 
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import TransformedTargetRegressor
import matplotlib.pyplot as plt

#%%
#read in modeling DF 
m_df = pd.read_csv("model_data.csv") 

#Set columns to subsets by purpose 

# target variable
y = m_df["ESS"]

# identification columns
id_cols = m_df[["county", "year"]]

# predictor variables (model df excludes columns that are used to build the ESS )
X_All_Predictors = m_df.drop(columns=['ESS',"county", "year"])


X = X_All_Predictors
# split training and test data by year (making predicitons on the last year of data instead of random split)
# use same training data for all models for the first pass 
# split training and testing data
X_train = X[m_df["year"].isin([1, 2, 3, 4])] #Hard code years selected instead of % split year index for modeling and to address skipping over 2020, lag variable addressed in feature engineering  
X_test = X[m_df["year"] == 5]

y_train = y[m_df["year"].isin([1, 2, 3, 4])]
y_test = y[m_df["year"] == 5]


#%% random forest regression 
# initialize random forest model
rf_model = RandomForestRegressor(
    #tried 100 (MAE 5.1875),150 (MAE 5), 200(4.75), 250(MAE 5), 1000 (MAE 4.875) 
    #200 was the best accorss all evaluation metrics 
    n_estimators=200, 
    random_state=60 #so that results are repeatable 
)

# train model
rf_model.fit(X_train, y_train)

#generate predictions 
y_pred_rf = rf_model.predict(X_test)

# round predictions to whole numbers and restrict to 1-100
y_pred_rf = np.clip(np.round(y_pred_rf), 1, 100).astype(int)

# create results dataframe
results_df_rf = pd.DataFrame({
    "Actual ESS": y_test,
    "Predicted ESS": y_pred_rf
})

# save results to csv
#results_df_rf.to_csv("results_df_rf.csv", index=False)

# evaluate
print('Random Forest Iteration 1:' )
mae_rf = mean_absolute_error(y_test, y_pred_rf)
print("Random Forest MAE:", mae_rf)
mse_rf= mean_squared_error(y_test, y_pred_rf)
print("MSE:", mse_rf)
rmse_rf = root_mean_squared_error(y_test, y_pred_rf)
print("RMSE:", rmse_rf)
max_diff_rf = max(abs(a - b) for a, b in zip(y_test, y_pred_rf))
print("Max Difference", max_diff_rf)

#%% random forest regression 
# initialize random forest model
rf_model_c = RandomForestRegressor(
    criterion="absolute_error", # reduces sensativity to outliers 
    n_estimators=200, 
    random_state=60 #so that results are repeatable 
)

# train model
rf_model_c.fit(X_train, y_train)

#generate predictions 
y_pred_rf = rf_model_c.predict(X_test)

# round predictions to whole numbers and restrict to 1-100
y_pred_rf = np.clip(np.round(y_pred_rf), 1, 100).astype(int)

# create results dataframe
results_df_rf = pd.DataFrame({
    "Actual ESS": y_test,
    "Predicted ESS": y_pred_rf
})

# evaluate
print('\n Random Forest Iteration 2:' )
mae_rf = mean_absolute_error(y_test, y_pred_rf)
print("Random Forest MAE:", mae_rf)
mse_rf= mean_squared_error(y_test, y_pred_rf)
print("MSE:", mse_rf)
rmse_rf = root_mean_squared_error(y_test, y_pred_rf)
print("RMSE:", rmse_rf)
max_diff_rf = max(abs(a - b) for a, b in zip(y_test, y_pred_rf))
print("Max Difference", max_diff_rf)

#%% random forest regression 
# feature reduction https://medium.com/data-science/improving-random-forest-in-python-part-1-893916666cd
fearures = X_All_Predictors
feature_list = list(fearures.columns)

# Get numerical feature importances
importances = list(rf_model.feature_importances_)
# List of tuples with variable and importance
feature_importances = [(feature, round(importance, 2)) for feature, importance in zip(feature_list, importances)]
# Sort the feature importances by most important first
feature_importances = sorted(feature_importances, key = lambda x: x[1], reverse = True)
# Print out the feature and importances 
#[print('Variable: {:20} Importance: {}'.format(*pair)) for pair in feature_importances]

# list of x locations for plotting
x_values = list(range(len(importances)))

# List of features sorted from most to least important
sorted_importances = [importance[1] for importance in feature_importances]
sorted_features = [importance[0] for importance in feature_importances]
# Cumulative importances
cumulative_importances = np.cumsum(sorted_importances)
# Make a line graph
plt.plot(x_values, cumulative_importances, 'g-')
# Draw line at 95% of importance retained
plt.hlines(y = 0.95, xmin=0, xmax=len(sorted_importances), color = 'r', linestyles = 'dashed')
# Format x ticks and labels
plt.xticks(x_values, sorted_features, rotation = 'vertical')
# Axis labels and title
plt.xlabel('Variable'); plt.ylabel('Cumulative Importance'); plt.title('Cumulative Importances');

# Find number of features for cumulative importance of 95%
# Add 1 because Python is zero-indexed
#print('\n Number of features for 95% importance:', np.where(cumulative_importances > 0.95)[0][0] + 1)

# Extract the names of the most important features
important_feature_names = [feature[0] for feature in feature_importances[0:20]]
# Find the columns of the most important features
#important_indices = [feature_list.index(feature) for feature in important_feature_names]
#%%

X_important = X_All_Predictors[important_feature_names]
# split training and test data by year (making predicitons on the last year of data instead of random split)
# use same training data for all models for the first pass 
# split training and testing data
X_train = X_important[m_df["year"].isin([1, 2, 3, 4])] #Hard code years selected instead of % split year index for modeling and to address skipping over 2020, lag variable addressed in feature engineering  
X_test = X_important[m_df["year"] == 5]

# initialize random forest model
rf_model = RandomForestRegressor(
    #tried 100 (MAE 5.1875),150 (MAE 5), 200(4.75), 250(MAE 5), 1000 (MAE 4.875) 
    #200 was the best accorss all evaluation metrics 
    n_estimators=200, 
    random_state=60 #so that results are repeatable 
)

# train model
rf_model.fit(X_train, y_train)

#generate predictions 
y_pred_rf = rf_model.predict(X_test)

# round predictions to whole numbers and restrict to 1-100
y_pred_rf = np.clip(np.round(y_pred_rf), 1, 100).astype(int)

# create results dataframe
results_df_rf = pd.DataFrame({
    "Actual ESS": y_test,
    "Predicted ESS": y_pred_rf
})

# evaluate
print('\n Random Forest Iteration 3:')
mae_rf = mean_absolute_error(y_test, y_pred_rf)
print("MAE:", mae_rf)
mse_rf= mean_squared_error(y_test, y_pred_rf)
print("MSE:", mse_rf)
rmse_rf = root_mean_squared_error(y_test, y_pred_rf)
print("RMSE:", rmse_rf)
max_diff_rf = max(abs(a - b) for a, b in zip(y_test, y_pred_rf))
print("Max Difference", max_diff_rf)
#%%
#https://scikit-learn.org/stable/auto_examples/compose/plot_transformed_target.html
X = X_All_Predictors
# split training and test data by year (making predicitons on the last year of data instead of random split)
# use same training data for all models for the first pass 
# split training and testing data
X_train = X[m_df["year"].isin([1, 2, 3, 4])] #Hard code years selected instead of % split year index for modeling and to address skipping over 2020, lag variable addressed in feature engineering  
X_test = X[m_df["year"] == 5]

rf_model = RandomForestRegressor(
    #tried 100 (MAE 5.1875),150 (MAE 5), 200(4.75), 250(MAE 5), 1000 (MAE 4.875) 
    #200 was the best accorss all evaluation metrics 
    n_estimators=200, 
    random_state=60 #so that results are repeatable 
)
TTR_model = TransformedTargetRegressor(
    regressor=rf_model,
    func=np.log1p,
    inverse_func=np.expm1
)

TTR_model.fit(X_train, y_train)
#generate predictions 
y_pred_rf = TTR_model.predict(X_test)

# round predictions to whole numbers and restrict to 1-100
y_pred_rf = np.clip(np.round(y_pred_rf), 1, 100).astype(int)

# create results dataframe
results_df_rf = pd.DataFrame({
    "Actual ESS": y_test,
    "Predicted ESS": y_pred_rf
})

# evaluate
print('\n Random Forest Iteration 4:')
mae_rf = mean_absolute_error(y_test, y_pred_rf)
print("MAE:", mae_rf)
mse_rf= mean_squared_error(y_test, y_pred_rf)
print("MSE:", mse_rf)
rmse_rf = root_mean_squared_error(y_test, y_pred_rf)
print("RMSE:", rmse_rf)
max_diff_rf = max(abs(a - b) for a, b in zip(y_test, y_pred_rf))
print("Max Difference", max_diff_rf)