#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 15 20:42:18 2026

@author: alex
"""

import pandas as pd 
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error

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
#%%
#Multiple linear regression/ time series regression https://www.geeksforgeeks.org/data-science/time-series-regression/
# initialize linear regression
mlr_model = LinearRegression()

# train model
mlr_model.fit(X_train, y_train)

# generate predictions
y_pred = mlr_model.predict(X_test)
y_pred = np.round(y_pred).astype(int)

# send results to DF
results_lr_df_1 = pd.DataFrame({
    "Actual ESS": y_test,
    "Predicted ESS": y_pred
})


# evaluate 
print("______Iteration 1 - Uses All Predictor Variables______")
mae_lr = mean_absolute_error(y_test, y_pred)
print("MAE:", mae_lr)
mse_lr = mean_squared_error(y_test, y_pred)
print("MSE:", mse_lr)
rmse_lr = root_mean_squared_error(y_test, y_pred)
print("RMSE:", rmse_lr)
max_diff_lr = max(abs(a - b) for a, b in zip(y_test, y_pred))
print("Max Difference", max_diff_lr)
#%%
## Model imporvements- review VIF and linear relationships and remove variables to reduce multicoliniarity while keeping the variable(s) with stronest linear relationships 
## education - 'less than 9th grade pct'
## Transporation -  public transporation: pct 
#Occupation - keep occupation_serice_occupation_service 
#indistry - keep constuction and manufacturing 
# Health and Wellbeing -  drug overdose deaths pct, firearm fatalitities deaths, child mortality rate, food environment index, teen birth rate, injury death rate, snap pct 
#other- keep occupied pct

X = X_All_Predictors[['less than 9th grade pct', 'public transportation: pct', 'occupation_service_occupation_service', 'construction pct', 'manufacturing pct', 'drug overdose deaths pct', 'firearm fatalities pct', 'child mortality rate', 'food environment index', 'teen birth rate', 'injury death rate', 'snap pct', 'occupied pct']]
#split training and test data by year (making predicitons on the last year of data instead of random split)
# split training and testing data
X_train = X[m_df["year"].isin([1, 2, 3, 4])] #Hard code years selected instead of % split year index for modeling and to address skipping over 2020, lag variable addressed in feature engineering  
X_test = X[m_df["year"] == 5]

y_train = y[m_df["year"].isin([1, 2, 3, 4])]
y_test = y[m_df["year"] == 5]

#Multiple linear regression/ time series regression https://www.geeksforgeeks.org/data-science/time-series-regression/
# initialize linear regression
mlr_model = LinearRegression()

# train model
mlr_model.fit(X_train, y_train)

# generate predictions
y_pred = mlr_model.predict(X_test)
y_pred = np.round(y_pred).astype(int)

# send results to DF
results_lr_df_2 = pd.DataFrame({
    "Actual ESS": y_test,
    "Predicted ESS": y_pred
})

#Best Model 

#save results to csv for external analysis 
results_lr_df_2.to_csv('results_df_lr.csv', index=False) 

mlr_coefficients = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": mlr_model.coef_
})

mlr_coefficients = mlr_coefficients.sort_values(
    by="Coefficient", ascending=False
)



# evaluate 
print("\n")
print("______Iteration 2 - Uses Select Features based on VIF and Linear Relationship Analysis______")
mae_lr = mean_absolute_error(y_test, y_pred)
print("MAE:", mae_lr)
mse_lr = mean_squared_error(y_test, y_pred)
print("MSE:", mse_lr)
rmse_lr = root_mean_squared_error(y_test, y_pred)
print("RMSE:", rmse_lr)
max_diff_lr = max(abs(a - b) for a, b in zip(y_test, y_pred))
print("Max Difference", max_diff_lr)
#%%
#use features the Lasso Model selected 
X = X_All_Predictors[['less than 9th grade pct', 'manufacturing pct', 'retail trade pct', 'drug overdose deaths pct', 'firearm fatalities pct', 'child mortality rate', 'infant mortality rate', 'food environment index', 'teen birth rate', 'occupation_service_occupation_service', 'snap pct', '1 vehicle available pct', 'public transportation: pct']]
#split training and test data by year (making predicitons on the last year of data instead of random split)
# split training and testing data
X_train = X[m_df["year"].isin([1, 2, 3, 4])] #Hard code years selected instead of % split year index for modeling and to address skipping over 2020, lag variable addressed in feature engineering  
X_test = X[m_df["year"] == 5]

y_train = y[m_df["year"].isin([1, 2, 3, 4])]
y_test = y[m_df["year"] == 5]

#Multiple linear regression/ time series regression https://www.geeksforgeeks.org/data-science/time-series-regression/
# initialize linear regression
mlr_model = LinearRegression()

# train model
mlr_model.fit(X_train, y_train)

# generate predictions
y_pred = mlr_model.predict(X_test)
y_pred = np.round(y_pred).astype(int)

# send results to DF
results_lr_df_3 = pd.DataFrame({
    "Actual ESS": y_test,
    "Predicted ESS": y_pred
})


# evaluate 
print("\n")
print("______Iteration 3 - Uses Select Features based LASSO feature selection______") #honestly pretty simialar to my selection 
mae_lr = mean_absolute_error(y_test, y_pred)
print("MAE:", mae_lr)
mse_lr = mean_squared_error(y_test, y_pred)
print("MSE:", mse_lr)
rmse_lr = root_mean_squared_error(y_test, y_pred)
print("RMSE:", rmse_lr)
max_diff_lr = max(abs(a - b) for a, b in zip(y_test, y_pred))
print("Max Difference", max_diff_lr)

#%%
#best model coefficients 
print(mlr_coefficients)
print("Intercept:", mlr_model.intercept_)