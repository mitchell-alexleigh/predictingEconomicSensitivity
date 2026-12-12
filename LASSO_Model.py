#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 15 20:57:48 2026

@author: alex
"""

import pandas as pd 
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.linear_model import Lasso
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit


#%%

#read in modeling DF 
m_df = pd.read_csv("model_data.csv") 
#sort df for CV analysis, other runs not affected 
m_df = m_df.sort_values(by=["year", "county"]).reset_index(drop=True)
# Set columns to subsets by purpose 
# Note: these remain the same for each of the models 
# target variable
y = m_df["ESS"]

# identification columns
id_cols = m_df[["county", "year"]]

# predictor variables (model df excludes columns that are used to build the ESS )
X_All_Predictors = m_df.drop(columns=['ESS',"county", "year"])
#%%

#Set X value 
X = X_All_Predictors #use all predictors for first iteration of every model 

# split training and test data by year (making predicitons on the last year of data instead of random split)
# split training and testing data
X_train = X[m_df["year"].isin([1, 2, 3, 4])] #Hard code years selected instead of % split year index for modeling and to address skipping over 2020, lag variable addressed in feature engineering  
X_test = X[m_df["year"] == 5]

y_train = y[m_df["year"].isin([1, 2, 3, 4])]
y_test = y[m_df["year"] == 5]

#Lasso Regression https://medium.com/@nicktjandra/ridge-and-lasso-logistic-regression-in-sklearn-4f2856d46d24 and https://www.datacamp.com/tutorial/tutorial-lasso-ridge-regression
#uses same x and y split for testing and training as linear time series regression but with scalled data 
scaler = StandardScaler()

# fit scale and standardardize training data 
X_train_scaled = scaler.fit_transform(X_train)

# standardize test data using the training data scaling
X_test_scaled = scaler.transform(X_test)

# Initialized lasson model with 1.0 as baseline 
lasso_model = Lasso(alpha=1.0)

# train Lasso model
lasso_model.fit(X_train_scaled, y_train)

# generate predictions
y_pred_lasso = lasso_model.predict(X_test_scaled)

# round predictions to whole numbers and restrict to 1-100
y_pred_lasso = np.clip(np.round(y_pred_lasso), 1, 100).astype(int)


# Evaluate 
print("______Iteration 1 - Uses All Predictor Variables______")
mae_lasso = mean_absolute_error(y_test, y_pred_lasso)
print("Lasso MAE:", mae_lasso)
mse_lasso = mean_squared_error(y_test, y_pred_lasso)
print("MSE:", mse_lasso)
rmse_lasso = root_mean_squared_error(y_test, y_pred_lasso)
print("RMSE:", rmse_lasso)
max_lasso = max(abs(a - b) for a, b in zip(y_test, y_pred_lasso))
print("Max Difference", max_lasso)
#%% 
#Model imporvements- review VIF and linear relationships and remove variables to reduce multicoliniarity while keeping the variable(s) with stronest linear relationships 
## education - 'less than 9th grade pct'
## Transporation -  public transporation: pct 
#Occupation - keep occupation_serice_occupation_service 
#indistry - keep constuction and manufacturing 
# Health and Wellbeing -  drug overdose deaths pct, firearm fatalitities deaths, child mortality rate, food environment index, teen birth rate, injury death rate, snap pct 
#other- keep occupied pct
X = X_All_Predictors[['less than 9th grade pct', 'public transportation: pct', 'occupation_service_occupation_service', 'construction pct', 'manufacturing pct', 'drug overdose deaths pct', 'firearm fatalities pct', 'child mortality rate', 'food environment index', 'teen birth rate', 'injury death rate', 'snap pct', 'occupied pct']]

# split training and test data by year (making predicitons on the last year of data instead of random split)
# split training and testing data
X_train = X[m_df["year"].isin([1, 2, 3, 4])] #Hard code years selected instead of % split year index for modeling and to address skipping over 2020, lag variable addressed in feature engineering  
X_test = X[m_df["year"] == 5]

y_train = y[m_df["year"].isin([1, 2, 3, 4])]
y_test = y[m_df["year"] == 5]

#Lasso Regression https://medium.com/@nicktjandra/ridge-and-lasso-logistic-regression-in-sklearn-4f2856d46d24 and https://www.datacamp.com/tutorial/tutorial-lasso-ridge-regression
#uses same x and y split for testing and training as linear time series regression but with scalled data 
scaler = StandardScaler()

# fit scale and standardardize training data 
X_train_scaled = scaler.fit_transform(X_train)

# standardize test data using the training data scaling
X_test_scaled = scaler.transform(X_test)

# Initialized lasson model with 1.0 as baseline 
lasso_model = Lasso(alpha=1.0)

# train Lasso model
lasso_model.fit(X_train_scaled, y_train)

# generate predictions
y_pred_lasso = lasso_model.predict(X_test_scaled)

# round predictions to whole numbers and restrict to 1-100
y_pred_lasso = np.clip(np.round(y_pred_lasso), 1, 100).astype(int)


# Evaluate 
#Notes: model actually performed slightly worse. Go back to using all variables 
print("\n")
print("______Iteration 2 - started with only VIF and linear Regression features______")
mae_lasso = mean_absolute_error(y_test, y_pred_lasso)
print("Lasso MAE:", mae_lasso)
mse_lasso = mean_squared_error(y_test, y_pred_lasso)
print("MSE:", mse_lasso)
rmse_lasso = root_mean_squared_error(y_test, y_pred_lasso)
print("RMSE:", rmse_lasso)
max_lasso = max(abs(a - b) for a, b in zip(y_test, y_pred_lasso))
print("Max Difference", max_lasso)

#%%

#use CV to select best alpha to improve model
#Set X back to using all predictors 
X = X_All_Predictors 

# split training and test data by year (making predicitons on the last year of data instead of random split)
# split training and testing data
X_train = X[m_df["year"].isin([1, 2, 3, 4])] #Hard code years selected instead of % split year index for modeling and to address skipping over 2020, lag variable addressed in feature engineering  
X_test = X[m_df["year"] == 5]

y_train = y[m_df["year"].isin([1, 2, 3, 4])]
y_test = y[m_df["year"] == 5]

#Lasso Regression https://medium.com/@nicktjandra/ridge-and-lasso-logistic-regression-in-sklearn-4f2856d46d24 and https://www.datacamp.com/tutorial/tutorial-lasso-ridge-regression
#uses same x and y split for testing and training as linear time series regression but with scalled data 
scaler = StandardScaler()

# fit scale and standardardize training data 
X_train_scaled = scaler.fit_transform(X_train)

# standardize test data using the training data scaling
X_test_scaled = scaler.transform(X_test)


#Spliting time series data for CV: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=2, test_size=16) # 2 is min number of splits and data only has years, for same reason, no gaps. test size 16 keeps the 16 counties together 

#split data into folds before standardizing to split on original predictor values 
cv_splits = tscv.split(X_train)

#AI use: Asked Chat GPT to walk me through documentation for https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LassoCV.html 
#create the CV model 
lasso_cv = LassoCV(cv=cv_splits)
lasso_cv.fit(X_train_scaled, y_train)#fit the model on the scaled data 
print("\n")
print("______Iteration 3 - Started with all features and CV selected alpha______")

best_alpha = lasso_cv.alpha_ #best alpha 
num_retained = np.sum(lasso_cv.coef_ != 0) #number of predictors retained 
lasso_features = X_train.columns[lasso_cv.coef_ != 0].tolist()


# generate predictions
y_pred_lasso_cv = lasso_cv.predict(X_test_scaled)

# round predictions to whole numbers and restrict to 1-100
y_pred_lasso_cv = np.clip(np.round(y_pred_lasso_cv), 1, 100).astype(int)


# Evaluate 
mae_lasso_cv = mean_absolute_error(y_test, y_pred_lasso_cv)
print("Lasso CV MAE:", mae_lasso_cv)
mse_lasso_cv = mean_squared_error(y_test, y_pred_lasso_cv)
print("Lasso CV  MSE:", mse_lasso_cv)
rmse_lasso_cv = root_mean_squared_error(y_test, y_pred_lasso_cv)
print("Lasso CV  RMSE:", rmse_lasso_cv)
max_lasso_cv = max(abs(a - b) for a, b in zip(y_test, y_pred_lasso_cv))
print("Max Difference", max_lasso_cv)

#%%

#use CV to select best alpha to improve model
X = X_All_Predictors[['less than 9th grade pct', 'public transportation: pct', 'occupation_service_occupation_service', 'construction pct', 'manufacturing pct', 'drug overdose deaths pct', 'firearm fatalities pct', 'child mortality rate', 'food environment index', 'teen birth rate', 'injury death rate', 'snap pct', 'occupied pct']] 

# split training and test data by year (making predicitons on the last year of data instead of random split)
# split training and testing data
X_train = X[m_df["year"].isin([1, 2, 3, 4])] #Hard code years selected instead of % split year index for modeling and to address skipping over 2020, lag variable addressed in feature engineering  
X_test = X[m_df["year"] == 5]

y_train = y[m_df["year"].isin([1, 2, 3, 4])]
y_test = y[m_df["year"] == 5]

#Lasso Regression https://medium.com/@nicktjandra/ridge-and-lasso-logistic-regression-in-sklearn-4f2856d46d24 and https://www.datacamp.com/tutorial/tutorial-lasso-ridge-regression
#uses same x and y split for testing and training as linear time series regression but with scalled data 
scaler = StandardScaler()

# fit scale and standardardize training data 
X_train_scaled = scaler.fit_transform(X_train)

# standardize test data using the training data scaling
X_test_scaled = scaler.transform(X_test)


#Spliting time series data for CV: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=2, test_size=16) # 2 is min number of splits and data only has years, for same reason, no gaps. test size 16 keeps the 16 counties together 

#split data into folds before standardizing to split on original predictor values 
cv_splits = tscv.split(X_train)

#AI use: Asked Chat GPT to walk me through documentation for https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LassoCV.html 
#create the CV model 
lasso_cv = LassoCV(cv=cv_splits)
lasso_cv.fit(X_train_scaled, y_train)#fit the model on the scaled data 
print("\n")
print("______Iteration 4 - Started with only select features bassed on VIF and Linear relationship analysis and CV selected alpha______")

best_alpha = lasso_cv.alpha_ #best alpha 
num_retained = np.sum(lasso_cv.coef_ != 0) #number of predictors retained 
lasso_features = X_train.columns[lasso_cv.coef_ != 0].tolist()


# generate predictions
y_pred_lasso_cv = lasso_cv.predict(X_test_scaled)

# round predictions to whole numbers and restrict to 1-100
y_pred_lasso_cv = np.clip(np.round(y_pred_lasso_cv), 1, 100).astype(int)

# create results dataframe for best model
results_df_lasso_cv = pd.DataFrame({
    "Actual ESS": y_test,
    "Predicted ESS": y_pred_lasso_cv
})

#save results to csv for external analysis 
results_df_lasso_cv.to_csv('results_df_lasso_cv.csv', index=False) 

# Evaluate 
mae_lasso_cv = mean_absolute_error(y_test, y_pred_lasso_cv)
print("Lasso CV MAE:", mae_lasso_cv)
mse_lasso_cv = mean_squared_error(y_test, y_pred_lasso_cv)
print("Lasso CV  MSE:", mse_lasso_cv)
rmse_lasso_cv = root_mean_squared_error(y_test, y_pred_lasso_cv)
print("Lasso CV  RMSE:", rmse_lasso_cv)
max_lasso_cv = max(abs(a - b) for a, b in zip(y_test, y_pred_lasso_cv))
print("Max Difference", max_lasso_cv)


lasso_coefficients = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": lasso_model.coef_
})

lasso_coefficients = lasso_coefficients.sort_values(
    by="Coefficient", ascending=False
)

print(lasso_coefficients)
print("Intercept:", lasso_model.intercept_)