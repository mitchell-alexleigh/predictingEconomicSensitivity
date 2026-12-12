#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov  7 21:11:25 2026

@author: alex
"""

import pandas as pd 
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

#%%
#read in modeling DF 
m_df = pd.read_csv("model_data.csv") 
#%%
#Set columns to subsets by purpose 

# target variable
y = m_df["ESS"]

# identification columns
id_cols = m_df[["county"]]

# predictor variables (model df excludes columns that are used to build the ESS )
X = m_df.drop(columns=['ESS',"county","year"])

#%%
# build ARIMA model for each county (only want to predict the results for the next year per county)
# sort data by county and year

# followed https://www.statsmodels.org/stable/examples/notebooks/generated/autoregressive_integrated_moving_average.html?utm_source=chatgpt.com


# sort data by county and year and create a copy of the data so that orgiginal dataset is unchanged 
arima_df = m_df.sort_values(by=["county", "year"]).copy() # only 5 years per county

# initialize list to store the results 
arima_results = []

# for each county in the datatset grouped by county train and test the time series model on the year 
for county, group in arima_df.groupby("county"):

    # set training and testing datasets 
    # AI USE: Troubleshooting model treating my year index as regular index instead of time series  lines 203 and 305 AI generated #train = group[group["year"].isin([1, 2, 3, 4])]["ESS"]
    train = group[group["year"].isin([1, 2, 3, 4])]["ESS"].reset_index(drop=True)
    #predict the last year #test = group[group["year"] == 5]["ESS"]
    test = group[group["year"] == 5]["ESS"].reset_index(drop=True)

    # initialize and fit ARIMA model
    arima_model = ARIMA(train, order=(0, 0, 0))
    #fit the model 
    arima_fit = arima_model.fit()

    # make the prediction on year 5
    prediction = arima_fit.forecast(steps=1)

    # store results in the dictionary 
    arima_results.append({
        "county": county,
        "Actual ESS": test.iloc[0],
        "Predicted ESS": prediction.iloc[0]
    })
    
#%%
# convert results list to dataframe
results_df_arima = pd.DataFrame(arima_results)

# round predictions to whole numbers and restrict to 1-100
results_df_arima["Predicted ESS"] = np.clip(
    np.round(results_df_arima["Predicted ESS"]), 1, 100
).astype(int)

# save results to csv
results_df_arima.to_csv("results_df_arima.csv", index=False)
#%%
#evaluate
mae_arima = mean_absolute_error(results_df_arima["Actual ESS"],results_df_arima["Predicted ESS"])
print("ARIMA MAE:", mae_arima)

mse_arima= mean_squared_error(results_df_arima["Actual ESS"], results_df_arima["Predicted ESS"])                                                                               
print("MSE:", mse_arima)

rmse_arima = root_mean_squared_error(results_df_arima["Actual ESS"], results_df_arima["Predicted ESS"])
print("RMSE:", rmse_arima)
#%%
max_diff_arima = max(abs(a - b) for a, b in zip(results_df_arima["Actual ESS"], results_df_arima["Predicted ESS"]))
print("Max Difference", max_diff_arima)

#Final evaulation 
#model not appropriate Data needs to be split by county and only predicted on year. This is not a valid model