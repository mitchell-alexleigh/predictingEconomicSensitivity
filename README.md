Main.py creates the combined dataset used for EDA and Feature Engineering

dataProcessing.py contains the functions use by main to standardise the data into a common tabular format where each row represents one county year and each column represents a measure 

individual_transformations.py performs some additional clean up for individual datasets ran between the individual sources being standardized into the common format and being combined into the dataset used for EDA and Feature Engineering. Contains steps such as renaming columns and transforming counts to percentages. 

profiling.py performs initial profile of the data to confirm it was combined as expected by Main.py and ready for EDA and feature engineering

EDA_Feauture_Engineering creates the dataset used by the machine learning models. It includes the development of the ESS and exploratory data analysis performed to determine feature selection for the dataset to be used by the models. 

mLR_model.py builds and assesses all iterations of the multiple linear regression model 

LASSO_model.py builds and assesses all iterations of the LASSO

RF_model.py builds and assesses all iterations of the Random Forest Regression model

ARIMA_Model builds and assesses the initial run of the ARIMA model 


