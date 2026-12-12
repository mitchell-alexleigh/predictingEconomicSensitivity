#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 19:59:02 2026

@author: alex
"""

import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor

#%%
#--------------------EDA functions-------------------- 
# Completeness of each individual observation
def county_year_completeness(df):
    nn_df = df.copy()
    nn_df["non_null_count"] = nn_df.drop(columns=["county", "year"]).notna().sum(axis=1)
    nn_df["total"] = df.shape[1] - 2
    nn_df["percent_retained"] = nn_df["non_null_count"] / nn_df["total"]
    return nn_df[["county", "year", "non_null_count", "total", "percent_retained"]]


# completeness summary across each county's years
def county_completeness(df):
    nn_df = county_year_completeness(df)
    county_summary = nn_df.groupby("county")[["non_null_count", "total"]].sum()
    county_summary["percent_retained"] = county_summary["non_null_count"] / county_summary["total"]
    return county_summary


# Completeness summary across all counties in each year
def year_completeness(df):
    nn_df = county_year_completeness(df)
    year_summary = nn_df.groupby("year")[["non_null_count", "total"]].sum()
    year_summary["Completeness"] = year_summary["non_null_count"] / year_summary["total"]
    return year_summary


# Completeness for each metric across all rows
def metric_completeness(df):
    metric_df = df.copy()
    missing_metric = metric_df.isnull().sum().to_frame("Null Count")
    missing_metric["Total"] = len(metric_df)
    missing_metric["Completeness"] = 1 - (missing_metric["Null Count"] / missing_metric["Total"])
    return missing_metric

def plot_boxplots(df, columns_to_plot):
    fig, axes = plt.subplots(nrows=len(columns_to_plot), ncols=1, figsize=(10, 3 * len(columns_to_plot)))
    
    if len(columns_to_plot) == 1:
        axes = [axes]

    for ax, col in zip(axes, columns_to_plot):
        ax.boxplot(df[col].dropna(), vert=False)
        ax.set_xlabel(col)
        ax.set_title(col, loc="left")
        ax.grid(axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()

# Visualize the correlation matrix
def corr_matrix_viz(corr_matrix, title):
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f',
                annot_kws={"size": 12})

    plt.title(title, fontsize=200)
    plt.xticks(fontsize=200)
    plt.yticks(fontsize=200)
    plt.show()

#%%
#read file to pd df 
df = pd.read_csv("CleanData/final_dataset.csv")
#Desktop/Data/CleanData/final_dataset.csv
df.columns = df.columns.str.strip()
#df = df.drop(columns=["walked or other means of transportation pct"])

#---------------------Data Quality Checks---------------------

#%%
#Grain Check
#Each row represents exactly one county year 
print('Total Rows:')
print(df[["county", "year"]].shape[0]) #total rows 
print('Total Rows with County and Year not null:')
print(df[["county", "year"]].dropna().shape[0]) #non-null rows 
print('Distinct Combinations of County and Year:')
print(df[["county", "year"]].drop_duplicates().shape[0]) # distinct records of county-years  

#Unique Values Check 
#get number of distinct counties and years 
print('distinct years:')
years = df[["year"]].drop_duplicates().shape[0]
print(years)   

print('distinct counties:')
counties = df[["county"]].drop_duplicates().shape[0]
print(counties)  


#%%
#Data Type Checks
print(f'{df.dtypes.value_counts()}')

#get columns that need to be conveted 
print('String and Int Columns that need to be converted:')
print(df.select_dtypes(include=[ "string"]).columns.tolist())
print(df.select_dtypes(include=[ "int"]).columns.tolist())

# data type clean up 
# convert strings to floats 
convert_cols = ['median monthly housing costs', 'median gross rent', 'occupation_management_occupation_management', 'occupation_natural_occupation_natural', 'occupation_production_occupation_production', 'occupation_sales_occupation_sales', 'occupation_service_occupation_service']

#convert all columns in convert_df to float removing special characters 
df[convert_cols] = df[convert_cols].apply(lambda col: pd.to_numeric(col.str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce"))

#Recheck- expecting exactly one column = int and 1 = string for county and year, the remander should be floats  
print(f'{df.dtypes.value_counts()}')

#%%
#Data Completeness Check 
print('total data points')
df_shape = df.shape
columns = df_shape[0]
rows = df_shape[1]
tdp = columns*rows#number of records by number of metrics (don't include identifiers )  
print(f'Total Number of Data Points: {tdp}')

pre_county_year_summary = county_year_completeness(df)
print(f'County Year Completeness: {pre_county_year_summary}')
pre_county_summary = county_completeness(df)
print(f'County Completeness: {pre_county_summary}')
pre_year_summary = year_completeness(df)
print(f'Year Completeness: {pre_year_summary}')
pre_missing_metric = metric_completeness(df)
print(f'Mertic Completeness: {pre_missing_metric}')

#%%
#---------------------Feature Engineering: Economic Sensativity Score---------------------

#%%
#drop yerar 2020 becasue it has less than 40% of data populated and impacted by covid 
df = df[df["year"] != 2020]
#create an index for year 
##index handles years not being consecutive 
##index is preferable for LASSO model 

#get unique years 
years = sorted(df["year"].unique())
#generate index starting with 1 for years 
year_index = {year: i + 1 for i, year in enumerate(years)}
#map year index to yeats in df
df["year_index"] = df["year"].map(year_index)

#save index to year mapping for model interpreation later 
year_map_df = df[["year","year_index"]].drop_duplicates()
year_map_df.to_csv('year_mapping.csv', index=False) 

#replace "year" with year index and drop index column 
df["year"] = df["year_index"]
df = df.drop(columns =["year_index"])

#%%
#Select columns to include in Economic Sensativity Score based on existing projects 
ess_columns = ["median monthly housing costs", "median gross rent", "% uninsured", "unemployment rate (%)", "poverty pct", "median household income","food insecure pct","no vehicle available pct"]

#create df of ess columns with indentifier columns 
ess_table_columns = ['county', 'year'] + ess_columns 

#select netrics that are likely important to economic sensativity score. AKA I really want to keep these 
ess_df = df[ess_table_columns]

#drop 2018, not needed because ESS will be predicted using previous years perdictor variables. 2018 does not need to be concidered for completeness checks of ESS data 
ess_df = ess_df[ess_df["year"] != 1] 

#get df for assessing completeness and feature selection for non ess metrics 
feature_df = df.drop(columns =ess_columns)

#%%
missing_metric_ess = metric_completeness(ess_df)
print(f'ESS Metric Completeness: {missing_metric_ess}')
ess_county_completeness = county_completeness(ess_df)
print(f'ESS County Year Completeness: {ess_county_completeness}')
#get list of counties with complete data 
ess_counties = ess_county_completeness.loc[ess_county_completeness["percent_retained"] ==1 ].index.tolist()
#get data frame of ESS columns for complete counties 
ess_df = ess_df[ess_df["county"].isin(ess_counties)]
#export ess df to csv
#note: there are no null in this dataset 
ess_df.to_csv('ess.csv', index=False) 


#%%
#read scoring data file to pd df 
#df contains only metrics relevant to the economic sensativity score 
num_ess_df = ess_df.iloc[:, 2:]#no nulls in dataset 
#%%
#standardize the data 

scaler = StandardScaler()
norm_ess = scaler.fit_transform(num_ess_df)

#%%
#perform Principal Component Analysis 
pca = PCA()
pca.fit(norm_ess)

#%% 
# how individual features contribute to each PC 
# Each row represents a principal component.
# Each column represents one of your original variables.
# Each value represents that variable's loading for that component.
pca_comp = pca.components_
print("pca comonents:")
print(pca_comp)

#how much variance explained *by* each PC 
pca_evr = pca.explained_variance_ratio_
print("pca exmplained variance ratio:")
print(pca_evr)


#%%
# create df to analyze pca results 
features = num_ess_df.columns #retreive column names from df of numbers for ess 


#%%
#get df of PCs with their explained variance ratio and pca components by original column name 

#generate pc names to identify each row 
pc_names = [f"PC{i+1}" for i in range(pca_comp.shape[0])]

#create df with explained variance ratio for each pc 
evr_df = pd.DataFrame(pca_evr, columns=["Explained Variance Ratio"], index=pc_names)
#add cumulative explained variences to df 
evr_df["Cumulative Explained Variance"] = evr_df["Explained Variance Ratio"].cumsum()

#get loadings df with components (loadings) by column name for each pc 
loadings_df = pd.DataFrame(pca_comp, columns=features, index=pc_names)

#combine explained variance ratio and loadings into one df
pca_results_df = evr_df.join(loadings_df)

#export to csv for analysis  
#pca_results_df.to_csv('pca_results_df.csv', index=True) 

#%%
#calculate weights using PC1 
#get component loadings for pc 1 
pc1_component_loadings = pca_comp[0]
#get absolute value for each loading
abs_pc1_component_loadings = np.abs(pc1_component_loadings) 
#get sum of all the loadings 
sum_abs_pc1_component_loadings = np.sum(abs_pc1_component_loadings)
#get weights by deviding each loading by the sum - weights represent % of total 
weights = abs_pc1_component_loadings/sum_abs_pc1_component_loadings

#%%
# assign direction to indicate if it should have positive or negative effect on economic sensatitivy (reveresed because higher score = more sensative)
direction = pd.Series({
    "median monthly housing costs": 1,
    "median gross rent": 1,
    "% uninsured": 1,
    "unemployment rate (%)": 1,
    "poverty pct": 1,
    "median household income": -1,
    "food insecure pct": 1,
    "no vehicle available pct": 1
})

# apply direction to PCA weights
weights_w_direction = pd.Series(weights, index=features) * direction

#%%
#covert array of normalized values to df using feautres (column names) as the columns 
norm_ess_df = pd.DataFrame(norm_ess, columns=features, index=ess_df.index)

# multiply standardized indicators by their assigned weights (with +/- direction)
weighted_ess_df = norm_ess_df * weights_w_direction
#%%
# Calcaulate score 
#sum the weighted values 
ess_df["ESS"] = weighted_ess_df.sum(axis=1)
#stadardize on a scale of 1 to 100 

#AI generated: Standardize Now I want to standardize a score on a scale from 1 to 100 lines 112 - 117 
#AI suggested the formual and template for pythonscrip to standardize score 
# get minimum and maximum ESS values
ess_min = ess_df["ESS"].min()
ess_max = ess_df["ESS"].max()

# standardize ESS to a scale of 1-100 for final economic sensativity score
ess_df["ESS"] = 1 + ((ess_df["ESS"] - ess_min) / (ess_max - ess_min)) * 99
# round score for all even values 1-100 
ess_df["ESS"] = ess_df["ESS"].round(0)

#%%
#shift year index back one so that 2019 ESS matches on 2018 predictors and so on 
ess_df["year"] = ess_df["year"] - 1 #

# left join df with ess_df on county and year
full_df = ess_df.merge(feature_df, on=["county", "year"], how="left")

# drop columns containing any null values
full_df = full_df.dropna(axis=1)

# drop features included in ESS for building the model while maintaining full DF for EDA 
model_df = full_df.drop(columns =ess_columns)



#%%
#---------------------Exploratory Data Analysis---------------------

#%%
#Summary stats ESS 
ess_df.describe()
#%%
#Distribution of ESS https://seaborn.pydata.org/tutorial/distributions.html
#Notes: ESS is not normally distributed. Normal distribution is not assumed for Multiple Linear Regression, Random Forest and ARIMA . LASSO might perform better with Box-Cox transformation becuase data is concentraited on the left. 
sns.histplot(data=model_df, x="ESS", kde=True, bins=20)

plt.title("Distribution Economic Sensativity Score")
plt.xlabel("ESS")
plt.ylabel("Frequency")
plt.show()
#%%
#Correlation Analysis: Redundency and Multicolinarity amongst predictor variables 
model_df_metrics = model_df.select_dtypes(include="number").drop(columns=["year"], errors="ignore")

#%%
#add columns to drop due to redundency (based on data defintions and highlighted by high corrleation) 
#after dropping columns, re-run analysis and plots 
redun_columns_to_drop = ["walked or other means of transportation pct","graduate or professional degree pct", "high school graduate or higher pct", "bachelor's degree or higher pct", "hpi", "hpi with 1990 base", "hpi with 2000 base", "drug overdose mortality rate", "vacant pct",'hiv prevalence rate','years of potential life lost rate',"hiv cases pct", "chlamydia rate",'% some college','firearm fatalities rate','% children in poverty','% severe housing problems','deaths pct']

#get df of metrics with reduced columns for analysis  
model_df_metrics = model_df_metrics.drop(columns=redun_columns_to_drop) 
#get df for modeling with reduced columns 
model_df = model_df.drop(columns=redun_columns_to_drop) 

#%%
# Inital Redundency Check (Do this before checking for multicoliniarity with VIF to first reduce the number of variables)
#create correlation matrix 
corr_matrix = model_df_metrics.corr()

# get features with at least one high correlation
# get only columns that have at least one value that is over .85 or below -.85
high_corr_features = corr_matrix.columns[((corr_matrix > 0.85) | (corr_matrix < -0.85)).sum() > 1]

# Get df with only the feilds identified in high_corr_features  
high_corr_df = model_df_metrics[high_corr_features]

# Calculate correlation matrix using only those features
high_corr_matrix = high_corr_df.corr()

corr_matrix_viz(high_corr_matrix, "")

#%% 
#perform VIF to understand multicoliniary (do not address yet becauase not all models are affected by multicolliniarity and different models might need different variables removed
#Code follows: https://www.geeksforgeeks.org/python/detecting-multicollinearity-with-vif-python/
# Notes: Potential Problems: Education, Occupation, Transporation, Industry, Health 
X = model_df_metrics.drop(columns=['ESS']) 

vif_data = pd.DataFrame()
vif_data["feature"] = X.columns

vif_data["VIF"] = [variance_inflation_factor(X.values, i)
                          for i in range(len(X.columns))]
print(vif_data)


#%%linear Relationship analysis (For multiple linear regression and LASSO)
#Notes: Run all models with same datast for first pass then perform additional feature selection and transformation to improve models. Suggested imporvement for multuple linear regression and LASSO: Take 1. Drop all variables that do not have linear relationship with ESS, take 2. Handle Non-Linear Relationships 

predicor_metrics = model_df_metrics.drop(columns=["ESS"])

for col in predicor_metrics:
    sns.regplot(data=model_df_metrics, x=col, y="ESS", line_kws={"color": "red"}, scatter_kws={"alpha": 0.5})
    plt.title(f"ESS vs {col}")
    plt.show()


#%% export modle df to csv 
model_df.to_csv('model_data.csv', index=False) 

