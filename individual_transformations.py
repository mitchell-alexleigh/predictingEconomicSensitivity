#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct 19 21:00:58 2026

@author: alex
"""

import pandas as pd
from dataProcessing import *
from pathlib import Path

def sum_columns(df,columns_to_sum,col_name):
    # Create a new column with the SUM of colum list 
    df[col_name] = df[columns_to_sum].sum(axis=1)
    #dropped summed columns 
    df.drop(columns_to_sum, axis=1, inplace=True)

def csv_to_df(p_folder,p_fileName): 
    filePath = f"{p_folder}/{p_fileName}"
    df = pd.read_csv(filePath)
    #make all columns lowercase 
    df.columns = df.columns.str.lower()
    return df 

def like_columns(df,search_term):
    #gets columns that share a search term 
    return [col for col in df.columns if search_term in col]

### AI USE: Prompt: modify following function. 
# def column_rename(df,num=1):
#     # takes a dataframe and number for selecting what to keep in the column name after spliting by !! 
#     #remanes each column, only keep column name after !! 
#     df.columns = df.columns.str.split("!!").str[-num]
#     return df

# Instead of keeping only one of the list items in the column name, I want to keep everything after the num position. For example if the num is -2 and the column name is Total!!Charged for gas!!$75 to $99 I want the output to be 'Charged for Gas $75 to $99'

def column_rename(df,num=-1,char='!!'):
    # takes a dataframe and number for selecting what to keep in the column name after spliting by !! 
    #remanes each column
    # Keep everything after the specified position when split by !! or other character
    df.columns = [
        " ".join(col.split(char)[num:])
        for col in df.columns
    ]
    return df

        
        
def df_to_csv(p_folder,p_fileName,df): 
    filePath = f"{p_folder}/{p_fileName}"
    df.to_csv(filePath, index=False)
    
def convert_to_pct(df, total, columns):
    #takes dataframe, the column that represents the entire population, and remaining columns and returns columns as a percent of the total 
    df = df.copy() # make copy so orginal(inputed df) is not mofified
    df[total] = pd.to_numeric(df[total].astype(str).str.replace(",", ""), errors="coerce")

    for col in columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
        df[col] = (df[col] / df[total]) * 100 
        df.rename(columns={col: f"{col} pct"}, inplace=True)
        
    df.drop(columns=total, inplace=True)

    return df
#clean up occupation tables keeping only the summary column
def clean_occupation_data(input_file, measure_col, output_file):
    df = csv_to_df('CleanData/combined', input_file)
    keep_cols = ['county','year'] + [measure_col]
    df = df[keep_cols]
    df.rename(columns={measure_col:output_file}, inplace=True)
    df_to_csv('CleanData/combined_prepped', f'{output_file}.csv', df)

    return df

#Education
# #goal: remove age factor, keep only 25+ (18-25 has different values captured)
#get all column names 
education_df = csv_to_df('CleanData/combined','Education_Combined.csv')
#print(column_list(education_df,False))
#get list of population columns (regardless of age group)
#print(like_columns(education_df,'25 years and over'))
#keep columsn for county and year as well as the summary of education attainment for 25 years and up (chooseing the largest demoragic group and excluding further breakdown)
cols_to_keep = ["county", "year"] + like_columns(education_df,'25 years and over')
education_df = education_df[cols_to_keep]
#clean up column names 
education_df = column_rename(education_df)
#transform to % instead of # of estimated number of residents 
t_columns = ['less than 9th grade','9th to 12th grade, no diploma','high school graduate (includes equivalency)','some college, no degree', "associate's degree", "bachelor's degree",'graduate or professional degree', 'high school graduate or higher',"bachelor's degree or higher"]
education_df_pct = convert_to_pct(education_df,'population 25 years and over',t_columns)
df_to_csv('CleanData/combined_prepped','Education.csv',education_df_pct)

#electric 
#goal: keep all columns, clean up names, transform to percent 
#get all column names 
electic_df = csv_to_df('CleanData/combined','Electric_Combined.csv')
#clean up column names 
electic_df = column_rename(electic_df,-2)
print(column_list(electic_df,False))
#transform to % instead of # of estimated number of residents 
t_columns = ['total not charged, not used, or payment included in other fees', 'total charged for electricity', 'charged for electricity less than $50', 'charged for electricity $50 to $99', 'charged for electricity $100 to $149', 'charged for electricity $150 to $199', 'charged for electricity $200 to $249', 'charged for electricity $250 or more']
#reorder columns 
column_order = ["county", "year",'total'] + t_columns
electic_df = electic_df[column_order] 
electic_df_pct = convert_to_pct(electic_df,'total',t_columns)
df_to_csv('CleanData/combined_prepped','Electric.csv',electic_df_pct)

#gas
#goal: keep all columns, clean up names, transform to percent 
#get all column names 
gas_df = csv_to_df('CleanData/combined','Gas_Combined.csv')
#clean up column names 
gas_df = column_rename(gas_df,-2)
print(column_list(gas_df,False))
#transform to % instead of # of estimated number of residents 
t_columns = ['total not charged, not used, or payment included in other fees', 'total charged for gas', 'charged for gas less than $25', 'charged for gas $25 to $49', 'charged for gas $50 to $74', 'charged for gas $75 to $99', 'charged for gas $100 to $149', 'charged for gas $150 or more']
#reorder columns 
column_order = ["county", "year",'total'] + t_columns
gas_df = gas_df[column_order] 
gas_df_pct = convert_to_pct(gas_df,'total',t_columns)
df_to_csv('CleanData/combined_prepped','gas.csv',gas_df_pct)

#health_input
health_input_df = csv_to_df('CleanData/combined','health_input_combined.csv')
#print(column_list(health_input_df,False))
all_cols = column_list(health_input_df,False)
#get columns to transform
t_columns = like_columns(health_input_df,'#')
#get stanard columns 
stand_col = ["county", "year",'population']
#combine lists 
comb_cols = stand_col + t_columns 
#get remaining columns  
remaining_columns = [item for item in all_cols if item not in comb_cols]
#reorder columns 
column_order = stand_col+ t_columns + remaining_columns
health_input_df = health_input_df[column_order] 
health_input_df_pct = convert_to_pct(health_input_df,'population',t_columns)
health_input_df_pct = column_rename(health_input_df_pct,char='#')
df_to_csv('CleanData/combined_prepped','health_input.csv',health_input_df_pct)

#health_output
health_input_sc = health_input_df[stand_col]
health_output_df = csv_to_df('CleanData/combined','health_output_combined.csv')
#join tables to get population field (these files are coming from the same excel spread sheet)
health_output_df = health_output_df.merge(health_input_sc,on=["year", "county"],how="left")
#print(column_list(health_output_df,False))
all_cols = column_list(health_output_df,False)
#get columns to transform
t_columns = like_columns(health_output_df,'#') + ['80th percentile income','20th percentile income']
#get stanard columns 
stand_col = ["county", "year",'population']
#combine lists 
comb_cols = stand_col + t_columns 
#get remaining columns  
remaining_columns = [item for item in all_cols if item not in comb_cols]
#reorder and select columns 
#print(t_columns)
#manually select columns because some already have % or rates calculated in dataset 
t_columns = ['# alcohol-impaired driving deaths', '# driving deaths', '# primary care physicians', '# mental health providers', '# workers who drive alone']
column_order = stand_col+ t_columns + remaining_columns
health_output_df = health_output_df[column_order] 
health_output_df_pct = convert_to_pct(health_output_df,'population',t_columns)
health_output_df_pct = column_rename(health_output_df_pct,char='#')
df_to_csv('CleanData/combined_prepped','health_output.csv',health_output_df_pct)

#houseprice index no additional clean up needed 
#labor_force 
#goal keep % column 
labor_force_df = csv_to_df('CleanData/combined','LaborForce_combined.csv')
all_cols = column_list(labor_force_df,False)
print(all_cols)
keep_cols = ['county name/state abbreviation', 'year', 'unemployment rate (%)']
labor_force_df = labor_force_df[keep_cols] 
labor_force_df.rename(columns={'county name/state abbreviation':'county'}, inplace=True)
df_to_csv('CleanData/combined_prepped','labor_force.csv',labor_force_df)

#occupation tables 
#goal: keep overall summary of occupation, not by industry
clean_occupation_data('Management_combined.csv', 'civilian employed population 16 years and over','occupation_management')
clean_occupation_data('Natural_combined.csv', 'civilian employed population 16 years and over','occupation_natural')
clean_occupation_data('Production_combined.csv', 'civilian employed population 16 years and over','occupation_production')
clean_occupation_data('Sales_combined.csv', 'civilian employed population 16 years and over','occupation_sales')
clean_occupation_data('Service_combined.csv', 'civilian employed population 16 years and over','occupation_service')

#employement_industry
industry_df = csv_to_df('CleanData/combined','Total_combined.csv')
industry_df = column_rename(industry_df,num=-1,char='!!')
all_cols = column_list(industry_df,False)
#print(all_cols)
#transform to % instead of # of estimated number of residents 
t_columns = ['agriculture, forestry, fishing and hunting, and mining', 'construction', 'manufacturing', 'wholesale trade', 'retail trade', 'transportation and warehousing, and utilities', 'information', 'finance and insurance, and real estate and rental and leasing', 'professional, scientific, and management, and administrative and waste management services', 'educational services, and health care and social assistance', 'arts, entertainment, and recreation, and accommodation and food services', 'other services, except public administration', 'public administration']
#reorder columns 
column_order = ['county', 'year', 'civilian employed population 16 years and over'] + t_columns
industry_df = industry_df[column_order] 
industry_df_pct = convert_to_pct(industry_df,'civilian employed population 16 years and over',t_columns)
df_to_csv('CleanData/combined_prepped','employement_industry.csv',industry_df_pct)

#occupancy
occupancy_df = csv_to_df('CleanData/combined','Occupancy_combined.csv')
occupancy_df = column_rename(occupancy_df,num=-1,char='!!')
all_cols = column_list(occupancy_df,False)
#print(all_cols)
t_columns = ['occupied', 'vacant']
column_order = ['county', 'year', 'total:'] + t_columns
occupancy_df = occupancy_df[column_order]
occupancy_df_pct = convert_to_pct(occupancy_df,'total:',t_columns)
df_to_csv('CleanData/combined_prepped','occupancy.csv',occupancy_df_pct)

#poverty
poverty_df = csv_to_df('CleanData/combined','PovertyAndMedianIncome_combined.csv')
all_cols = column_list(poverty_df,False)
#print(all_cols)
keep_cols = ['name','year', 'poverty percent, all ages','median household income']
poverty_df = poverty_df[keep_cols]
poverty_df = poverty_df[poverty_df["name"] != "Wisconsin"]
poverty_df.rename(columns={'poverty percent, all ages': "poverty pct"}, inplace=True)
poverty_df.rename(columns={'name': "county"}, inplace=True)
df_to_csv('CleanData/combined_prepped','poverty.csv',poverty_df)

#snap 
snap_df = csv_to_df('CleanData/combined','SnapBenafits_combined.csv')
all_cols = column_list(snap_df,False)
snap_df.rename(columns={'name': "county"}, inplace=True)
t_columns = ['snap']
keep_cols = ['county','year','total'] + t_columns
snap_df = snap_df[keep_cols]
snap_df_pct = convert_to_pct(snap_df,'total',t_columns)
df_to_csv('CleanData/combined_prepped','snap.csv',snap_df_pct)

#transportation
#note manual transformations made prior. 1. columns renamed accross files before combined  2. walk column with null values added where walked column did not exist. 
transportation_df = csv_to_df('CleanData/combined','transportation_combined.csv')
sum_columns(df=transportation_df,columns_to_sum = ['total:!!walked:', 'total:!!taxicab, motorcycle, bicycle, walked, or other means:'],col_name='Walked or Other Means of Transportation')
transportation_df = column_rename(transportation_df,num=-1,char='!!')
all_cols = column_list(transportation_df,False)
#print(all_cols)
t_columns = ['no vehicle available', '1 vehicle available', '2 vehicles available', '3 or more vehicles available', 'car, truck, or van - drove alone:', 'car, truck, or van - carpooled:', 'public transportation:', 'worked from home:', 'Walked or Other Means of Transportation']
keep_cols = ['county','year','total:'] + t_columns
transportation_df = transportation_df[keep_cols]
transportation_df_pct = convert_to_pct(transportation_df,'total:',t_columns)
df_to_csv('CleanData/combined_prepped','transportation.csv',transportation_df_pct)
