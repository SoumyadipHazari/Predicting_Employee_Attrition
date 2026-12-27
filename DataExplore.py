import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path

Base_path = Path(__file__).resolve().parent


train = pd.read_csv(Base_path / 'train.csv')
test = pd.read_csv(Base_path / 'test.csv')
sample_submission = pd.read_csv(Base_path / 'sample_submission.csv')

#shape of the both train and test dataset

train_cc = train.copy()
test_cc = test.copy()

print("shape of the train data:", train.shape) #Shape of the train data: (699689, 29)
print("shape of the test data:", test.shape) #Shape of the test data: (699689, 28)
print("shape of the copied train data -- ",train_cc.shape) #Shape of the copied train data: (699689, 29)
print("shape of the copied test data",test_cc.shape) #Shape of the copied test data: (699689, 28)

#first 5 rows of the train and test table
print("="*50)
print(train_cc.head(5))
print("="*50)
print(test_cc.head(5))

print("="*50)
train_cc.info()

"""
 #   Column                         Non-Null Count   Dtype  
---  ------                         --------------   -----  
 0   id                             699689 non-null  int64  
 1   age                            699689 non-null  int64  
 2   job_level                      699689 non-null  int64  
 3   monthly_income                 699689 non-null  int64  
 4   stock_option_level             699689 non-null  int64  
 5   salary_hike_pct                699689 non-null  float64
 6   years_at_company               699689 non-null  float64
 7   total_working_years            699689 non-null  float64
 8   years_since_promotion          699689 non-null  float64
 9   num_prior_companies            699689 non-null  int64  
 10  commute_minutes                699689 non-null  int64  
 11  overtime_hours_per_week        699689 non-null  float64
 12  business_travel_days_per_year  699689 non-null  int64  
 13  training_hours                 699689 non-null  int64  
 14  manager_support_score          699689 non-null  float64
 15  burnout_score                  699689 non-null  float64
 16  engagement_score               699689 non-null  float64
 17  work_life_balance_score        699689 non-null  float64
 18  performance_rating             699689 non-null  int64  
 19  last_review_score              699689 non-null  float64
 20  perceived_ai_job_risk          699689 non-null  float64
 21  gender                         699689 non-null  str    
 22  marital_status                 699689 non-null  str    
 23  education_level                699689 non-null  str    
 24  department                     699689 non-null  str    
 25  job_role                       699689 non-null  str    
 26  work_mode                      699689 non-null  str    
 27  uses_ai_tools_at_work          699689 non-null  bool   
 28  attrition                      699689 non-null  str    
dtypes: bool(1), float64(11), int64(10), str(7)

"""

print("Columns only in train:", sorted(set(train_cc.columns) - set(test_cc.columns)))
print("Columns only in test:", sorted(set(test_cc.columns) - set(train_cc.columns)))

# so from the columns only in train we can confirm that 'attrition' is the target column

# Columns only in train: ['attrition']
# columns only in test: [] 


# Target Feature Distribution
print("Number of listings for each attrition class:")
target_counts = train_cc['attrition'].value_counts().sort_index()
target_percentage = train_cc['attrition'].value_counts(normalize=True).sort_index() * 100

target_distribution = pd.DataFrame({'Count': target_counts, 'Percentage': target_percentage.round(2)}).reset_index()
print(target_distribution)

"""
Number of listings for each attrition class:
attrition   Count  Percentage
    No      575202       82.21
    Yes     124487       17.79

"""

# plt figure for the target distribution
plt.figure(figsize=(8, 6))
sns.barplot(x=target_counts.index, y= target_counts.values)

plt.title('Distribution of Attrition Classes')
plt.xlabel('Attrition Class')
plt.ylabel('Count')
plt.tight_layout()
plt.show()


print("Number of unique values for attrition class:", train_cc['attrition'].nunique())

print("Missing target values in attrition column:", train_cc["attrition"].isna().sum())

"""
Number of unique values for attrition class: 2
Missing target values in attrition column: 0

"""
# Numeirical Features Distribution

numerical_features = train_cc.select_dtypes("number").columns.drop(['id'])
print("Total numerical features present in the train dataset:", len(numerical_features))

numerical_summary = train_cc[numerical_features].describe().T.round(2)

numerical_summary['skew'] = train_cc[numerical_features].skew().round(2)
numerical_summary["kurtosis"] = train_cc[numerical_features].kurtosis().round(2)
numerical_summary['target_corr'] = train_cc[numerical_features].corrwith(train_cc['attrition'].map({'No': 0, 'Yes': 1})).round(3)
numerical_summary = numerical_summary.sort_values("skew", ascending=False)

print(numerical_summary)

train_cc[numerical_features].hist(bins = 30, figsize = (15,10), edgecolor = "black")
plt.suptitle("Histogram of numerical features", y = 1.05)

plt.tight_layout()
plt.show()

# function for the skewness and kurtosis

def skew_metric(skew_value):
    if skew_value < -1:
        return "Highly Negatively Skewed"
    elif -1 <= skew_value < -0.5:
        return "Moderately Negatively Skewed"
    elif -0.5 <= skew_value < 0:
        return "Slightly Negatively Skewed"
    elif 0 <= skew_value < 0.5:
        return "Approximately Symmetrical"
    elif 0.5 <= skew_value < 1:
        return "Moderately Positively Skewed"
    else:
        return "Highly Positively Skewed"

def kurt_metric(kurt_value):
    if kurt_value < -0.5:
        return "Platykuric"
    elif -0.5 <= kurt_value < 0.5:
        return "Mesokurtic"
    else:
        return "Leptokurtic"

numerical_summary['skewness_category'] = numerical_summary['skew'].apply(skew_metric)
numerical_summary['kurtosis_category'] = numerical_summary['kurtosis'].apply(kurt_metric)
print(numerical_summary[['skew', 'skewness_category', 'kurtosis', 'kurtosis_category']])

numerical_df = train_cc[numerical_features]
Q1 = numerical_df.quantile(0.25)
Q2 = numerical_df.quantile(0.5)
Q3 = numerical_df.quantile(0.75)

IQR = Q3 - Q1

Outlier_summary = pd.DataFrame({"unique values": numerical_df.nunique(),"Q1": Q1, "Median":Q2, "Q3":Q3, "IQR": IQR, "IQR Outlier Count": ((numerical_df < (Q1 - 1.5 * IQR)) | (numerical_df > (Q3 + 1.5 * IQR))).sum()})
Outlier_summary["Outlier Percentage"] = (Outlier_summary["IQR Outlier Count"] / len(train_cc)) * 100
print(Outlier_summary.round(2))

"""

Features                            unique values  IQR Outlier Count
age                                       44                843
job_level                                  5                  0
monthly_income                          5446              13661
stock_option_level                         4              34321
salary_hike_pct                          218               5869
years_at_company                         182               1038
total_working_years                      285               1605
years_since_promotion                    112              15494
num_prior_companies                        9              40902
commute_minutes                           72                  0
overtime_hours_per_week                  320              17447
business_travel_days_per_year             39                 14
training_hours                            50                462
manager_support_score                     91               2585
burnout_score                             91               5167
engagement_score                          91               2643
work_life_balance_score                   90              10945
performance_rating                         4                  0
last_review_score                         65               5024
perceived_ai_job_risk                     91               1577

"""

# Boxplots for the outlier analysis of numerical features

# Boxplots for the outlier analysis of numerical features

fig, axes = plt.subplots(5, 4, figsize=(24, 20))
axes = axes.flatten()

for i, numerical_feature in enumerate(numerical_features):

    outlier_pct = Outlier_summary.loc[
        numerical_feature, "Outlier Percentage"
    ]

    sns.boxplot(
        x=train_cc[numerical_feature],
        ax=axes[i],
        color="lightblue",
        whis=1.5,
        showmeans=True,
        meanprops={"marker": "D","markerfacecolor": "red","markeredgecolor": "black","markersize": 8},
        flierprops={"marker": "o","markersize": 2,"alpha": 0.3}
    )

    axes[i].set_title(
        f"{numerical_feature}\nOutliers: {outlier_pct:.2f}%",
        fontsize=11
    )

    axes[i].set_xlabel("")

plt.suptitle("Numerical Feature Outlier Analysis", fontsize=18)
plt.tight_layout()
plt.show()


#Pearson and Spearman Correlation heatmap

target = train_cc["attrition"].map({"No":0, "Yes":1})
numerical_summary["pearson_corr"] = (train_cc[numerical_features].corrwith(target, method="pearson"))

numerical_summary["spearman_corr"] = (train_cc[numerical_features].corrwith(target, method="spearman"))


numerical_summary["corr_difference"] = (
    numerical_summary["pearson_corr"] -
    numerical_summary["spearman_corr"]
).abs()

print(numerical_summary[["pearson_corr", "spearman_corr", "corr_difference"]].round(4))

"""
                               pearson_corr  spearman_corr  corr_difference
years_since_promotion                0.1219         0.1139           0.0080
overtime_hours_per_week              0.2405         0.2177           0.0228
business_travel_days_per_year        0.0105         0.0092           0.0013
monthly_income                      -0.0538        -0.0539           0.0002
stock_option_level                  -0.0144        -0.0151           0.0007
num_prior_companies                  0.0343         0.0335           0.0009
job_level                           -0.0528        -0.0529           0.0002
age                                 -0.0333        -0.0330           0.0003
burnout_score                        0.3773         0.3689           0.0084
training_hours                       0.0170         0.0170           0.0000
salary_hike_pct                     -0.1688        -0.1626           0.0061
engagement_score                    -0.3790        -0.3691           0.0099
perceived_ai_job_risk                0.1058         0.1040           0.0018
performance_rating                  -0.1896        -0.1900           0.0004
manager_support_score               -0.2905        -0.2830           0.0074
years_at_company                    -0.0419        -0.0452           0.0033
work_life_balance_score             -0.2502        -0.2402           0.0100
total_working_years                 -0.0314        -0.0338           0.0024
last_review_score                   -0.0894        -0.0862           0.0031
commute_minutes                      0.1020         0.0966           0.0054

"""

plt.figure(figsize = (8,12))
sns.heatmap(numerical_summary[["pearson_corr","spearman_corr","corr_difference"]],annot=True, fmt=".3f",cmap="coolwarm",center=0,vmin=-1,vmax=1,linewidths=0.5)

plt.title("Pearson vs Spearman target correlation with numerical features")
plt.tight_layout()
plt.show()

# Categorical Features 

categorical_features = train_cc.select_dtypes(exclude="number").drop(columns=["attrition"])
cat_summary = pd.DataFrame({
    "Feature": categorical_features.columns,
    "Unique values count": categorical_features.nunique().values,
    "Missing %": (categorical_features.isna().mean() * 100).round(2).values,
    "Top_values": categorical_features.mode().iloc[0].values,
    "Top share %": [round(categorical_features[c].value_counts(normalize=True).iloc[0] * 100, 1) for c in categorical_features.columns]
}).sort_values(["Unique values count"], ascending=False)

print(cat_summary)

#hist for the categrorical features
ncols = 2
nrows = int(np.ceil(len(categorical_features.columns) / ncols))
fig,axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(22, 5*nrows))
axes = axes.flatten()
for i, col in enumerate(categorical_features.columns):
    sns.countplot(data=train_cc, x=col, ax=axes[i],order=train_cc[col].value_counts().index)

axes[i].set_title(f"Distribution of {col}")
axes[i].set_xlabel(f"Unique values={train_cc[col].nunique()}")
axes[i].tick_params(axis="x", rotation=45)

for i in range(len(categorical_features.columns), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.show()

# missing value analysis

missing_count = train_cc.isna().sum()
missing_percentage = (missing_count/len(train_cc))*100

missing_summary = pd.DataFrame({
    "Missing Count": missing_count,
    "Missing Percentage": missing_percentage.round(2)
})

print("Missing Value Summary:")
print(missing_summary)
print("Total missing cells:", train_cc.isnull().sum().sum())
print("Total rows:", len(train))
print("Total columns:", len(train_cc.columns))
print("Rows with at least one missing value:", train_cc.isnull().any(axis=1).sum())

"""

                                        Missing Count  Missing Percentage
id                                         0                 0.0
age                                        0                 0.0
job_level                                  0                 0.0
monthly_income                             0                 0.0
stock_option_level                         0                 0.0
salary_hike_pct                            0                 0.0
years_at_company                           0                 0.0
total_working_years                        0                 0.0
years_since_promotion                      0                 0.0
num_prior_companies                        0                 0.0
commute_minutes                            0                 0.0
overtime_hours_per_week                    0                 0.0
business_travel_days_per_year              0                 0.0
training_hours                             0                 0.0
manager_support_score                      0                 0.0
burnout_score                              0                 0.0
engagement_score                           0                 0.0
work_life_balance_score                    0                 0.0
performance_rating                         0                 0.0
last_review_score                          0                 0.0
perceived_ai_job_risk                      0                 0.0
gender                                     0                 0.0
marital_status                             0                 0.0
education_level                            0                 0.0
department                                 0                 0.0
job_role                                   0                 0.0
work_mode                                  0                 0.0
uses_ai_tools_at_work                      0                 0.0
attrition                                  0                 0.0
Total missing cells: 0
Total rows: 699689
Total columns: 29
Rows with at least one missing value: 0

"""

plt.figure(figsize=(10, max(6, len(missing_summary)*0.35)))
sns.barplot(data=missing_summary.reset_index(names="Feature"), x = "Missing Percentage", y = "Feature")
plt.title("Percentage of missing values by features")
plt.xlabel("Missing values (%)")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# Duplicate analysis

train_feature = [c for c in train_cc.columns if c not in ["id", "attrition"]]
duplicate_mask = train_cc.duplicated(subset= train_feature, keep=False)
duplicate_summary = pd.DataFrame({"check":["Exact Duplicate rows", "Duplicate id values", "Extra duplicate feature rows (keep = 'first')", "All duplicate feature rows (keep=False)"], "count":[train_cc.duplicated().sum(),train_cc["id"].duplicated().sum(),train_cc.duplicated(subset=train_feature).sum(),duplicate_mask.sum()]})
print(duplicate_summary)

if duplicate_mask.any():
    print("Target distribution across identical feature rows:")
    print(train_cc.loc[duplicate_mask,"attrition"].value_counts().sort_index().reset_index())

"""

                                check                count
0                           Exact Duplicate rows      0
1                            Duplicate id values      0
2  Extra duplicate feature rows (keep = 'first')      0
3        All duplicate feature rows (keep=False)      0


"""

# Category features vs target distribution

categorical_cols_to_check = ["gender","marital_status", "education_level", "department", "job_role", "work_mode", "uses_ai_tools_at_work"]
ncols = 3
nrows = math.ceil(len(categorical_cols_to_check) / ncols)
fig,axes = plt.subplots(nrows, ncols, figsize=(22, 6*nrows))

axes = axes.flatten()
for i, col in enumerate(categorical_cols_to_check):
    ct = pd.crosstab(
        train_cc[col],
        train_cc["attrition"],
        normalize="index"
    ) * 100

    ct.plot(
        kind="bar",
        stacked=True,
        ax=axes[i],
        color=["#3498db", "#e74c3c"],
        legend=(i == 0)
    )

    axes[i].set_title(f"Attrition % by {col}")
    axes[i].set_ylabel("Percentage (%)")
    axes[i].set_xlabel(
        f"Unique values = {train_cc[col].nunique()}"
    )
    axes[i].set_ylim(0, 100)
    axes[i].tick_params(axis="x", rotation=45)

for j in range(len(categorical_cols_to_check), len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()