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

