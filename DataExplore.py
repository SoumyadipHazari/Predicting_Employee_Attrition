import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
sample_submission = pd.read_csv('sample_submission.csv')

#shape of the both train and test dataset

train_cc = train.copy()
test_cc = test.copy()

print("shape of the train data:", train.shape)
print("shape of the test data:", test.shape)
print("shape of the copied train data -- ",train_cc.shape)
print("shape of the copied test data",test_cc.shape)

#first 5 rows of the train and test table
print("="*50)
print(train_cc.head(5))
print("="*50)
print(test_cc.head(5))

print("="*50)
train_cc.info()
print("Columns only in train:", sorted(set(train_cc.columns) - set(test_cc.columns)))
print("Columns only in train:", sorted(set(test_cc.columns) - set(train_cc.columns)))

# so from the columns only in train we can confirm that 'attrition' is the target column

