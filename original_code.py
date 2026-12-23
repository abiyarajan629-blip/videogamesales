import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("/content/vgsales.csv")
print(df.head())

print(df.info())
print(df.isnull().sum())

df = df.dropna()
df = df.drop(columns=['Name'])

le = LabelEncoder()
for col in ['Platform', 'Genre', 'Publisher']:
    df[col] = le.fit_transform(df[col])

# Original code kept regional sales in X, causing target leakage.
X = df.drop(columns=['Global_Sales'])
y = df['Global_Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
