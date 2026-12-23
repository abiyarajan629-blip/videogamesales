import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Use this when the original vgsales.csv file is available.
df = pd.read_csv("vgsales.csv")
df = df.dropna(subset=["Platform", "Genre", "Publisher", "Year", "Global_Sales"])

# Safe features only.
# NA_Sales, EU_Sales, JP_Sales, and Other_Sales are excluded because
# they add up to Global_Sales and would cause target leakage.
X = df[["Platform", "Genre", "Publisher", "Year"]]
y = df["Global_Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocess = ColumnTransformer(
    [
        (
            "categories",
            OneHotEncoder(handle_unknown="ignore"),
            ["Platform", "Genre", "Publisher"],
        )
    ],
    remainder="passthrough",
)

model = Pipeline(
    [
        ("preprocess", preprocess),
        ("model", RandomForestRegressor(n_estimators=100, random_state=42)),
    ]
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, predictions))
print("R2:", r2_score(y_test, predictions))
