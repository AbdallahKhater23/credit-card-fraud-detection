import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

fraud_df = pd.read_csv("creditcard.csv", nrows=50000)
print(fraud_df.head())
print(fraud_df.info())
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced"
)
X = fraud_df.drop("Class", axis=1)
y = fraud_df["Class"]
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", model)])

pipeline.fit(X_train, y_train)
predict = pipeline.predict(X_valid)
print(classification_report(y_valid, predict))
