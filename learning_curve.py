import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


df = pd.read_csv("data/telecom_churn.csv")

X = df.drop("churned", axis=1)
X = X.drop("customer_id", axis=1)
X = pd.get_dummies(X, drop_first=True)
y = df["churned"]

model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, class_weight='balanced')) 
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

train_sizes, train_scores, val_scores = learning_curve(
    model,
    X,
    y,
    cv=cv,
    scoring="f1",
    train_sizes=np.linspace(0.1, 1.0, 10), 
    n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)
val_mean = val_scores.mean(axis=1)
val_std = val_scores.std(axis=1)

plt.figure(figsize=(10, 6))

plt.plot(train_sizes, train_mean, 'o-', color='blue', label="Training Score")
plt.plot(train_sizes, val_mean, 'o-', color='orange', label="Validation Score")

plt.fill_between(train_sizes,
                 train_mean - train_std,
                 train_mean + train_std,
                 color='blue', alpha=0.15)

plt.fill_between(train_sizes,
                 val_mean - val_std,
                 val_mean + val_std,
                 color='orange', alpha=0.15)

plt.xlabel("Training Set Size")
plt.ylabel("F1 Score")
plt.title("Learning Curve - Logistic Regression (Balanced)")

plt.ylim(0, 1.0) 

plt.legend(loc="best")
plt.grid(True)
plt.tight_layout()

plt.savefig("learning_curve.png")
plt.show()