import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ---------------------------------------------------------------------------
# TRAINING DATA
# Format: [rust_pct, wear_pct, crack_count, crack_area]  → label
# Labels: 0 = Healthy,  1 = Moderate wear,  2 = Critical / Replace now
# ---------------------------------------------------------------------------
# ADD MORE ROWS as you collect real blade images from the sugar mill.
# The more real data you add here, the more accurate the model becomes.

X = np.array([
    # Healthy blades
    [0.2,  1.5,  0,   0.0  ],
    [0.5,  2.0,  1,   12.0 ],
    [0.8,  3.0,  1,   15.0 ],
    [1.0,  4.0,  2,   20.0 ],

    # Moderate wear
    [2.5,  12.0, 4,   80.0 ],
    [3.0,  15.0, 5,   110.0],
    [4.0,  18.0, 6,   130.0],
    [5.0,  22.0, 7,   160.0],

    # Critical — replace immediately
    [8.0,  35.0, 12,  300.0],
    [10.0, 45.0, 15,  420.0],
    [14.0, 60.0, 20,  600.0],
    [18.0, 75.0, 28,  850.0],
])

y = np.array([0, 0, 0, 0,   1, 1, 1, 1,   2, 2, 2, 2])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("=== Model Evaluation ===")
print(classification_report(y_test, model.predict(X_test),
      labels=[0, 1, 2],
      target_names=["Healthy", "Moderate", "Critical"],
      zero_division=0))

# Save trained model
with open("ml/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved to ml/model.pkl")
