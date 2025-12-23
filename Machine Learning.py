import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import json

train = pd.read_csv("KDDTrain.csv")
test = pd.read_csv("KDDTest.csv")

# Use all feature columns except the last two (label and attack_type)
X_train = train.iloc[:, :-2]
y_train = train["label"]
X_test = test.iloc[:, :-2]
y_test = test["label"]

# Models
dt_model = DecisionTreeClassifier(max_depth=10, random_state=42)
svm_model = LinearSVC(random_state=42)

dt_model.fit(X_train, y_train)
svm_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)
svm_pred = svm_model.predict(X_test)

def metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    return acc, prec, rec, f1

dt_acc, dt_prec, dt_rec, dt_f1 = metrics(y_test, dt_pred)
svm_acc, svm_prec, svm_rec, svm_f1 = metrics(y_test, svm_pred)

print("Decision Tree Results:")
print(f"Accuracy: {dt_acc:.4f}")
print(f"Precision: {dt_prec:.4f}")
print(f"Recall: {dt_rec:.4f}")
print(f"F1-Score: {dt_f1:.4f}")

print("SVM Results:")
print(f"Accuracy: {svm_acc:.4f}")
print(f"Precision: {svm_prec:.4f}")
print(f"Recall: {svm_rec:.4f}")
print(f"F1-Score: {svm_f1:.4f}")

results_part2 = {
    'dt_accuracy': float(dt_acc),
    'dt_precision': float(dt_prec),
    'dt_recall': float(dt_rec),
    'dt_f1': float(dt_f1),
    'svc_accuracy': float(svm_acc),
    'svc_precision': float(svm_prec),
    'svc_recall': float(svm_rec),
    'svc_f1': float(svm_f1),
}

with open('results_ml.json', 'w') as f:
    json.dump(results_part2, f)

print("Results saved to results_ml.json")

# Save the Decision Tree model because it is the best model
joblib.dump(dt_model, 'best_model_selection.pkl')