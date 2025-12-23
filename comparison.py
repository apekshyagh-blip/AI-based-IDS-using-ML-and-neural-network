import json
import pandas as pd
import matplotlib.pyplot as plt

# Load results from previous scripts (Part 2 and Part 3)
with open('results_ml.json', 'r') as f:
    results2 = json.load(f)

with open('results_nnm.json', 'r') as f:
    results3 = json.load(f)

# Extract variables
dt_accuracy = results2['dt_accuracy']
dt_precision = results2['dt_precision']
dt_recall = results2['dt_recall']
dt_f1 = results2['dt_f1']

svm_accuracy = results2['svc_accuracy']
svm_precision = results2['svc_precision']
svm_recall = results2['svc_recall']
svm_f1 = results2['svc_f1']

nn_accuracy = results3['nn_accuracy']
nn_precision = results3['nn_precision']
nn_recall = results3['nn_recall']
nn_f1 = results3['nn_f1']

# Store all results from Parts 2 and 3
results = {
    'Model': ['Decision Tree', 'SVM', 'Neural Network'],
    'Accuracy': [dt_accuracy, svm_accuracy, nn_accuracy],
    'Precision': [dt_precision, svm_precision, nn_precision],
    'Recall': [dt_recall, svm_recall, nn_recall],
    'F1-Score': [dt_f1, svm_f1, nn_f1]
}

results_df = pd.DataFrame(results)
print("Model comparison table:")
print(results_df)

# Identify best model based on F1-Score
best_idx = results_df['F1-Score'].idxmax()
best_model = results_df.loc[best_idx, 'Model']
best_f1 = results_df.loc[best_idx, 'F1-Score']
print(f"\nBest model based on F1-Score: {best_model} (F1 = {best_f1:.4f})")

# Visualization
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = range(len(results['Model']))
width = 0.2

fig, ax = plt.subplots(figsize=(12, 6))
for i, metric in enumerate(metrics):
    ax.bar([p + width * i for p in x], results[metric], width, label=metric)

ax.set_xlabel('Models')
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison')
ax.set_xticks([p + width * 1.5 for p in x])
ax.set_xticklabels(results['Model'])
ax.legend()
plt.tight_layout()
plt.savefig('model_comparison.png')
print("\nModel comparison plot saved as model_comparison.png")