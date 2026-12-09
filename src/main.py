
import pandas as pd
from sklearn.model_selection import train_test_split
from naive_bayes import MixedNaiveBayes
from rule_based import RuleBasedAdBlocker

names = pd.read_csv(
    "datasets/advert_data_set_names.csv",
    skiprows=1,
    header=None
)[0].tolist()

data = pd.read_csv(
    "datasets/advert_data_set.data",
    header=None
)

data.columns = names

X = data.drop("category", axis=1)
y = data["category"]

print("Dataset shape:", data.shape)

print("\nFirst five rows:")
print(data.head())

print("\nCategory counts:")
print(y.value_counts())

print("\nFeature columns:", X.shape[1])

print("\nMissing values:", data.isnull().sum().sum())

# Splitting dataset for training vs testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining and Testing Data:")
print("Training examples:", len(X_train))
print("Testing examples:", len(X_test))
print("Training labels:", len(y_train))
print("Testing labels:", len(y_test))

# ----------- Naive Bayes classifier -----------
model = MixedNaiveBayes()

# Train classifier
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nNaive Bayes Predictions:")
print(predictions)

print("\nActual Labels:")
print(y_test.to_numpy())

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Performance metrics
accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, pos_label=1, zero_division=0
)

recall = recall_score(
    y_test, predictions, pos_label=1, zero_division=0
)

f1 = f1_score(
    y_test, predictions, pos_label=1, zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0

print("\n===== NAIVE BAYES RESULTS =====")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))
print("False Positive Rate:", round(false_positive_rate, 4))

print("\nConfusion Matrix:")
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

# ----------- Rule-based classifier -----------
rule_model = RuleBasedAdBlocker()

rule_predictions = rule_model.predict(X_test)

# Evaluate rule-based
rule_accuracy = accuracy_score(y_test, rule_predictions)

rule_precision = precision_score(
    y_test, rule_predictions, pos_label=1, zero_division=0
)

rule_recall = recall_score(
    y_test, rule_predictions, pos_label=1, zero_division=0
)

rule_f1 = f1_score(
    y_test, rule_predictions, pos_label=1, zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    y_test, rule_predictions, labels=[0, 1]
).ravel()

rule_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

print("\n===== RULE-BASED RESULTS =====")
print("Accuracy:", round(rule_accuracy, 4))
print("Precision:", round(rule_precision, 4))
print("Recall:", round(rule_recall, 4))
print("F1-score:", round(rule_f1, 4))
print("False Positive Rate:", round(rule_fpr, 4))