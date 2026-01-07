# ===============================
# 1. IMPORT LIBRARY
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ===============================
# 2. LOAD DATASET
# ===============================
data = pd.read_csv('student_data.csv')

print("Data Awal:")
print(data.head())


# ===============================
# 3. HANDLE MISSING VALUE
# ===============================
# Kolom numerik → isi mean
numerical_cols = data.select_dtypes(include=['int64', 'float64']).columns
for col in numerical_cols:
    data[col].fillna(data[col].mean(), inplace=True)

# Kolom kategorikal → isi modus
categorical_cols = data.select_dtypes(include=['object']).columns
for col in categorical_cols:
    data[col].fillna(data[col].mode()[0], inplace=True)


# ===============================
# 4. ENCODING DATA KATEGORIKAL
# ===============================
le = LabelEncoder()
for col in categorical_cols:
    data[col] = le.fit_transform(data[col])


# ===============================
# 5. MEMBUAT LABEL (TARGET)
# ===============================
# G3 >= 10 → LULUS (1)
# G3 < 10  → TIDAK LULUS (0)
data['Status_Lulus'] = data['G3'].apply(lambda x: 1 if x >= 10 else 0)


# ===============================
# 6. SPLIT FITUR & LABEL
# ===============================
X = data.drop(['G3', 'Status_Lulus'], axis=1)
y = data['Status_Lulus']


# ===============================
# 7. NORMALISASI DATA
# ===============================
scaler = StandardScaler()
X = scaler.fit_transform(X)


# ===============================
# 8. SPLIT DATA TRAIN & TEST
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ===============================
# 9. MEMBANGUN MODEL DECISION TREE
# ===============================
model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)


# ===============================
# 10. PREDIKSI
# ===============================
y_pred = model.predict(X_test)


# ===============================
# 11. EVALUASI MODEL
# ===============================
accuracy = accuracy_score(y_test, y_pred)
print("\nAkurasi Model:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)


# ===============================
# 12. VISUALISASI CONFUSION MATRIX
# ===============================
plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix")
plt.colorbar()
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()
