import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib

# Load Data
df = pd.read_csv('survey lung cancer.csv')

print("Original Data Loaded:", df.shape)

# Data Cleaning
df = df.drop_duplicates()

df = df.fillna(df.median(numeric_only=True))
df = df.fillna(df.mode().iloc[0])

print("After Cleaning:", df.shape)

# Pre-processing
for c in df.select_dtypes(include=['object', 'string']):
    df[c] = LabelEncoder().fit_transform(df[c])

print("After Encoding:")
print(df.head())

# Feature Selection
corr = df.corr()['LUNG_CANCER'].abs()

features = corr[corr > 0.1].index.drop('LUNG_CANCER')

print("co-relations:\n", corr)
print("\nSelected Features:", list(features))

# Split Data
x = df[features]
y = df['LUNG_CANCER']

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# Train SVM
model = SVC(
    kernel='linear'
)

model.fit(x_train, y_train)

# Predict
y_pred = model.predict(x_test)

# Accuracy
print(
    "Accuracy: {:.2f}%".format(
        accuracy_score(y_test, y_pred) * 100
    )
)

# Save Model
joblib.dump(
    model,
    'lung_cancer_svm.pkl'
)

print(
    "lung_cancer_svm.pkl file created successfully!"
)