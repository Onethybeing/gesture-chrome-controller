import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib
import sys

DATA_FILE = 'gestures.csv'
MODEL_FILE = 'gesture_model.joblib'

print('Starting training runner')
try:
    data = pd.read_csv(DATA_FILE)
except Exception as e:
    print('Error loading data:', e)
    sys.exit(1)

if data.empty:
    print('Data is empty')
    sys.exit(1)

print(f'Loaded {len(data)} samples')
print('Label counts:')
print(data['label'].value_counts())

X = data.drop('label', axis=1)
y = data['label']

print('Splitting data...')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f'Train size: {len(X_train)}, Test size: {len(X_test)}')

print('Training k-NN model...')
model = KNeighborsClassifier(n_neighbors=5, weights='distance')
model.fit(X_train, y_train)
print('Model trained')

print('Evaluating...')
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f'Model Accuracy on Test Data: {acc * 100:.2f}%')

print(f'Saving model to {MODEL_FILE}...')
joblib.dump(model, MODEL_FILE)
print('Model saved')
