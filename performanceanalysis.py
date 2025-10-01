import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load the model
with open('model.p', 'rb') as f:
    model_dict = pickle.load(f)
model = model_dict['model']

# Load dataset
with open('data.pickle', 'rb') as f:
    data_dict = pickle.load(f)

data = np.array(data_dict['data'], dtype=object)  # Allow variable-length sequences

labels = np.array(data_dict['labels'])  # Labels

# Fix inconsistent data shape using padding/truncation
max_features = max(len(d) for d in data)  # Find max sequence length

# Ensure all data samples have the same length
num_features = model.n_features_in_  # Get expected feature count

fixed_data = np.array([
    np.pad(d, (0, num_features - len(d)), mode='constant') if len(d) < num_features else d[:num_features]
    for d in data
])

# Train/test split
x_train, x_test, y_train, y_test = train_test_split(fixed_data, labels, test_size=0.2, stratify=labels, random_state=42)

print(f"✅ Model expects {model.n_features_in_} features.")
print(f"✅ x_test shape: {x_test.shape}")


# Make predictions
y_pred = model.predict(x_test)

# Evaluate performance
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
print(type(data_dict['data']), len(data_dict['data']))
print([len(row) if isinstance(row, (list, np.ndarray)) else "Not a list" for row in data_dict['data'][:5]])


# Print results
print(f"✅ Accuracy: {accuracy * 100:.2f}%")
print(f"✅ Precision: {precision * 100:.2f}%")
print(f"✅ Recall: {recall * 100:.2f}%")
print(f"✅ F1 Score: {f1 * 100:.2f}%")
