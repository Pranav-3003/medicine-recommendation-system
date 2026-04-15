import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import ast
import os
import nbformat as nbf

# --- Step 1: Train the model and save it ---
df = pd.read_csv('dataset/Training.csv')

# Drop the 'Unnamed: 133' column if it exists
if 'Unnamed: 133' in df.columns:
    df.drop('Unnamed: 133', axis=1, inplace=True)

# Separate features and target
X = df.drop('prognosis', axis=1)
y = df['prognosis']

# Symptoms List
symptoms_dict = {symptom: index for index, symptom in enumerate(X.columns)}
with open('symptoms_dict.pkl', 'wb') as f:
    pickle.dump(symptoms_dict, f)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Model Training
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save Model
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
    
print("Model and symptoms dictionary saved successfully.")

# --- Step 2: Generate the Jupyter Notebook ---
nb = nbf.v4.new_notebook()

nb['cells'] = [
    nbf.v4.new_markdown_cell("# Medicine Recommendation System - Data Analysis and Modeling\nThis notebook demonstrates the preprocessing, training, and evaluation of the disease prediction model."),
    nbf.v4.new_code_cell("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.ensemble import RandomForestClassifier\nfrom sklearn.metrics import accuracy_score, classification_report, confusion_matrix"),
    nbf.v4.new_markdown_cell("## 1. Data Loading\nLoading the training data containing symptoms and associated diseases (prognosis)."),
    nbf.v4.new_code_cell("df = pd.read_csv('dataset/Training.csv')\nif 'Unnamed: 133' in df.columns:\n    df = df.drop('Unnamed: 133', axis=1)\ndf.head()"),
    nbf.v4.new_markdown_cell("## 2. Exploratory Data Analysis (EDA)"),
    nbf.v4.new_code_cell("print(f'Dataset Shape: {df.shape}')\nprint(f'Number of Unique Diseases: {df[\"prognosis\"].nunique()}')\nplt.figure(figsize=(10, 5))\ndf['prognosis'].value_counts().plot(kind='bar')\nplt.title('Distribution of Diseases')\nplt.xticks(rotation=90)\nplt.show()"),
    nbf.v4.new_markdown_cell("## 3. Data Preprocessing & Train-Test Split"),
    nbf.v4.new_code_cell("X = df.drop('prognosis', axis=1)\ny = df['prognosis']\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)\nprint(f'Training size: {X_train.shape}, Testing size: {X_test.shape}')"),
    nbf.v4.new_markdown_cell("## 4. Model Building (Random Forest)"),
    nbf.v4.new_code_cell("rf_clf = RandomForestClassifier(random_state=42)\nrf_clf.fit(X_train, y_train)\nprint('Model Trained successfully.')"),
    nbf.v4.new_markdown_cell("## 5. Evaluation and Results Analysis"),
    nbf.v4.new_code_cell("y_pred = rf_clf.predict(X_test)\nacc = accuracy_score(y_test, y_pred)\nprint(f'Accuracy of Random Forest: {acc*100:.2f}%')\nprint('\\nClassification Report:\\n', classification_report(y_test, y_pred))"),
    nbf.v4.new_code_cell("plt.figure(figsize=(12, 10))\ncm = confusion_matrix(y_test, y_pred)\nsns.heatmap(cm, annot=False, cmap='Blues')\nplt.title('Confusion Matrix Visualization')\nplt.xlabel('Predicted')\nplt.ylabel('Actual')\nplt.show()")
]

with open('Medicine_Recommendation_Analysis.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Jupyter Notebook generated successfully as 'Medicine_Recommendation_Analysis.ipynb'.")

