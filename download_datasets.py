import os
import urllib.request

base_url = "https://raw.githubusercontent.com/sohamvsonar/Disease-Prediction-and-Medical-Recommendation-System/main/dataset/"
files = [
    "Training.csv",
    "Symptom-severity.csv",
    "precautions_df.csv",
    "medications.csv",
    "description.csv",
    "diets.csv",
    "workout_df.csv"
]

dataset_dir = "dataset"
if not os.path.exists(dataset_dir):
    os.makedirs(dataset_dir)

for file in files:
    url = base_url + file
    out_path = os.path.join(dataset_dir, file)
    print(f"Downloading {file}...")
    try:
        urllib.request.urlretrieve(url, out_path)
        print(f"Successfully downloaded {file}")
    except Exception as e:
        print(f"Failed to download {file}: {e}")
