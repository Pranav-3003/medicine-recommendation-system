import streamlit as st
import pandas as pd
import numpy as np
import pickle
import ast

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Medicine Recommendation System", layout="wide", page_icon="🩺")

# Custom CSS for enhanced aesthetics
st.markdown("""
    <style>
    .main {
        background-color: #f7f9fc;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 20px;
        border-top: 4px solid #4a90e2;
    }
    h1 {
        color: #2c3e50;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .stButton>button {
        background-color: #4a90e2;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        padding: 10px 24px;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #357abd;
        transform: translateY(-2px);
    }
    .info-box {
        background: linear-gradient(135deg, #e0f2fe 0%, #bae6fd 100%);
        padding: 20px;
        border-radius: 10px;
        color: #0c4a6e;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATA & MODEL
# ==========================================
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('symptoms_dict.pkl', 'rb') as f:
        symptoms_dict = pickle.load(f)
    return model, symptoms_dict

@st.cache_data
def load_datasets():
    # Load all supplemental data
    description = pd.read_csv('dataset/description.csv')
    precautions = pd.read_csv('dataset/precautions_df.csv')
    medications = pd.read_csv('dataset/medications.csv')
    diets = pd.read_csv('dataset/diets.csv')
    workouts = pd.read_csv('dataset/workout_df.csv')
    return description, precautions, medications, diets, workouts

try:
    model, symptoms_dict = load_model()
    desc_df, prec_df, med_df, diet_df, workout_df = load_datasets()
except Exception as e:
    st.error(f"Error loading required files. Please ensure you run the installation and training tasks correctly. Error: {e}")
    st.stop()


# Helper function to get recommendations
def helper(dis):
    # Description
    desc = desc_df[desc_df['Disease'] == dis]['Description']
    desc = desc.values[0] if not desc.empty else "No description available."

    # Precautions
    prec = prec_df[prec_df['Disease'] == dis][['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']]
    if not prec.empty:
        precaution_list = [p for p in prec.values[0] if pd.notna(p)]
    else:
        precaution_list = ["No precautions provided."]

    # Medications
    med = med_df[med_df['Disease'] == dis]['Medication']
    if not med.empty:
        med_list = ast.literal_eval(med.values[0]) if isinstance(med.values[0], str) and med.values[0].startswith('[') else [med.values[0]]
    else:
        med_list = ["No medications available."]
        
    # Diets
    die = diet_df[diet_df['Disease'] == dis]['Diet']
    if not die.empty:
        diet_list = ast.literal_eval(die.values[0]) if isinstance(die.values[0], str) and die.values[0].startswith('[') else [die.values[0]]
    else:
        diet_list = ["No diets available."]

    # Workouts
    wrk = workout_df[workout_df['disease'] == dis]['workout']
    workout_list = wrk.tolist() if not wrk.empty else ["No workouts available."]
    
    return desc, precaution_list, med_list, diet_list, workout_list

def predict_disease(symptoms):
    # Initialize input vector with zeros
    input_vector = np.zeros(len(symptoms_dict))
    
    for symptom in symptoms:
        if symptom in symptoms_dict:
            input_vector[symptoms_dict[symptom]] = 1
            
    # Predict using the model
    prediction = model.predict([input_vector])[0]
    return prediction


# ==========================================
# USER INTERFACE
# ==========================================

st.title("🩺 Intelligent AI Medicine Recommendation System")
st.markdown("<p style='font-size: 1.2rem; color: #7f8c8d;'>Predict diseases based on your symptoms and get personalized medical recommendations including medications, precautions, diet, and workouts.</p>", unsafe_allow_html=True)

st.write("---")

col1, col2 = st.columns([1, 2])

with col1:
    st.image("https://plus.unsplash.com/premium_photo-1673953509975-576678fa6710?q=80&w=2070&auto=format&fit=crop", width="stretch", caption="Your Personal Health Assistant")
    st.markdown("""
    ### How it works:
    1. Select your symptoms from the dropdown.
    2. Click the Predict button.
    3. Review the AI's diagnosis and lifestyle recommendations.
    
    *Disclaimer: This is an AI tool and should not be substituted for professional medical advice.*
    """)

with col2:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.subheader("Select Symptoms")
    
    all_symptoms = [s.replace('_', ' ').capitalize() for s in symptoms_dict.keys()]
    
    selected_symptoms_raw = st.multiselect(
        "Start typing to search or select symptoms from the dropdown (select 2 to 5 symptoms for best results):",
        all_symptoms
    )
    
    # Map back to original dataset format
    selected_symptoms = [s.lower().replace(' ', '_') for s in selected_symptoms_raw]

    if st.button("Predict Disease & Get Recommendations"):
        if len(selected_symptoms) == 0:
            st.warning("Please select at least one symptom.")
        else:
            with st.spinner("Analyzing your symptoms using our ML Model..."):
                predicted_disease = predict_disease(selected_symptoms)
                desc, precautions, medications, diets, workouts = helper(predicted_disease)
                
            st.success("Analysis Complete!")
            
            st.markdown(f'<div class="info-box"><h2>🔬 Predicted Disease: <span style="color:#d35400;">{predicted_disease}</span></h2><p><b>About</b>: {desc}</p></div>', unsafe_allow_html=True)
            
            st.write("---")
            
            # Display results in columns
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.markdown("### 💊 Medications")
                for m in medications:
                    clean_m = m.replace('[', '').replace(']', '').replace("'", "")
                    st.markdown(f"- {clean_m}")
                    
                st.markdown("### 🛡️ Precautions")
                for p in precautions:
                    st.markdown(f"- {p}")
            
            with res_col2:
                st.markdown("### 🥗 Recommended Diet")
                for d in diets:
                    clean_d = d.replace('[', '').replace(']', '').replace("'", "")
                    st.markdown(f"- {clean_d}")
                    
                st.markdown("### 🏃‍♂️ Advised Workouts")
                for w in workouts:
                    st.markdown(f"- {w}")

    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("<br><hr><center>Built for assignment with Streamlit and Scikit-Learn | Student Project</center>", unsafe_allow_html=True)
