"""
Student Performance Prediction System
AlgoHub Machine Learning Internship - Week 2
"""

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

# ==========================================
# 2. LOAD MODEL
# ==========================================
@st.cache_resource
def load_model():
    # Loading the pipeline we saved earlier
    return joblib.load('models/random_forest.pkl')

pipeline = load_model()

# ==========================================
# 3. HEADER
# ==========================================
st.title("🎓 Student Performance Prediction System")
st.markdown("""
Enter a student's academic and demographic profile to predict their outcome (**Pass/Graduate** vs. **Fail/Dropout**).
""")
st.divider()

# ==========================================
# 4. USER INPUT UI
# ==========================================
col1, col2 = st.columns(2)

with col1:
    st.subheader("📚 Academic Performance")
    sem1_approved = st.number_input("Semester 1: Units Approved", min_value=0, max_value=20, value=5)
    sem1_grade = st.number_input("Semester 1: Grade Average", min_value=0.0, max_value=20.0, value=12.0, step=0.5)
    sem2_approved = st.number_input("Semester 2: Units Approved", min_value=0, max_value=20, value=5)
    sem2_grade = st.number_input("Semester 2: Grade Average", min_value=0.0, max_value=20.0, value=12.0, step=0.5)

with col2:
    st.subheader("👤 Demographics & Finance")
    admission_grade = st.number_input("Admission Grade", min_value=95.0, max_value=200.0, value=120.0, step=1.0)
    age = st.number_input("Age at Enrollment", min_value=15, max_value=80, value=19)
    tuition_up_to_date = st.radio("Tuition Fees Up to Date?", ['Yes', 'No'], horizontal=True)
    scholarship = st.radio("Scholarship Holder?", ['Yes', 'No'], horizontal=True)

st.divider()

# ==========================================
# 5. PREDICTION & VISUALIZATION LOGIC
# ==========================================
if st.button("Predict Outcome 🚀", use_container_width=True):
    
    # 1. Format inputs for the model
    input_df = pd.DataFrame({
        'Curricular units 2nd sem (approved)': [sem2_approved],
        'Curricular units 2nd sem (grade)': [sem2_grade],
        'Curricular units 1st sem (approved)': [sem1_approved],
        'Curricular units 1st sem (grade)': [sem1_grade],
        'Tuition fees up to date': [1 if tuition_up_to_date == 'Yes' else 0],
        'Scholarship holder': [1 if scholarship == 'Yes' else 0],
        'Age at enrollment': [age],
        'Admission grade': [admission_grade]
    })

    # 2. Run prediction
    prediction = pipeline.predict(input_df)[0]
    probabilities = pipeline.predict_proba(input_df)[0]

    # 3. Display Results & Graph Side-by-Side
    res_col1, res_col2 = st.columns([1, 1.5])

    with res_col1:
        st.subheader("Prediction Result")
        if prediction == 1:
            st.success("🎉 **PASS (Graduate)**")
            st.write(f"**Confidence:** {probabilities[1]*100:.1f}%")
        else:
            st.error("⚠️ **FAIL (Dropout)**")
            st.write(f"**Confidence:** {probabilities[0]*100:.1f}%")

    with res_col2:
        st.subheader("📊 Feature Importance")
        st.write("Which factors drive this model's decision-making?")
        
        # Extract the Random Forest model from inside the Pipeline
        rf_model = pipeline.named_steps['model']
        importances = rf_model.feature_importances_
        features = input_df.columns
        
        # Create a sorted dataframe for plotting
        fi_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values(by='Importance', ascending=True)

        # Generate a clean, modern Matplotlib horizontal bar chart
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(fi_df['Feature'], fi_df['Importance'], color='#4CAF50')
        ax.set_xlabel('Relative Importance Score')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        
        # Render in Streamlit
        st.pyplot(fig)