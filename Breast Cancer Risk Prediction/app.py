import streamlit as st
import pandas as pd
import joblib
import numpy as np

# -------------------------------
# Load saved artifacts
# -------------------------------
encoder = joblib.load("ohe_encoder.joblib")
scaler = joblib.load("scaler.joblib")
model = joblib.load("best_model.joblib")

st.title("Breast Cancer Prediction App")

st.write("Enter patient details below:")

# -------------------------------
# NUMERICAL INPUTS
# -------------------------------
age = st.slider("Age at Diagnosis", 0, 100, step=1)
grade = st.slider("Neoplasm Histologic Grade", 0, 3, step=1)
lymph_nodes = st.slider("Lymph nodes examined positive", 0, 45, step=1)
mutation = st.slider("Mutation Count", 1, 12, step=1)

npi = st.text_input("Nottingham prognostic index")
tumor_size = st.slider("Tumor Size", 1.0, 50.0, step=0.01)
tumor_stage = st.slider("Tumor Stage", 0, 4, step=1)

# Convert NPI safely
try:
    npi = float(npi)
except:
    npi = 0.0

# -------------------------------
# CATEGORICAL INPUTS
# -------------------------------
surgery = st.radio("Type of Breast Surgery", ["Mastectomy", "Breast Conserving"])

cancer_type = st.radio("Cancer Type Detailed", [
    "Breast", "Breast Angiosarcoma", "Breast Invasive Ductal Carcinoma",
    "Breast Invasive Lobular Carcinoma",
    "Breast Invasive Mixed Mucinous Carcinoma",
    "Breast Mixed Ductal and Lobular Carcinoma",
    "Invasive Breast Carcinoma", "Metaplastic Breast Cancer"
])

cellularity = st.radio("Cellularity", ["High", "Low", "Moderate"])

chemotherapy = st.radio("Chemotherapy", ["Yes", "No"])

pam50 = st.radio("Pam50 + Claudin-low subtype", [
    "Basal", "claudin-low", "Her2", "LumA", "LumB", "NC", "Normal"
])

er_ihc = st.radio("ER status measured by IHC", ["Positve", "Negative"])
er_status = st.radio("ER Status", ["Positive", "Negative"])

her2_snp6 = st.radio("HER2 status measured by SNP6", ["Gain", "Loss", "Neutral", "Undef"])
her2_status = st.radio("HER2 Status", ["Negative", "Positive"])

tumor_subtype = st.radio("Tumor Other Histologic Subtype", [
    "Ductal/NST", "Lobular", "Medullary", "Metaplastic",
    "Mixed", "Mucinous", "Other", "Tubular/ cribriform"
])

hormone = st.radio("Hormone Therapy", ["No", "Yes"])
menopause = st.radio("Inferred Menopausal State", ["Post", "Pre"])

cluster = st.radio("Integrative Cluster", [
    "1","2","3","4","5","6","7","8","9","10","4ER-","4ER+"
])

oncotree = st.radio("Oncotree Code", ["BRCA", "BREAST", "IDC", "ILC", "IMMC", "MBC", "MDLC", "PBS"])

pr_status = st.radio("PR Status", ["Negative", "Positive"])
radio = st.radio("Radio Therapy", ["No", "Yes"])

gene = st.radio("3-Gene classifier subtype", [
    "ER-/HER2-", "ER+/HER2- High Prolif",
    "ER+/HER2- Low Prolif", "HER2+"
])

# -------------------------------
# CREATE DATAFRAME
# -------------------------------
input_data = pd.DataFrame([{
    'Age at Diagnosis': age,
    'Neoplasm Histologic Grade': grade,
    'Lymph nodes examined positive': lymph_nodes,
    'Mutation Count': mutation,
    'Nottingham prognostic index': npi,
    'Tumor Size': tumor_size,
    'Tumor Stage': tumor_stage,

    'Type of Breast Surgery': surgery,
    'Cancer Type Detailed': cancer_type,
    'Cellularity': cellularity,
    'Chemotherapy': chemotherapy,
    'Pam50 + Claudin-low subtype': pam50,
    'ER status measured by IHC': er_ihc,
    'ER Status': er_status,
    'HER2 status measured by SNP6': her2_snp6,
    'HER2 Status': her2_status,
    'Tumor Other Histologic Subtype': tumor_subtype,
    'Hormone Therapy': hormone,
    'Inferred Menopausal State': menopause,
    'Integrative Cluster': cluster,
    'Oncotree Code': oncotree,
    'PR Status': pr_status,
    'Radio Therapy': radio,
    '3-Gene classifier subtype': gene
}])

# -------------------------------
# PROCESS DATA
# -------------------------------
num_cols = [
    'Age at Diagnosis', 'Neoplasm Histologic Grade',
    'Lymph nodes examined positive', 'Mutation Count',
    'Nottingham prognostic index', 'Tumor Size', 'Tumor Stage'
]

cat_cols = [
    'Type of Breast Surgery', 'Cancer Type Detailed', 'Cellularity',
    'Chemotherapy', 'Pam50 + Claudin-low subtype',
    'ER status measured by IHC', 'ER Status',
    'HER2 status measured by SNP6', 'HER2 Status',
    'Tumor Other Histologic Subtype', 'Hormone Therapy',
    'Inferred Menopausal State', 'Integrative Cluster',
    'Oncotree Code', 'PR Status', 'Radio Therapy',
    '3-Gene classifier subtype'
]

# Scale numerical
scaled_num = scaler.transform(input_data[num_cols])

# Encode categorical
encoded_cat = encoder.transform(input_data[cat_cols])

# Combine
final_input = np.hstack((scaled_num, encoded_cat))

# -------------------------------
# PREDICTION
# -------------------------------
if st.button("Predict"):
    prediction = model.predict(final_input)

    if prediction[0] == 1:
        st.success("High Risk / Positive Case")
    else:
        st.success("Low Risk / Negative Case")