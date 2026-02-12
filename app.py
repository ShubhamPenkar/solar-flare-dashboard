import streamlit as st
import numpy as np
import joblib

# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="Solar Flare Risk Analytics Dashboard",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load("logistic_model.pkl")

model = load_model()

# Feature names with full forms
feature_info = [
    ("TOTUSJH", "Total Unsigned Current Helicity"),
    ("ABSNJZH", "Absolute Net Current Helicity"),
    ("R_VALUE", "Gradient-weighted Neutral Line Length"),
    ("SAVNCPP", "Sum of Absolute Net Current per Polarity"),
    ("TOTUSJZ", "Total Unsigned Vertical Current"),
    ("TOTPOT", "Total Magnetic Free Energy Proxy"),
    ("TOTBSQ", "Total Magnetic Field Strength Squared"),
    ("USFLUX", "Total Unsigned Magnetic Flux")
]

feature_names = [f[0] for f in feature_info]
coefficients = model.coef_[0]

# ---------------- STYLING ----------------
st.markdown("""
<style>
.section-box {
    padding: 18px;
    border-radius: 10px;
    background-color: #1c1f26;
    margin-bottom: 18px;
}
.big-title {
    font-size: 36px;
    font-weight: 700;
}
.subtle {
    color: #9aa0a6;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">☀️ Solar Flare Risk Analytics Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="subtle">Physics-informed Logistic Regression Model using SHARP Magnetic Parameters</div>', unsafe_allow_html=True)
st.divider()

# ---------------- SESSION STATE ----------------
if "slider_values" not in st.session_state:
    st.session_state.slider_values = [0.5] * 8

# ---------------- PRESET SCENARIOS ----------------
preset = st.selectbox(
    "Select Scenario Preset",
    ["Custom", "Low Activity Region", "Moderate Active Region", "Extreme Active Region"]
)

def preset_values(choice):
    if choice == "Low Activity Region":
        return [0.2] * 8
    elif choice == "Moderate Active Region":
        return [0.5] * 8
    elif choice == "Extreme Active Region":
        return [0.9] * 8
    else:
        return st.session_state.slider_values

if preset != "Custom":
    st.session_state.slider_values = preset_values(preset)

# ---------------- LAYOUT ----------------
left, right = st.columns([2, 1])

with left:

    # 🔥 ENERGY SECTION
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("🔥 Magnetic Energy Factors")

    TOTPOT = st.slider("TOTPOT — Total Magnetic Free Energy Proxy",
                       0.0, 1.0, st.session_state.slider_values[5])

    TOTBSQ = st.slider("TOTBSQ — Total Magnetic Field Strength Squared",
                       0.0, 1.0, st.session_state.slider_values[6])

    USFLUX = st.slider("USFLUX — Total Unsigned Magnetic Flux",
                       0.0, 1.0, st.session_state.slider_values[7])

    st.markdown('</div>', unsafe_allow_html=True)

    # ⚡ TWIST SECTION
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("⚡ Magnetic Twist / Helicity")

    TOTUSJH = st.slider("TOTUSJH — Total Unsigned Current Helicity",
                        0.0, 1.0, st.session_state.slider_values[0])

    ABSNJZH = st.slider("ABSNJZH — Absolute Net Current Helicity",
                        0.0, 1.0, st.session_state.slider_values[1])

    st.markdown('</div>', unsafe_allow_html=True)

    # 🌪 COMPLEXITY SECTION
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("🌪 Current & Magnetic Complexity")

    R_VALUE = st.slider("R_VALUE — Gradient-weighted Neutral Line Length",
                        0.0, 1.0, st.session_state.slider_values[2])

    SAVNCPP = st.slider("SAVNCPP — Sum of Absolute Net Current per Polarity",
                        0.0, 1.0, st.session_state.slider_values[3])

    TOTUSJZ = st.slider("TOTUSJZ — Total Unsigned Vertical Current",
                        0.0, 1.0, st.session_state.slider_values[4])

    st.markdown('</div>', unsafe_allow_html=True)

    # Update session values in correct order
    st.session_state.slider_values = [
        TOTUSJH, ABSNJZH, R_VALUE, SAVNCPP,
        TOTUSJZ, TOTPOT, TOTBSQ, USFLUX
    ]

    if st.button("Reset Sliders"):
        st.session_state.slider_values = [0.5] * 8
        st.rerun()

# ---------------- PREDICTION ----------------
input_data = np.array([st.session_state.slider_values])
probability = model.predict_proba(input_data)[0][1]
contributions = coefficients * input_data[0]

# ---------------- RIGHT PANEL ----------------
with right:

    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("📊 Flare Risk")

    st.metric("Probability", f"{probability:.3f}")
    st.progress(float(probability))

    if probability > 0.75:
        st.error("⚠️ HIGH RISK")
    elif probability > 0.4:
        st.warning("⚡ MODERATE RISK")
    else:
        st.success("✅ LOW RISK")

    st.markdown('</div>', unsafe_allow_html=True)

    # Coefficients
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("Model Coefficients")

    for (abbr, full), coef in zip(feature_info, coefficients):
        st.write(f"{abbr} ({full}): {coef:.4f}")

    st.markdown('</div>', unsafe_allow_html=True)

    # Contributions
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("Real-Time Feature Contribution")

    for (abbr, full), contrib in zip(feature_info, contributions):
        st.write(f"{abbr}: {contrib:.4f}")

    st.markdown('</div>', unsafe_allow_html=True)

st.divider()

# ---------------- DATASET INFO ----------------
st.markdown("""
## 📂 Dataset Used

The dataset used in this project was the **SWAN-SF dataset**, a fully preprocessed 
multivariate time series dataset developed for **binary solar flare prediction**.

It consists of photospheric magnetic field parameters extracted from solar active regions 
and organized into five structured partitions for robust training and testing.

### 🔍 Key Characteristics

- **24 Magnetic Field Parameters per timestep**
- **60 Time Steps per Active Region**
- **Binary Classification Target:** Flare vs No Flare
- **3D Data Format:** (samples × timestamps × attributes)

### 🛠 Advanced Preprocessing Pipeline

- FPCKNN Imputation for missing values  
- Removal of Class C flare samples to reduce class overlap  
- TimeGAN for synthetic minority augmentation  
- Tomek Links + Random Under Sampling for class balancing  
- LSBZM Normalization for feature scaling  

### 🤖 Model Configuration

- **Model Used:** Logistic Regression  
- **Features Selected:** Top 8 Physically Relevant Magnetic Parameters  
- **Evaluation Metric:** True Skill Statistic (TSS) & ROC-AUC  
- **Test ROC-AUC:** 0.964 (Official Test Partition Evaluation)
""")
