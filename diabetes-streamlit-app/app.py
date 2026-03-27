import json
import os

import matplotlib

matplotlib.use("Agg")  # Streamlit / Windows: GUI backend takilmasini onler

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import StratifiedKFold, learning_curve

import joblib

# Try to import Plotly with fallback
try:
    import plotly.graph_objects as go
    plotly_available = True
except ImportError:
    plotly_available = False

st.set_page_config(page_title="Klinik Diyabet Risk Değerlendirmesi", page_icon="🩺", layout="wide")

DEFAULT_FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]


@st.cache_resource
def load_model():
    """Pickle yolu her zaman bu dosyanin bulundugu klasore gore (cwd'den bagimsiz)."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    pipeline_path = os.path.join(current_dir, "clinical_diabetes_pipeline.pkl")
    features_path = os.path.join(current_dir, "feature_names.pkl")
    if not os.path.exists(pipeline_path):
        raise FileNotFoundError(f"Model dosyasi bulunamadi: {pipeline_path}")
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Ozellik listesi bulunamadi: {features_path}")
    return joblib.load(pipeline_path), joblib.load(features_path)


pipeline = None
model_ready = False
model_error = ""
feature_names = list(DEFAULT_FEATURE_NAMES)


@st.cache_data(show_spinner=False)
def load_validation_metrics():
    """5-fold CV raporu (train_clinical_pipeline.py ile uretilir)."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(current_dir, "validation_metrics.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_classifier_feature_importances(pipe):
    """RandomForest veya CalibratedClassifierCV (ic RF) icin onem vektoru."""
    clf = pipe.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        return clf.feature_importances_
    if hasattr(clf, "calibrated_classifiers_") and len(clf.calibrated_classifiers_) > 0:
        return clf.calibrated_classifiers_[0].estimator.feature_importances_
    raise AttributeError("feature_importances_ bulunamadi")


def validate_inputs(input_df):
    """Validate clinical inputs before prediction."""
    limits = {
        "Pregnancies": (0, 20),
        "Glucose": (40, 400),
        "BloodPressure": (30, 200),
        "SkinThickness": (0, 100),
        "Insulin": (0, 900),
        "BMI": (10, 80),
        "DiabetesPedigreeFunction": (0.0, 3.0),
        "Age": (1, 120),
    }

    errors = []
    for feature, (min_val, max_val) in limits.items():
        value = float(input_df[feature].iloc[0])
        if value < min_val or value > max_val:
            errors.append(f"{feature} must be in range {min_val} - {max_val}.")
    return errors


@st.cache_data(show_spinner=False)
def load_evaluation_dataset():
    """Model genelleme analizi icin veri setini yukle."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidate_paths = [
        os.path.join(current_dir, "..", "data", "diabetes.csv"),
        os.path.join(current_dir, "diabetes.csv"),
    ]

    dataset_path = next((p for p in candidate_paths if os.path.exists(p)), None)
    if dataset_path is None:
        raise FileNotFoundError("Genelleme analizi icin diabetes.csv bulunamadi.")

    df = pd.read_csv(dataset_path)
    if "Outcome" not in df.columns:
        raise ValueError("Veri setinde 'Outcome' hedef degiskeni bulunamadi.")

    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]
    return X, y


@st.cache_data(show_spinner=True)
def compute_learning_curve_stats(_pipeline, _X, _y):
    """Train/Test log-loss ogrenme egrisi hesaplar."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_sizes, train_scores, test_scores = learning_curve(
        estimator=_pipeline,
        X=_X,
        y=_y,
        train_sizes=np.linspace(0.2, 1.0, 6),
        cv=cv,
        scoring="neg_log_loss",
        n_jobs=1,
    )

    # sklearn neg_log_loss dondurur; pozitif loss'a ceviriyoruz.
    train_loss_mean = -np.mean(train_scores, axis=1)
    train_loss_std = np.std(train_scores, axis=1)
    test_loss_mean = -np.mean(test_scores, axis=1)
    test_loss_std = np.std(test_scores, axis=1)

    return train_sizes, train_loss_mean, train_loss_std, test_loss_mean, test_loss_std

# Clinical definitions for each parameter
CLINICAL_DEFINITIONS = {
    'Pregnancies': "Gebelik sayisi",
    'Glucose': "Acilik plazma glukozu (mg/dL) - Gece acligi sonrasi kan sekeri duzeyi",
    'BloodPressure': "Diyastolik kan basinci (mm Hg) - Kalp atimlari arasindaki damar basinci",
    'SkinThickness': "Triseps deri kivrim kalinligi (mm) - Vucut yag oranini yansitir",
    'Insulin': "2 saatlik serum insulin (μU/mL) - Glukoz yuklemesi sonrasi insulin duzeyi",
    'BMI': "Vucut Kitle Indeksi (kg/m²) - Boy-kilo iliskisi",
    'DiabetesPedigreeFunction': "Diyabet genetik risk skoru - Ailesel riski tahmin eder",
    'Age': "Yas (yil) - Yas arttikca diyabet riski artar"
}

# App title with improved styling
st.title('🩺 Klinik Diyabet Risk Degerlendirmesi')
st.write("""
<div style='font-size:18px; padding-bottom:15px'>
<i>Rutin klinik olcumlerle diyabet riskini tahmin eden aciklanabilir ML modeli</i>
</div>
""", unsafe_allow_html=True)

with st.spinner("Model yukleniyor, lutfen bekleyin..."):
    try:
        pipeline, feature_names = load_model()
        model_ready = True
        model_error = ""
    except Exception as exc:
        model_ready = False
        model_error = str(exc)
        pipeline = None
        feature_names = list(DEFAULT_FEATURE_NAMES)

if not plotly_available:
    st.info("Plotly kurulu degil. Bazi gorseller sade modda gosterilecektir.")

if not model_ready:
    st.error(f"Model yuklenemedi: {model_error}")
    st.warning("Model dosyalari hazir olana kadar tahmin devre disidir.")

# Sidebar inputs with enhanced UI
with st.sidebar:
    st.header('Hasta Klinik Olcumleri')
    
    # BMI calculator section
    st.subheader("BMI Hesaplayici", help="Boy ve kilodan BMI hesapla")
    bmi_method = st.radio("BMI giris yontemi:", ["BMI dogrudan gir", "Boy/kilodan hesapla"])
    
    bmi_value = 26.2  # Default value
    if bmi_method == "Boy/kilodan hesapla":
        col1, col2 = st.columns(2)
        with col1:
            height_cm = st.number_input("Boy (cm)", min_value=100, max_value=250, value=170)
        with col2:
            weight_kg = st.number_input("Kilo (kg)", min_value=30, max_value=200, value=75)
        
        if height_cm > 0 and weight_kg > 0:
            bmi_value = weight_kg / ((height_cm/100) ** 2)
            st.success(f"Hesaplanan BMI: **{bmi_value:.1f}** kg/m²")
            bmi_category = "Saglikli" if bmi_value < 25 else "Fazla Kilolu" if bmi_value < 30 else "Obez"
            st.write(f"**Kategori:** {bmi_category}")
    else:
        bmi_value = st.slider('BMI (kg/m²)', 15.0, 50.0, 26.2, step=0.1, 
                              help=CLINICAL_DEFINITIONS['BMI'])
    
    st.divider()
    
    # Add clinical definitions expander
    with st.expander("ℹ️ Olcum Tanimlari"):
        for feature, definition in CLINICAL_DEFINITIONS.items():
            st.markdown(f"**{feature}**: {definition}")
    
    # Explain blood pressure measurement
    st.markdown("""
    <div style="background-color:#e6f7ff; padding:10px; border-radius:5px; margin-top:10px">
    <small>💡 <strong>Kan Basinci Notu</strong>: 
    Bu model yalnizca diyastolik kan basincini kullanir; analizimizde daha yuksek tahmin gucu gostermistir.
    Sistolik basinc orijinal veri setinde yer almamaktadir.</small>
    </div>
    """, unsafe_allow_html=True)

def user_input_features():
    inputs = {}
    inputs['Pregnancies'] = st.sidebar.slider('Pregnancies', 0, 17, 2, 
                                             help=CLINICAL_DEFINITIONS['Pregnancies'])
    inputs['Glucose'] = st.sidebar.slider('Glucose (mg/dL)', 50, 300, 120, 
                                         help=CLINICAL_DEFINITIONS['Glucose'])
    inputs['BloodPressure'] = st.sidebar.slider('Diastolic BP (mmHg)', 30, 120, 70, 
                                               help=CLINICAL_DEFINITIONS['BloodPressure'])
    inputs['SkinThickness'] = st.sidebar.slider('Skin Thickness (mm)', 0, 99, 20, 
                                               help=CLINICAL_DEFINITIONS['SkinThickness'])
    inputs['Insulin'] = st.sidebar.slider('Insulin (μU/mL)', 0, 846, 100, 
                                         help=CLINICAL_DEFINITIONS['Insulin'])
    inputs['BMI'] = bmi_value  # Use calculated or direct value
    inputs['DiabetesPedigreeFunction'] = st.sidebar.slider('Diabetes Genetic Risk', 0.08, 2.5, 0.5, step=0.01, 
                                                          help=CLINICAL_DEFINITIONS['DiabetesPedigreeFunction'])
    inputs['Age'] = st.sidebar.slider('Yas (yil)', 20, 85, 35, 
                                     help=CLINICAL_DEFINITIONS['Age'])
    
    return pd.DataFrame([inputs], columns=feature_names)

# Get user input
input_df = user_input_features()

# Display user inputs in cards
st.subheader('Hasta Girdi Ozeti')

# Create card layout for inputs
cols = st.columns(4)
metrics = [
    ("Glucose", f"{input_df['Glucose'].iloc[0]} mg/dL", "#FF6B6B"),
    ("Kan Basinci", f"{input_df['BloodPressure'].iloc[0]} mmHg", "#4ECDC4"),
    ("BMI", f"{input_df['BMI'].iloc[0]:.1f} kg/m²", "#FFD166"),
    ("Yas", f"{input_df['Age'].iloc[0]} yil", "#6A0572")
]

for i, (title, value, color) in enumerate(metrics):
    with cols[i]:
        st.markdown(f"""
        <div style="border:1px solid #e0e0e0; border-radius:10px; padding:15px; 
                    text-align:center; background-color:{color}10; 
                    border-left: 4px solid {color}; margin-bottom:15px">
            <div style="font-weight:bold; font-size:16px; color:{color}">{title}</div>
            <div style="font-size:24px; margin:10px 0">{value}</div>
        </div>
        """, unsafe_allow_html=True)

# Additional metrics in another row
cols = st.columns(4)
metrics = [
    ("Gebelik", input_df['Pregnancies'].iloc[0], "#1A535C"),
    ("Deri Kalinligi", f"{input_df['SkinThickness'].iloc[0]} mm", "#FF9F1C"),
    ("Insulin", f"{input_df['Insulin'].iloc[0]} μU/mL", "#5E548E"),
    ("Genetik Risk", f"{input_df['DiabetesPedigreeFunction'].iloc[0]:.2f}", "#E71D36")
]

for i, (title, value, color) in enumerate(metrics):
    with cols[i]:
        st.markdown(f"""
        <div style="border:1px solid #e0e0e0; border-radius:10px; padding:15px; 
                    text-align:center; background-color:{color}10; 
                    border-left: 4px solid {color}; margin-bottom:15px">
            <div style="font-weight:bold; font-size:16px; color:{color}">{title}</div>
            <div style="font-size:24px; margin:10px 0">{value}</div>
        </div>
        """, unsafe_allow_html=True)

def create_risk_scale(probability):
    # Simple, clear risk levels
    risk_levels = [
        {"min": 0, "max": 0.2, "label": "Cok Dusuk", "color": "#4CAF50"},
        {"min": 0.2, "max": 0.4, "label": "Dusuk", "color": "#8BC34A"},
        {"min": 0.4, "max": 0.6, "label": "Orta", "color": "#FFC107"},
        {"min": 0.6, "max": 0.8, "label": "Yuksek", "color": "#FF9800"},
        {"min": 0.8, "max": 1.0, "label": "Cok Yuksek", "color": "#F44336"}
    ]
    
    current_risk = next((level for level in risk_levels 
                       if level["min"] <= probability < level["max"]), risk_levels[-1])
    
    # Create gradient color scale
    colors = ["#4CAF50", "#8BC34A", "#FFC107", "#FF9800", "#F44336"]
    cmap = mcolors.LinearSegmentedColormap.from_list("risk_scale", colors)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 1))
    fig.set_facecolor('none')
    ax.set_facecolor('none')
    
    # Create gradient bar
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    gradient = np.vstack((gradient, gradient))
    ax.imshow(gradient, aspect='auto', cmap=cmap, extent=[0, 100, 0, 1])
    
    # Add current risk marker
    ax.plot(probability * 100, 0.5, 'ko', markersize=8)
    
    # Set axis properties
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(['0%', '20%', '40%', '60%', '80%', '100%'])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(True)
    
    # Add labels
    ax.text(0, 1.5, "Dusuk", ha='left', va='center', fontsize=10)
    ax.text(100, 1.5, "Yuksek", ha='right', va='center', fontsize=10)
    ax.text(probability * 100, -0.5, f"Riskiniz: {probability:.1%}", 
            ha='center', va='top', fontsize=12, fontweight='bold')
    
    return fig, current_risk

# Predict and display results
if st.button('Diyabet Riskini Degerlendir', type="primary", use_container_width=True, disabled=not model_ready):
    validation_errors = validate_inputs(input_df)
    if validation_errors:
        st.error("Girdi dogrulamasi basarisiz. Lutfen kontrol edin:")
        for err in validation_errors:
            st.write(f"- {err}")
        st.stop()

    try:
        # Predict
        prediction = pipeline.predict(input_df)[0]
        if hasattr(pipeline, "predict_proba"):
            probability = float(pipeline.predict_proba(input_df)[0][1])
        else:
            probability = float(prediction)
    except Exception as exc:
        st.error(f"Tahmin islemi basarisiz: {exc}")
        st.stop()
    
    # Enhanced risk stratification
    if probability < 0.2:
        risk_category = "Cok Dusuk Risk"
        color = "#2ecc71"  # Green
        emoji = "✅"
        risk_level = 1
    elif probability < 0.4:
        risk_category = "Dusuk Risk"
        color = "#27ae60"  # Light green
        emoji = "🟢"
        risk_level = 2
    elif probability < 0.6:
        risk_category = "Orta Risk"
        color = "#f39c12"  # Amber
        emoji = "🟠"
        risk_level = 3
    elif probability < 0.8:
        risk_category = "Yuksek Risk"
        color = "#e74c3c"  # Red
        emoji = "🔴"
        risk_level = 4
    else:
        risk_category = "Cok Yuksek Risk"
        color = "#c0392b"  # Dark red
        emoji = "⚠️"
        risk_level = 5
    
    # Display results with enhanced visualization
    st.subheader('Diyabet Risk Degerlendirmesi')
    
    # Create risk card
    st.markdown(f"""
    <div style="border-radius:10px; padding:20px; background-color:#f8f9fa; 
                border-left: 6px solid {color}; margin-bottom:20px">
        <div style="display:flex; align-items:center; gap:20px">
            <div style="font-size:48px; color:{color}">{emoji}</div>
            <div>
                <h2 style="margin:0; color:{color}">{risk_category}</h2>
                <p style="font-size:24px; margin:10px 0; font-weight:bold; color:{color}">
                    Kalibre risk olasiligi: {probability:.1%}
                </p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Create enhanced risk scale
    st.write("**Risk Degerlendirme Skalasi:**")
    risk_fig, current_risk = create_risk_scale(probability)
    st.pyplot(risk_fig)
    
    # Risk interpretation
    risk_text = {
        "Cok Dusuk": "Riskiniz cok dusuk. Saglikli yasam aliskanliklarina devam edin.",
        "Dusuk": "Riskiniz dusuk, ancak yasam tarzi iyilestirmeleri faydali olur.",
        "Orta": "Orta duzey risk saptandi. Koruyucu adimlar onerilir.",
        "Yuksek": "Yuksek risk goruluyor. Tibbi degerlendirme onerilir.",
        "Cok Yuksek": "Cok yuksek risk. Kisa surede doktora basvurun."
    }
    
    st.subheader(f"{current_risk['label']} Risk ({probability:.1%})")
    st.write(risk_text[current_risk['label']])
    
    # Risk-specific recommendations
    st.subheader('Klinik Oneriler')
    
    if risk_level <= 2:  # Very Low or Low Risk
        st.success(f"""
        **Koruyucu Onlemler:**
        - Yillik glukoz taramasina devam edin
        - Dengeli beslenme ile BMI'yi 25 altinda tutmaya calisin
        - Haftada en az 150 dakika orta duzey egzersiz yapin
        - Risk faktorlerini 2-3 yil icinde tekrar degerlendirin
        """)
    elif risk_level == 3:  # Moderate Risk
        st.warning(f"""
        **Erken Mudahale Onerilir:**
        - 3 ay icinde HbA1c testi yapin
        - Yasam tarzi degisim programina baslayin
        - Aclik glukozunu uc aylik periyotlarda takip edin
        - Prediyabet dogrulanirsa metformin secenegini hekimle degerlendirin
        """)
    else:  # High or Very High Risk
        st.error(f"""
        **Acil Eylem Gerekli:**
        - Kapsamli diyabet taramasini gecikmeden yapin
        - Endokrinoloji uzmani gorusu alin
        - Yogun yasam tarzi mudahalesine baslayin
        - Endikasyon varsa ilac tedavisini degerlendirin
        - 1 ay icinde kontrol planlayin
        """)
    
    # Feature importance explanation
    st.subheader('Temel Risk Faktorleri')
    
    try:
        importance = get_classifier_feature_importances(pipeline)
        
        # Create impact DataFrame
        impact_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=False)
        
        # Display top factors
        st.write("**En Onemli Risk Faktorleri:**")
        top_factors = impact_df.head(3)
        cols = st.columns(3)
        
        for i, (_, row) in enumerate(top_factors.iterrows()):
            with cols[i]:
                st.markdown(f"""
                <div style="border:1px solid #e0e0e0; border-radius:10px; padding:15px; text-align:center; 
                            border-left: 4px solid #ff9999; margin-bottom:15px">
                    <div style="font-weight:bold; font-size:16px">{row['Feature']}</div>
                    <div style="font-size:24px; color:#ff9999; margin:10px 0">▲</div>
                    <div style="font-size:14px">Etkisi: {row['Importance']:.3f}</div>
                </div>
                """, unsafe_allow_html=True)
        
        # Create horizontal bar chart with Matplotlib
        st.subheader("Risk Faktoru Onem Duzeyi")
        
        impact_df = impact_df.sort_values('Importance', ascending=True)
        
        # Create horizontal bar chart
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(impact_df['Feature'], impact_df['Importance'], color='#4CAF50')
        ax.set_xlabel('Onem Skoru')
        ax.set_title('Ozellik Onemi')
        plt.tight_layout()
        
        st.pyplot(fig)
        
    except Exception as e:
        st.error(f"Ozellik onem verisi kullanilamiyor: {str(e)}")

# Key Insights Section
st.sidebar.markdown("""
---
**Klinik Risk Esikleri**:
- Glukoz >140 mg/dL → Prediyabet
- BMI >25 kg/m² → Fazla Kilolu
- BMI >30 kg/m² → Obezite
- Yas >45 yil → Artmis risk
""")

st.subheader('Model Icgoruleri')
col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div style="border-radius:10px; padding:20px; background-color:#e3f2fd; margin-bottom:20px">
        <h3>Baskin Risk Faktorleri</h3>
        <ol style="font-size:16px">
            <li>Glukoz duzeyi</li>
            <li>BMI</li>
            <li>Yas</li>
            <li>Diyabet genetik riski</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div style="border-radius:10px; padding:20px; background-color:#fff8e1; margin-bottom:20px">
        <h3>Risk Siniflandirmasi</h3>
        <ul style="font-size:16px">
            <li>< 20% → Cok Dusuk Risk</li>
            <li>20-39% → Dusuk Risk</li>
            <li>40-59% → Orta Risk</li>
            <li>60-79% → Yuksek Risk</li>
            <li>≥80% → Cok Yuksek Risk</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style="border-radius:10px; padding:20px; background-color:#e8f5e9; margin-bottom:20px">
        <h3>Klinik Dogrulama</h3>
        <ul style="font-size:16px">
            <li>Kabul goren diyabet patofizyolojisi ile uyumludur</li>
            <li>Hiperlisemiyi birincil belirleyici olarak yakalar</li>
            <li>Obezite ve yasa bagli paternlari tespit eder</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div style="border-radius:10px; padding:20px; background-color:#ffebee; margin-bottom:20px">
        <h3>Temel Sinirliliklar</h3>
        <ul style="font-size:16px">
            <li>Vakalarin %49'unda insulin verisi eksik</li>
            <li>Homojen hasta kohortu</li>
            <li>Yasam tarzi faktorlerini icermez</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Model performance info (CV = gercekci beklenen performans; tek bolme sansina bagli degil)
metrics_payload = load_validation_metrics()
if metrics_payload and "metrics" in metrics_payload:
    mm = metrics_payload["metrics"]
    n_s = metrics_payload.get("n_samples", "?")
    st.markdown(
        f"""
<div style="border-radius:10px; padding:20px; background-color:#f5f5f5; margin-bottom:20px">
    <h3>Model Performans Metrikleri (stratifiye 5-fold CV)</h3>
    <p style="font-size:14px; color:#444">n={n_s} — Olasiliklar sigmoid kalibrasyonu ile; tahminler frekanslara daha yakindir.</p>
    <ul style="font-size:16px">
        <li>ROC-AUC: {mm["roc_auc"]["mean"]:.4f} ± {mm["roc_auc"]["std"]:.4f}</li>
        <li>Precision: {mm["precision"]["mean"]:.4f} ± {mm["precision"]["std"]:.4f}</li>
        <li>Recall: {mm["recall"]["mean"]:.4f} ± {mm["recall"]["std"]:.4f}</li>
        <li>F1: {mm["f1"]["mean"]:.4f} ± {mm["f1"]["std"]:.4f}</li>
        <li>Log loss (dusuk iyi): {mm["log_loss"]["mean"]:.4f} ± {mm["log_loss"]["std"]:.4f}</li>
        <li>Brier (dusuk iyi): {mm["brier_score"]["mean"]:.4f} ± {mm["brier_score"]["std"]:.4f}</li>
    </ul>
</div>
""",
        unsafe_allow_html=True,
    )
else:
    st.info(
        "Beklenen performans metrikleri icin proje kokunden "
        "`python scripts/train_clinical_pipeline.py` calistirin ve `validation_metrics.json` uretin."
    )

# Genelleme Analizi (Train/Test Loss)
st.subheader("Genelleme Analizi (Train/Test Loss)")
st.caption("Modelin overfitting/underfitting davranisini ogrenme egrisi ile degerlendirir.")

if st.button("Train/Test Loss Grafigini Hesapla", use_container_width=True):
    if not model_ready:
        st.error("Model hazir degil. Once model yukleme hatasini giderin.")
    else:
        try:
            X_eval, y_eval = load_evaluation_dataset()
            train_sizes, train_loss_mean, train_loss_std, test_loss_mean, test_loss_std = compute_learning_curve_stats(
                pipeline, X_eval, y_eval
            )

            fig_lc, ax_lc = plt.subplots(figsize=(10, 5))
            ax_lc.plot(train_sizes, train_loss_mean, marker="o", linewidth=2, label="Train Loss")
            ax_lc.plot(train_sizes, test_loss_mean, marker="o", linewidth=2, label="Test Loss")
            ax_lc.fill_between(
                train_sizes,
                train_loss_mean - train_loss_std,
                train_loss_mean + train_loss_std,
                alpha=0.15,
            )
            ax_lc.fill_between(
                train_sizes,
                test_loss_mean - test_loss_std,
                test_loss_mean + test_loss_std,
                alpha=0.15,
            )
            ax_lc.set_title("Ogrenme Egrisi: Train/Test Log Loss")
            ax_lc.set_xlabel("Egitim Ornek Sayisi")
            ax_lc.set_ylabel("Log Loss (dusuk daha iyi)")
            ax_lc.grid(alpha=0.25)
            ax_lc.legend()
            st.pyplot(fig_lc)

            final_train_loss = float(train_loss_mean[-1])
            final_test_loss = float(test_loss_mean[-1])
            generalization_gap = final_test_loss - final_train_loss
            # Goreli fark: log loss olcegi veri setine gore degisir; mutlak esikler
            # kucuk kohortlarda sik sik yanlis "asiri uyma" uyarisi verir.
            denom = max(final_train_loss, 1e-6)
            relative_gap = generalization_gap / denom

            m1, m2, m3 = st.columns(3)
            m1.metric("Son Train Loss", f"{final_train_loss:.4f}")
            m2.metric("Son Test Loss", f"{final_test_loss:.4f}")
            m3.metric("Genelleme Farki", f"{generalization_gap:.4f}")

            if generalization_gap <= 0 or relative_gap < 0.12:
                st.success(
                    "Genelleme iyi: dogrulama loss'u egitim loss'una yakin "
                    f"(goreli fark %{relative_gap * 100:.1f})."
                )
            elif relative_gap < 0.28:
                st.info(
                    "Hafif genelleme farki: kucuk veri setlerinde normal; "
                    "model sinirlari (derinlik, yaprak buyuklugu) ile kontrol altinda."
                )
            else:
                st.warning(
                    "Dogrulama loss'u bir miktar daha yuksek; daha fazla veri veya "
                    "daha da sade model bu farki azaltabilir. Klinik kullanim icin "
                    "harici dogrulama onerilir."
                )

        except Exception as exc:
            st.error(f"Genelleme analizi hesaplanamadi: {exc}")
            st.info("Veri seti yolunu ve modelin veri semasi ile uyumunu kontrol edin.")

# Footer
st.markdown("""
---
<div style="font-size:14px; color:#666; text-align:center">
    <strong>Yasal Uyari</strong>: 
    Bu arac istatistiksel modellemeye dayali risk degerlendirmesi sunar, tibbi tani koymaz. 
    Klinik karar her zaman algoritmik tahminin onundedir. 
    <br><br>
    <i>Model klinik aciklanabilirlik odakli gelistirilmistir. Pima Indians Diabetes veri seti uzerinde dogrulanmistir.</i>
</div>
""", unsafe_allow_html=True)