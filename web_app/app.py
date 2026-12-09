"""Streamlit app: diabetes risk prediction with a SHAP explanation, plus the regional results.

Run from the project folder (the one with data/, models/, results/ and figures/):
    pip install -r requirements.txt
    streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import shap
import streamlit as st

TARGET = 'diabetes'
SYMPTOM_FEATURES = ['age', 'gender', 'polyuria', 'polydipsia', 'sudden_weight_loss', 'weakness', 'polyphagia',
                    'genital_thrush', 'visual_blurring', 'itching', 'irritability', 'delayed_healing',
                    'partial_paresis', 'muscle_stiffness', 'alopecia', 'obesity']
CLINICAL_FEATURES = ['blood_pressure', 'bmi', 'glucose_level', 'family_history']
DATASETS = {
    'UCI Sylhet (real data)': {'key': 'uci', 'features': SYMPTOM_FEATURES},
    'Regional (synthetic data)': {'key': 'regional', 'features': SYMPTOM_FEATURES + CLINICAL_FEATURES},
}
LABELS = {
    'polyuria': 'Frequent urination (polyuria)', 'polydipsia': 'Excessive thirst (polydipsia)',
    'sudden_weight_loss': 'Sudden weight loss', 'weakness': 'Weakness', 'polyphagia': 'Excessive hunger (polyphagia)',
    'genital_thrush': 'Genital thrush', 'visual_blurring': 'Blurred vision', 'itching': 'Itching',
    'irritability': 'Irritability', 'delayed_healing': 'Slow wound healing', 'partial_paresis': 'Partial paresis',
    'muscle_stiffness': 'Muscle stiffness', 'alopecia': 'Hair loss (alopecia)', 'obesity': 'Obesity',
    'family_history': 'Family history of diabetes',
}

st.set_page_config(page_title='Diabetes risk explorer', layout='wide')


@st.cache_resource
def load(key):
    cv = pd.read_csv(f'results/03_cv_tuned_{key}.csv', index_col=0)
    scores = cv['balanced_accuracy'].str.split(' ± ').str[0].astype(float)
    best = scores.idxmax()
    pipe = joblib.load(f'models/{key}_{best}.joblib')
    df = pd.read_csv(f'data/clean_{key}.csv')
    split = pd.read_csv(f'data/{key}_split.csv', index_col='row')['split']
    return best, scores[best], pipe, df[split == 'train']


def explain(pipe, X_background, x):
    select, scaler, model = pipe.named_steps['select'], pipe.named_steps['scaler'], pipe.named_steps['model']
    names = x.columns[select.get_support()]
    to_model = lambda X: scaler.transform(select.transform(X))
    if hasattr(model, 'coef_'):
        explainer = shap.LinearExplainer(model, to_model(X_background.sample(200, random_state=42)))
    else:
        explainer = shap.TreeExplainer(model)
    ex = explainer(to_model(x))
    if ex.values.ndim == 3:
        ex = ex[:, :, 1]
    ex.feature_names = list(names)
    ex.data = x[names].values
    return ex[0]


st.sidebar.title('Diabetes risk explorer')
page = st.sidebar.radio('Page', ['Predict', 'Regional results'])
dataset_name = st.sidebar.selectbox('Model trained on', list(DATASETS))
cfg = DATASETS[dataset_name]
st.sidebar.caption('Thesis project, DIU CSE. For research and teaching only; not a medical diagnosis.')

if page == 'Predict':
    best, score, pipe, train = load(cfg['key'])
    st.title('Diabetes risk prediction')
    st.write(f'Model: **{best}** trained on {dataset_name}, cross-validated balanced accuracy **{score:.3f}**.')

    with st.form('patient'):
        c1, c2, c3 = st.columns(3)
        values = {'age': c1.number_input('Age (years)', 18, 100, 45),
                  'gender': 1 if c1.radio('Gender', ['Male', 'Female'], horizontal=True) == 'Male' else 0}
        if 'bmi' in cfg['features']:
            values['bmi'] = c1.number_input('BMI (kg/m²)', 10.0, 70.0, 25.0, step=0.1)
            values['glucose_level'] = c1.number_input('Glucose (mg/dL)', 40, 600, 110)
            values['blood_pressure'] = c1.number_input('Systolic blood pressure (mmHg)', 60, 250, 120)
        binary = [f for f in cfg['features'] if f in LABELS]
        for i, f in enumerate(binary):
            values[f] = int((c2 if i % 2 == 0 else c3).checkbox(LABELS[f]))
        submitted = st.form_submit_button('Predict')

    if submitted:
        x = pd.DataFrame([values])[cfg['features']]
        p = pipe.predict_proba(x)[0, 1]
        st.metric('Predicted probability of diabetes', f'{100 * p:.1f}%')
        if p >= 0.5:
            st.error('The model classifies this profile as **diabetic**.')
        else:
            st.success('The model classifies this profile as **non-diabetic**.')
        st.subheader('Why? (SHAP explanation)')
        st.caption('Red bars push the prediction towards diabetic, blue bars away from it.')
        fig = plt.figure()
        shap.plots.waterfall(explain(pipe, train[cfg['features']], x), max_display=10, show=False)
        st.pyplot(fig, clear_figure=True)

else:
    st.title('Regional results')
    st.warning('These results come from the regional dataset, which is synthetic. '
               'They show how the method works, not real regional causes of diabetes in Bangladesh.')
    for title, path in [('Top risk factor by division', 'results/04_top_factor_by_division.csv'),
                        ('Prevalence by division', 'results/02_prevalence_division.csv')]:
        if os.path.exists(path):
            st.subheader(title)
            st.dataframe(pd.read_csv(path, index_col=0), width='stretch')
    for caption, path in [('SHAP importance by division', 'figures/04_shap_by_division.png'),
                          ('District maps', 'figures/04_district_maps.png'),
                          ('Prevalence by district', 'figures/02_prevalence_district.png')]:
        if os.path.exists(path):
            st.subheader(caption)
            st.image(path, width='stretch')
