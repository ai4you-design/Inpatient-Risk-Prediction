# -*- coding: utf-8 -*-
"""
住院风险预测 - 回顾性预测（支持中英文切换）
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle

# ======================== 语言字典（免责声明改为纯文本，去除 Markdown 符号） ========================
LANG = {
    'en': {
        'title': '🏥 Inpatient Risk Prediction (Retrospective)',
        'subtitle': 'Use raw data from 2018 (r4) and 2020 (r5) to predict hospitalization risk from 2018 to 2020.',
        'fill_all': 'Please fill in all fields (no missing values).',
        'r4_vars': '📋 2018 (r4) Variables',
        'multiclass': '📋 Multinomial Variable (r4)',
        'iadl_section': '🔄 IADL Annual Change Rate (requires r4 and r5 IADL scores)',
        'predict': '🔮 Predict',
        'processing': 'Preprocessing...',
        'prediction': '📊 Prediction Results',
        'probability': 'Predicted Probability',
        'class': 'Predicted Class',
        'high_risk': 'High Risk',
        'low_risk': 'Low Risk',
        'threshold_note': '* Threshold = {:.4f}, probability ≥ threshold is classified as positive.',
        'view_features': 'View Preprocessed Input Features',
        # 纯文本，不带 ** 或换行符（用 <br> 代替换行，在显示时处理）
        'disclaimer_text': (
            "DISCLAIMER: This tool is for academic research and demonstration purposes only. "
            "It is not a medical device, has not been approved by any regulatory authority, "
            "and must not be used for actual clinical diagnosis or treatment decisions. "
            "All medical decisions should be made by licensed healthcare professionals."
        ),
        'label_doctorm': 'Outpatient visit (0/1)',
        'label_med': 'Chronic medication (0/1)',
        'label_doctimm': 'Outpatient visits (past month)',
        'label_agey': 'Age (years)',
        'label_dep': 'Depression score (0-30)',
        'label_mobilsev': 'Mobility difficulty (0-14)',
        'label_cogm': 'Cognitive function (0-21)',
        'label_child': 'Number of living children',
        'label_fcamt': 'Financial support from children (yuan)',
        'label_shlta': 'Self-rated health (1-5)',
        'label_chro': 'Number of chronic diseases (0-13)',
        'label_slpl': 'Sleep duration (hours)',
        'label_visl': 'Distance vision (1-5)',
        'label_atotfa': 'Non-housing financial assets (yuan)',
        'label_lbrf': 'Labor force status (lbrf_c)',
        'label_r4iadl': 'r4iadl (2018 IADL, 0-5)',
        'label_r5iadl': 'r5iadl (2020 IADL, 0-5)',
        'lbrf_options': {
            1: 'Working', 2: 'Retired', 3: 'Homemaker', 4: 'Student',
            5: 'Unemployed', 6: 'Disabled', 7: 'Other', 8: 'N/A'
        },
        'risk_levels': {
            'low': '🟢 Low Risk',
            'medium': '🟡 Medium Risk',
            'high': '🔴 High Risk'
        },
        'yes_no': {0: 'No', 1: 'Yes'},
        'select_language': 'Language / 语言',
        'english': 'English',
        'chinese': '中文',
    },
    'zh': {
        'title': '🏥 住院风险预测（回顾性）',
        'subtitle': '使用 2018 年（r4）和 2020 年（r5）的原始数据，预测 2018→2020 年间的住院风险。',
        'fill_all': '请完整填写所有字段（不允许缺失）。',
        'r4_vars': '📋 2018 年（r4）变量值',
        'multiclass': '📋 多分类变量（r4 波次）',
        'iadl_section': '🔄 IADL 年均变化率（需 r4 和 r5 的 IADL 评分）',
        'predict': '🔮 预测',
        'processing': '预处理中...',
        'prediction': '📊 预测结果',
        'probability': '预测概率',
        'class': '预测分类',
        'high_risk': '高风险',
        'low_risk': '低风险',
        'threshold_note': '* 阈值 = {:.4f}，概率 ≥ 阈值即判定为阳性。',
        'view_features': '查看模型输入特征（预处理后）',
        'disclaimer_text': (
            "免责声明：本工具仅供学术研究和演示用途。"
            "它不是医疗设备，未经任何监管机构批准，不得用于实际临床诊断或治疗决策。"
            "所有医疗决策均应由执业医师做出。"
        ),
        'label_doctorm': '门诊就医 (0/1)',
        'label_med': '慢性病服药 (0/1)',
        'label_doctimm': '门诊就诊次数 (近1月)',
        'label_agey': '年龄 (岁)',
        'label_dep': '抑郁评分 (0-30)',
        'label_mobilsev': '活动困难评分 (0-14)',
        'label_cogm': '认知功能 (0-21)',
        'label_child': '在世子女数',
        'label_fcamt': '子女经济援助 (元)',
        'label_shlta': '自评健康 (1-5)',
        'label_chro': '慢性病数量 (0-13)',
        'label_slpl': '睡眠时长 (小时)',
        'label_visl': '远视力 (1-5)',
        'label_atotfa': '非住房金融资产 (元)',
        'label_lbrf': '劳动力状态 (lbrf_c)',
        'label_r4iadl': 'r4iadl (2018年 IADL, 0-5)',
        'label_r5iadl': 'r5iadl (2020年 IADL, 0-5)',
        'lbrf_options': {
            1: '工作中', 2: '退休', 3: '家务', 4: '学生',
            5: '失业', 6: '丧失劳动能力', 7: '其他', 8: '不适用'
        },
        'risk_levels': {
            'low': '🟢 低风险',
            'medium': '🟡 中风险',
            'high': '🔴 高风险'
        },
        'yes_no': {0: '否', 1: '是'},
        'select_language': '语言 / Language',
        'english': 'English',
        'chinese': '中文',
    }
}

# ======================== 加载管道和模型 ========================
@st.cache_resource
def load_artifacts():
    pipeline_path = r"./saved_models/pipeline_full.pkl"
    model_path = r"./saved_models/CAT_calibrated.joblib"
    try:
        with open("./saved_models/metadata.pkl", "rb") as f:
            meta = pickle.load(f)
            threshold = meta['thresholds']['CAT']
    except:
        threshold = 0.5
    pipeline = joblib.load(pipeline_path)
    model = joblib.load(model_path)
    return pipeline, model, threshold

pipeline, model, threshold = load_artifacts()

# 提取管道组件
binary_encoder = pipeline['binary_encoder']
ohe = pipeline['ohe']
scaler = pipeline['scaler']
selected_features = pipeline['selected_features']
valid_binary = pipeline['valid_binary']
valid_multiclass = pipeline['valid_multiclass']
valid_continuous = pipeline['valid_continuous']
ohe_feature_names = pipeline['ohe_feature_names']

# ======================== 语言切换 ========================
st.set_page_config(page_title="Inpatient Risk Prediction", layout="wide")

lang_choice = st.sidebar.selectbox(
    LANG['en']['select_language'],
    options=['English', '中文'],
    index=0
)
lang = 'en' if lang_choice == 'English' else 'zh'
text = LANG[lang]

# ======================== 页面标题 ========================
st.title(text['title'])
st.markdown(f"{text['subtitle']}\n\n{text['fill_all']}")

# ======================== 变量输入配置 ========================
VAR_CONFIG = {
    'doctorm': {'type': 'radio', 'options': [0, 1], 'format': lambda x: text['yes_no'][x]},
    'med':     {'type': 'radio', 'options': [0, 1], 'format': lambda x: text['yes_no'][x]},
    'doctimm':  {'type': 'slider', 'min': 0, 'max': 20, 'step': 1, 'value': 0},
    'agey':     {'type': 'slider', 'min': 18, 'max': 100, 'step': 1, 'value': 60},
    'dep':      {'type': 'slider', 'min': 0, 'max': 30, 'step': 1, 'value': 5},
    'mobilsev': {'type': 'slider', 'min': 0, 'max': 14, 'step': 1, 'value': 0},
    'cogm':     {'type': 'slider', 'min': 0, 'max': 21, 'step': 1, 'value': 12},
    'child':    {'type': 'slider', 'min': 0, 'max': 10, 'step': 1, 'value': 2},
    'fcamt':    {'type': 'number', 'min': 0, 'step': 100, 'value': 0},
    'shlta':    {'type': 'slider', 'min': 1, 'max': 5, 'step': 1, 'value': 3},
    'chro':     {'type': 'slider', 'min': 0, 'max': 13, 'step': 1, 'value': 1},
    'slpl':     {'type': 'slider', 'min': 0.0, 'max': 24.0, 'step': 0.5, 'value': 7.0},
    'visl':     {'type': 'slider', 'min': 1, 'max': 5, 'step': 1, 'value': 3},
    'atotfa':   {'type': 'number', 'min': 0, 'step': 1000, 'value': 50000},
}

def get_label(var):
    label_map = {
        'doctorm': 'label_doctorm', 'med': 'label_med', 'doctimm': 'label_doctimm',
        'agey': 'label_agey', 'dep': 'label_dep', 'mobilsev': 'label_mobilsev',
        'cogm': 'label_cogm', 'child': 'label_child', 'fcamt': 'label_fcamt',
        'shlta': 'label_shlta', 'chro': 'label_chro', 'slpl': 'label_slpl',
        'visl': 'label_visl', 'atotfa': 'label_atotfa',
    }
    return text[label_map[var]]

IADL_CONFIG = {
    'r4iadl': {'label': text['label_r4iadl'], 'min': 0.0, 'max': 5.0, 'step': 0.5, 'value': 0.0},
    'r5iadl': {'label': text['label_r5iadl'], 'min': 0.0, 'max': 5.0, 'step': 0.5, 'value': 0.0},
}

LBRF_LABELS = text['lbrf_options']

# ======================== 输入表单 ========================
with st.form(key="pred_form"):
    st.subheader(text['r4_vars'])
    
    col1, col2, col3 = st.columns(3)
    input_data = {}
    
    r4_features = ['doctorm', 'med', 'doctimm', 'agey', 'dep', 'mobilsev',
                   'cogm', 'child', 'fcamt', 'shlta', 'chro', 'slpl', 'visl', 'atotfa']
    
    for i, var in enumerate(r4_features):
        col = col1 if i % 3 == 0 else col2 if i % 3 == 1 else col3
        cfg = VAR_CONFIG[var]
        label = get_label(var)
        
        if cfg['type'] == 'radio':
            selected_label = col.radio(
                label,
                options=cfg['options'],
                format_func=cfg['format'],
                index=0,
                key=f"radio_{var}"
            )
            input_data[var] = selected_label
        
        elif cfg['type'] == 'slider':
            val = col.slider(
                label,
                min_value=cfg['min'],
                max_value=cfg['max'],
                step=cfg['step'],
                value=cfg['value'],
                key=f"slider_{var}"
            )
            input_data[var] = val
        
        elif cfg['type'] == 'number':
            val = col.number_input(
                label,
                min_value=cfg['min'],
                step=cfg['step'],
                value=cfg['value'],
                key=f"num_{var}"
            )
            input_data[var] = val

    st.subheader(text['multiclass'])
    lbrf_val = st.selectbox(
        text['label_lbrf'],
        options=list(LBRF_LABELS.keys()),
        format_func=lambda x: f"{x}: {LBRF_LABELS[x]}",
        key="lbrf_c"
    )
    input_data['lbrf_c'] = lbrf_val

    st.subheader(text['iadl_section'])
    col1, col2 = st.columns(2)
    r4iadl = col1.slider(
        IADL_CONFIG['r4iadl']['label'],
        min_value=IADL_CONFIG['r4iadl']['min'],
        max_value=IADL_CONFIG['r4iadl']['max'],
        step=IADL_CONFIG['r4iadl']['step'],
        value=IADL_CONFIG['r4iadl']['value'],
        key="r4iadl"
    )
    r5iadl = col2.slider(
        IADL_CONFIG['r5iadl']['label'],
        min_value=IADL_CONFIG['r5iadl']['min'],
        max_value=IADL_CONFIG['r5iadl']['max'],
        step=IADL_CONFIG['r5iadl']['step'],
        value=IADL_CONFIG['r5iadl']['value'],
        key="r5iadl"
    )
    iadl_change = (r5iadl - r4iadl) / 3.0
    input_data['iadl_change'] = iadl_change

    submitted = st.form_submit_button(text['predict'])

# ======================== 预测处理 ========================
if submitted:
    df_row = pd.DataFrame([input_data])
    
    with st.spinner(text['processing']):
        try:
            bin_df = df_row[valid_binary].astype(str)
            bin_encoded = binary_encoder.transform(bin_df)
            df_row[valid_binary] = bin_encoded

            if valid_multiclass:
                multi_df = df_row[valid_multiclass]
                multi_ohe = ohe.transform(multi_df)
                ohe_df = pd.DataFrame(multi_ohe, columns=ohe_feature_names, index=df_row.index)
                df_row = df_row.drop(columns=valid_multiclass)
                df_row = pd.concat([df_row, ohe_df], axis=1)

            cont_df = df_row[valid_continuous]
            cont_scaled = scaler.transform(cont_df)
            df_row[valid_continuous] = cont_scaled

            X_final = df_row[selected_features]

        except Exception as e:
            st.error(f"预处理失败: {e}")
            st.stop()

    try:
        prob = model.predict_proba(X_final)[0, 1]
        pred_class = int(prob >= threshold)
    except Exception as e:
        st.error(f"模型预测失败: {e}")
        st.stop()

    st.subheader(text['prediction'])
    col1, col2 = st.columns(2)
    with col1:
        st.metric(text['probability'], f"{prob:.2%}")
    with col2:
        label = text['high_risk'] if pred_class == 1 else text['low_risk']
        st.metric(text['class'], label)

    st.progress(prob, text=f"{text['probability']}: {prob:.2%}")
    st.caption(text['threshold_note'].format(threshold))

    with st.expander(text['view_features']):
        st.dataframe(X_final)

# ======================== 底部免责声明（可靠方式） ========================
st.markdown("---")
# 使用 CSS 样式 + div，确保内容可见且无额外标签
disclaimer_html = f"""
<style>
.disclaimer-box {{
    font-size: 24px;
    border: 3px solid #FF0000;
    padding: 20px;
    background-color: #FFF0F0;
    border-radius: 10px;
    margin-top: 20px;
}}
</style>
<div class="disclaimer-box">
<b>{text['disclaimer_text']}</b>
</div>
"""
st.markdown(disclaimer_html, unsafe_allow_html=True)
