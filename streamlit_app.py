# -*- coding: utf-8 -*-
"""
住院风险预测 - 回顾性预测（启动时语言选择弹窗）
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle

# ======================== 语言字典（与之前完全一致） ========================
LANG = {
    'en': {
        'title': '🏥 Inpatient Risk Prediction (Retrospective)',
        'subtitle': 'Use raw data from 2018 (r4) and 2020 (r5) to predict hospitalization risk from 2018 to 2020.',
        'fill_all': 'Please fill in all fields (no missing values).',
        'r4_vars': '📋 2018 (r4) Variables',
        'multiclass': '📋 Multinomial Variable (r4)',
        'iadl_section': '🔄 IADL Annual Change Rate (requires r4 and r5 IADL scores)',
        'iadl_help': (
            '**Instrumental Activities of Daily Living (IADL)** assess five activities: '
            'using phone, managing money, taking medication, shopping, and preparing meals. '
            'Each item is scored 0 (no difficulty) or 1 (difficulty), total score 0-5. '
            'A higher score indicates more impairment. '
            'The annual change rate is calculated as (r5_score - r4_score) / 3, '
            'where a positive value indicates functional decline over time.'
        ),
        'predict': '🔮 Predict',
        'processing': 'Preprocessing...',
        'prediction': '📊 Prediction Results',
        'probability': 'Predicted Probability',
        'class': 'Predicted Class',
        'high_risk': 'High Risk',
        'low_risk': 'Low Risk',
        'threshold_note': '* Threshold = {:.4f}, probability ≥ threshold is classified as positive.',
        'view_features': 'View Preprocessed Input Features',
        'disclaimer_text': (
            "DISCLAIMER: This tool is for academic research and demonstration purposes only. "
            "It is not a medical device, has not been approved by any regulatory authority, "
            "and must not be used for actual clinical diagnosis or treatment decisions. "
            "All medical decisions should be made by licensed healthcare professionals."
        ),
        'label_doctorm': 'Outpatient visit (0/1)',
        'help_doctorm': 'Whether you visited a doctor or clinic for outpatient care in the past month (0=No, 1=Yes).',
        'label_med': 'Chronic medication (0/1)',
        'help_med': 'Whether you are taking any medication for chronic diseases (0=No, 1=Yes).',
        'label_doctimm': 'Outpatient visits (past month)',
        'help_doctimm': 'Number of outpatient visits in the past month.',
        'label_agey': 'Age (years)',
        'help_agey': 'Your age in years.',
        'label_dep': 'Depression score (0-30)',
        'help_dep': (
            'Measured by the CES-D-10 scale, which assesses depressive symptoms over the past week. '
            'It includes 10 items covering mood, appetite, sleep, energy, and interpersonal relations. '
            'Total score ranges 0-30, with higher scores indicating more severe depressive symptoms. '
            'A score ≥10 is generally considered clinically significant depression.'
        ),
        'label_mobilsev': 'Mobility difficulty (0-7)',
        'help_mobilsev': (
            'Measured by seven indicators: walking 100m, climbing several flights of stairs, '
            'getting up from a chair, stooping or kneeling or crouching, extending arms up, '
            'lifting 10 jin, and picking up a small coin (1 = have difficulties, 0 = no difficulty). '
            'A higher summed score indicates more mobility difficulties.'
        ),
        'label_cogm': 'Cognitive function (0-21)',
        'help_cogm': (
            'Measured by cognitive tests used in CHARLS, including immediate and delayed word recall, '
            'orientation (date, month, year, season), series 7, and drawing test. '
            'A higher score indicates better cognitive function.'
        ),
        'label_child': 'Number of living children',
        'help_child': 'Total number of living children.',
        'label_fcamt': 'Financial support from children (yuan)',
        'help_fcamt': 'Amount of financial assistance received from children in the past year (in RMB yuan).',
        'label_shlta': 'Self-rated health (1-5)',
        'help_shlta': 'How do you perceive your health status. Higher score indicates worse health.',
        'label_chro': 'Number of chronic diseases (0-13)',
        'help_chro': 'Count of diagnosed chronic conditions (hypertension, diabetes, etc.).',
        'label_slpl': 'Sleep duration (hours)',
        'help_slpl': 'Total hours of sleep per day (night sleep + nap).',
        'label_visl': 'Distance vision (1-5)',
        'help_visl': 'Your eyesight for seeing things from a distance. Higher score indicates better vision.',
        'label_atotfa': 'Non-housing financial assets (yuan)',
        'help_atotfa': 'Net value of non-housing financial assets (in RMB yuan).',
        'label_lbrf': 'Labor force status (lbrf_c)',
        'help_lbrf': 'Current labor force status. Select the appropriate category.',
        'label_r4iadl': 'r4iadl (2018 IADL, 0-5)',
        'help_r4iadl': 'IADL score in 2018 (0-5, see detailed explanation above).',
        'label_r5iadl': 'r5iadl (2020 IADL, 0-5)',
        'help_r5iadl': 'IADL score in 2020 (0-5, see detailed explanation above).',
        'lbrf_options': {
            1: 'Working', 2: 'Retired', 3: 'Homemaker', 4: 'Student',
            5: 'Unemployed', 6: 'Disabled', 7: 'Other', 8: 'N/A'
        },
        'yes_no': {0: 'No', 1: 'Yes'},
        'select_language': 'Select Language',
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
        'iadl_help': (
            '**工具性日常活动能力（IADL）** 评估五项活动：使用电话、管理财务、服药、购物、准备食物。'
            '每项评分 0=无困难，1=有困难，总分 0-5，分数越高表示能力受损越严重。'
            '年均变化率 = (2020年得分 - 2018年得分) / 3，正值表示功能下降。'
        ),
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
        'help_doctorm': '过去一个月是否看过门诊（0=否，1=是）。',
        'label_med': '慢性病服药 (0/1)',
        'help_med': '是否正在服用治疗慢性病的药物（0=否，1=是）。',
        'label_doctimm': '门诊就诊次数 (近1月)',
        'help_doctimm': '过去一个月的门诊就诊次数。',
        'label_agey': '年龄 (岁)',
        'help_agey': '您的年龄（岁）。',
        'label_dep': '抑郁评分 (0-30)',
        'help_dep': (
            '采用 CES-D-10 量表测量过去一周内的抑郁症状，包含情绪低落、食欲不振、睡眠困难、'
            '精力不足、人际交往等 10 个项目。总分 0-30 分，分数越高表示抑郁症状越严重，'
            '≥10 分通常认为有临床意义的抑郁。'
        ),
        'label_mobilsev': '活动困难评分 (0-7)',
        'help_mobilsev': (
            '包含七个活动能力指标：走100米，连续不停地爬几层楼，从椅子上站起来，'
            '弯腰、屈膝或下蹲，手臂沿着肩向上伸展，提十斤重的东西，拿起一小枚硬币。'
            '一项活动有困难计一分，得分越高表示活动越困难。'
        ),
        'label_cogm': '认知功能 (0-21)',
        'help_cogm': (
            '采用 CHARLS 认知功能相关条目测量，包括瞬时记忆、延迟记忆、定向力（日期、月份、年份、季节）、'
            '连续减法、画图测试。得分越高表示认知功能越好。'
        ),
        'label_child': '在世子女数',
        'help_child': '在世子女的总数。',
        'label_fcamt': '子女经济援助 (元)',
        'help_fcamt': '过去一年从子女获得的经济援助金额（人民币元）。',
        'label_shlta': '自评健康 (1-5)',
        'help_shlta': '您认为自己的健康状况如何，得分越高表示健康状况越差。',
        'label_chro': '慢性病数量 (0-13)',
        'help_chro': '医生诊断的慢性病数量（高血压、糖尿病等）。',
        'label_slpl': '睡眠时长 (小时)',
        'help_slpl': '每天的总睡眠小时数（夜间睡眠 + 午睡）。',
        'label_visl': '远视力 (1-5)',
        'help_visl': '看远处东西的视力情况，得分越高表示视力越好。',
        'label_atotfa': '非住房金融资产 (元)',
        'help_atotfa': '非住房金融资产净值（人民币元）。',
        'label_lbrf': '劳动力状态 (lbrf_c)',
        'help_lbrf': '当前的劳动力状态，请选择最合适的类别。',
        'label_r4iadl': 'r4iadl (2018年 IADL, 0-5)',
        'help_r4iadl': '2018年工具性日常活动能力得分（0-5，详见上方说明）。',
        'label_r5iadl': 'r5iadl (2020年 IADL, 0-5)',
        'help_r5iadl': '2020年工具性日常活动能力得分（0-5，详见上方说明）。',
        'lbrf_options': {
            1: '工作中', 2: '退休', 3: '家务', 4: '学生',
            5: '失业', 6: '丧失劳动能力', 7: '其他', 8: '不适用'
        },
        'yes_no': {0: '否', 1: '是'},
        'select_language': '选择语言',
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

# 提取管道组件（加载后不再变动）
binary_encoder = pipeline['binary_encoder']
ohe = pipeline['ohe']
scaler = pipeline['scaler']
selected_features = pipeline['selected_features']
valid_binary = pipeline['valid_binary']
valid_multiclass = pipeline['valid_multiclass']
valid_continuous = pipeline['valid_continuous']
ohe_feature_names = pipeline['ohe_feature_names']

# ======================== 语言选择弹窗 ========================
st.set_page_config(page_title="Inpatient Risk Prediction", layout="wide")

# 初始化 session_state 中的语言选择状态
if 'lang_choice' not in st.session_state:
    st.session_state.lang_choice = None  # 未选择

# 如果语言尚未选择，显示弹窗（覆盖主内容）
if st.session_state.lang_choice is None:
    # 使用 st.columns 居中布局
    col_center = st.columns([1, 2, 1])[1]
    with col_center:
        st.markdown(
            """
            <style>
            .lang-dialog {
                border: 2px solid #cccccc;
                padding: 40px 30px;
                border-radius: 20px;
                background-color: #f9f9f9;
                box-shadow: 0px 8px 20px rgba(0,0,0,0.1);
                text-align: center;
                margin-top: 100px;
            }
            .lang-dialog h1 {
                font-size: 40px;
                margin-bottom: 30px;
            }
            .lang-dialog .stButton button {
                width: 100%;
                padding: 15px 0;
                font-size: 24px;
                font-weight: bold;
                border-radius: 12px;
                border: none;
                background-color: #007BFF;
                color: white;
                margin: 10px 0;
                transition: 0.2s;
            }
            .lang-dialog .stButton button:hover {
                background-color: #0056b3;
                transform: scale(1.02);
                cursor: pointer;
            }
            .lang-dialog .stButton button:active {
                transform: scale(0.98);
            }
            </style>
            <div class="lang-dialog">
                <h1>🌐 Select Language / 选择语言</h1>
            """,
            unsafe_allow_html=True
        )
        # 使用 st.columns 放置两个按钮并排
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🇬🇧 English", key="lang_en", use_container_width=True):
                st.session_state.lang_choice = 'en'
                st.rerun()
        with col_btn2:
            if st.button("🇨🇳 中文", key="lang_zh", use_container_width=True):
                st.session_state.lang_choice = 'zh'
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
    # 在此处停止执行，不显示主内容
    st.stop()

# 如果语言已选择，则继续执行主内容
lang = st.session_state.lang_choice
text = LANG[lang]

# ======================== 页面标题 ========================
st.title(text['title'])
st.markdown(f"{text['subtitle']}\n\n{text['fill_all']}")

# ======================== 侧边栏（可保留语言切换） ========================
# 在侧边栏添加一个语言切换选项，以便用户随时切换
with st.sidebar:
    st.header("⚙️ Settings")
    new_lang = st.radio(
        text['select_language'],
        options=['English', '中文'],
        index=0 if lang == 'en' else 1,
        key="lang_switch"
    )
    if (new_lang == 'English' and lang != 'en') or (new_lang == '中文' and lang != 'zh'):
        st.session_state.lang_choice = 'en' if new_lang == 'English' else 'zh'
        st.rerun()
    st.divider()
    # 可以添加其他说明

# ======================== 变量输入配置（与之前一致） ========================
VAR_CONFIG = {
    'doctorm': {'type': 'radio', 'options': [0, 1], 'format': lambda x: text['yes_no'][x]},
    'med':     {'type': 'radio', 'options': [0, 1], 'format': lambda x: text['yes_no'][x]},
    'doctimm':  {'type': 'slider', 'min': 0, 'max': 20, 'step': 1, 'value': 0},
    'agey':     {'type': 'slider', 'min': 18, 'max': 100, 'step': 1, 'value': 60},
    'dep':      {'type': 'slider', 'min': 0, 'max': 30, 'step': 1, 'value': 5},
    'mobilsev': {'type': 'slider', 'min': 0, 'max': 7, 'step': 1, 'value': 0},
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

def get_help(var):
    help_map = {
        'doctorm': 'help_doctorm', 'med': 'help_med', 'doctimm': 'help_doctimm',
        'agey': 'help_agey', 'dep': 'help_dep', 'mobilsev': 'help_mobilsev',
        'cogm': 'help_cogm', 'child': 'help_child', 'fcamt': 'help_fcamt',
        'shlta': 'help_shlta', 'chro': 'help_chro', 'slpl': 'help_slpl',
        'visl': 'help_visl', 'atotfa': 'help_atotfa',
    }
    return text[help_map[var]]

IADL_CONFIG = {
    'r4iadl': {'label': text['label_r4iadl'], 'help': text['help_r4iadl'], 'min': 0.0, 'max': 5.0, 'step': 0.5, 'value': 0.0},
    'r5iadl': {'label': text['label_r5iadl'], 'help': text['help_r5iadl'], 'min': 0.0, 'max': 5.0, 'step': 0.5, 'value': 0.0},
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
        help_text = get_help(var)
        
        if cfg['type'] == 'radio':
            selected_label = col.radio(
                label,
                options=cfg['options'],
                format_func=cfg['format'],
                index=0,
                key=f"radio_{var}",
                help=help_text
            )
            input_data[var] = selected_label
        
        elif cfg['type'] == 'slider':
            val = col.slider(
                label,
                min_value=cfg['min'],
                max_value=cfg['max'],
                step=cfg['step'],
                value=cfg['value'],
                key=f"slider_{var}",
                help=help_text
            )
            input_data[var] = val
        
        elif cfg['type'] == 'number':
            val = col.number_input(
                label,
                min_value=cfg['min'],
                step=cfg['step'],
                value=cfg['value'],
                key=f"num_{var}",
                help=help_text
            )
            input_data[var] = val

    st.subheader(text['multiclass'])
    lbrf_val = st.selectbox(
        text['label_lbrf'],
        options=list(LBRF_LABELS.keys()),
        format_func=lambda x: f"{x}: {LBRF_LABELS[x]}",
        key="lbrf_c",
        help=text['help_lbrf']
    )
    input_data['lbrf_c'] = lbrf_val

    st.subheader(text['iadl_section'])
    st.caption(text['iadl_help'])
    col1, col2 = st.columns(2)
    r4iadl = col1.slider(
        IADL_CONFIG['r4iadl']['label'],
        min_value=IADL_CONFIG['r4iadl']['min'],
        max_value=IADL_CONFIG['r4iadl']['max'],
        step=IADL_CONFIG['r4iadl']['step'],
        value=IADL_CONFIG['r4iadl']['value'],
        key="r4iadl",
        help=IADL_CONFIG['r4iadl']['help']
    )
    r5iadl = col2.slider(
        IADL_CONFIG['r5iadl']['label'],
        min_value=IADL_CONFIG['r5iadl']['min'],
        max_value=IADL_CONFIG['r5iadl']['max'],
        step=IADL_CONFIG['r5iadl']['step'],
        value=IADL_CONFIG['r5iadl']['value'],
        key="r5iadl",
        help=IADL_CONFIG['r5iadl']['help']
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

# ======================== 底部免责声明 ========================
st.markdown("---")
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
