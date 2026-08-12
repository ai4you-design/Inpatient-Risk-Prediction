# -*- coding: utf-8 -*-
"""
住院风险预测 - 回顾性预测（启动时语言选择 + 自测指南弹窗）
使用 st.session_state 控制自定义弹窗，兼容所有 Streamlit 版本。
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle

# ======================== 语言字典 ========================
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
        # 变量标签与帮助
        'label_doctorm': 'Outpatient visit (0/1)',
        'help_doctorm': 'Whether you visited a doctor or clinic for outpatient care in the past month (0=No, 1=Yes).',
        'label_med': 'Chronic medication (0/1)',
        'help_med': 'Whether you are taking any medication for chronic diseases (0=No, 1=Yes).',
        'label_doctimm': 'Outpatient visits (past month)',
        'help_doctimm': 'Number of outpatient visits in the past month.',
        'label_agey': 'Age (years)',
        'help_agey': 'Your age in years.',
        'label_dep': 'Depression score (0-30)',
        'help_dep': 'Measured by CES-D-10 scale. Click "Self-test Guide" for details.',
        'label_mobilsev': 'Mobility difficulty (0-7)',
        'help_mobilsev': (
            'Measured by seven indicators: walking 100m, climbing several flights of stairs, '
            'getting up from a chair, stooping or kneeling or crouching, extending arms up, '
            'lifting 10 jin, and picking up a small coin (1 = have difficulties, 0 = no difficulty). '
            'A higher summed score indicates more mobility difficulties.'
        ),
        'label_cogm': 'Cognitive function (0-21)',
        'help_cogm': 'Measured by CHARLS cognitive tests. Click "Self-test Guide" for details.',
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
        # 自测弹窗内容
        'cesd_title': '📋 CES-D 10 Depression Self-Test',
        'cesd_content': """
**Instructions**: Please rate the following 10 items based on how you have felt during the past week.
Scoring: 0 = Rarely or none of the time (<1 day), 1 = Some or a little of the time (1-2 days), 2 = Occasionally or a moderate amount of time (3-4 days), 3 = Most or all of the time (5-7 days).

| Item | 0 | 1 | 2 | 3 |
| :--- | :---: | :---: | :---: | :---: |
| 1. I was bothered by things that usually don't bother me | 0 | 1 | 2 | 3 |
| 2. I had trouble keeping my mind on what I was doing | 0 | 1 | 2 | 3 |
| 3. I felt depressed | 0 | 1 | 2 | 3 |
| 4. I felt that everything I did was an effort | 0 | 1 | 2 | 3 |
| 5. I felt hopeful about the future | 0 | 1 | 2 | 3 |
| 6. I felt fearful | 0 | 1 | 2 | 3 |
| 7. My sleep was restless | 0 | 1 | 2 | 3 |
| 8. I was happy | 0 | 1 | 2 | 3 |
| 9. I felt lonely | 0 | 1 | 2 | 3 |
| 10. I could not get "going" | 0 | 1 | 2 | 3 |
        """,
        'cesd_scoring': """
**Scoring**: Sum the scores of all 10 items (range 0-30).  
> ⚠️ **Note**: Items 5 and 8 are reverse-scored (i.e., 3→0, 2→1, 1→2, 0→3). Make sure to reverse these before summing.
        """,
        'cog_title': '🧠 CHARLS Cognitive Function Self-Test Guide',
        'cog_content': """
**The cognitive function test consists of two parts, total score 0-21:**

#### I. Episodic Memory (max 10 points)
*   **Immediate recall**: Interviewer reads 10 words, respondent repeats immediately. Correct count = 0-10.
*   **Delayed recall**: After about 10 minutes, respondent recalls the same 10 words. Correct count = 0-10.
*   **Final score for this dimension**: (Immediate + Delayed) / 2 (range 0-10).

#### II. Mental Status (Executive Function & Orientation, max 11 points)
*   **Time orientation**: 5 items (year, season, month, date, day of week), each 1 point, max 5.
*   **Calculation**: Serial 7s subtraction (starting from 100, subtract 7 five times), each correct = 1 point, max 5.
*   **Drawing test**: Copy two intersecting pentagons, correct = 1 point, else 0, max 1.
*   **Final score for this dimension**: Sum of the above three, range 0-11.

**Total Score = Episodic Memory (0-10) + Mental Status (0-11) = 0-21**.

> 📖 For detailed questionnaire and scoring rules, refer to the [CHARLS official questionnaire](https://charls.charlsdata.com/Public/ashelf/public/uploads/document/2020-charls-wave5/application/CHARLS_2020_Questionnaire_Chinese.pdf) (Section DC - Cognition and Depression).
        """,
        'close_btn': 'I understand, close',
        'self_test_btn': '📖 Self-test Guide',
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
        'help_dep': '采用 CES-D-10 量表测量，点击“自测指南”查看详情。',
        'label_mobilsev': '活动困难评分 (0-7)',
        'help_mobilsev': (
            '包含七个活动能力指标：走100米，连续不停地爬几层楼，从椅子上站起来，'
            '弯腰、屈膝或下蹲，手臂沿着肩向上伸展，提十斤重的东西，拿起一小枚硬币。'
            '一项活动有困难计一分，得分越高表示活动越困难。'
        ),
        'label_cogm': '认知功能 (0-21)',
        'help_cogm': '采用 CHARLS 认知功能测试，点击“自测指南”查看详情。',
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
        # 自测弹窗内容
        'cesd_title': '📋 CES-D 10 抑郁自评量表',
        'cesd_content': """
**指导语**：请根据过去一周内您的情况，对以下10个问题进行评分。
每题得分：0=没有或很少（<1天），1=有时或小部分时间（1-2天），2=经常或一半时间（3-4天），3=绝大多数或全部时间（5-7天）。

| 题目 | 0 | 1 | 2 | 3 |
| :--- | :---: | :---: | :---: | :---: |
| 1. 我因一些平时并不困扰我的事而感到烦恼 | 0 | 1 | 2 | 3 |
| 2. 我难以集中精力 | 0 | 1 | 2 | 3 |
| 3. 我感到情绪低落 | 0 | 1 | 2 | 3 |
| 4. 我觉得做任何事都很费劲 | 0 | 1 | 2 | 3 |
| 5. 我对未来充满希望 | 0 | 1 | 2 | 3 |
| 6. 我感到害怕 | 0 | 1 | 2 | 3 |
| 7. 我的睡眠不好 | 0 | 1 | 2 | 3 |
| 8. 我感到快乐 | 0 | 1 | 2 | 3 |
| 9. 我感到孤独 | 0 | 1 | 2 | 3 |
| 10. 我觉得我无法继续我的生活 | 0 | 1 | 2 | 3 |
        """,
        'cesd_scoring': """
**计分规则**：将10道题的得分相加，总分范围0-30分。  
> ⚠️ **注意**：第5题和第8题为反向计分题（即3→0, 2→1, 1→2, 0→3），请确保在计算总分时进行反向转换。
        """,
        'cog_title': '🧠 CHARLS 认知功能自测指南',
        'cog_content': """
**认知功能测试包含两大部分，满分21分：**

#### 一、情景记忆（满分 10 分）
*   **即时回忆**：访谈员读10个单词，受试者立即复述，正确个数计为0-10分。
*   **延迟回忆**：间隔约10分钟后再次复述同一组单词，正确个数计为0-10分。
*   **该维度最终得分**：取 **(即时回忆 + 延迟回忆) / 2**，结果0-10分。

#### 二、心智状况（执行功能与定向力，满分 11 分）
*   **时间定向**：询问年份、季节、月份、日期、星期几，共5题，每题1分，满分5分。
*   **计算力**：连续减7测试（100依次减7，共5次），每对1次得1分，满分5分。
*   **画图测试**：复制两个相交的五边形，正确得1分，否则0分，满分1分。
*   **该维度最终得分**：上述三项相加，范围0-11分。

**总分 = 情景记忆（0-10）+ 心智状况（0-11）= 0-21分**。

> 📖 详细问卷与计分规则可参考 CHARLS 官方问卷 [第DC部分（认知和抑郁）](https://charls.charlsdata.com/Public/ashelf/public/uploads/document/2020-charls-wave5/application/CHARLS_2020_Questionnaire_Chinese.pdf)。
        """,
        'close_btn': '已理解，关闭',
        'self_test_btn': '📖 自测指南',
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

# ======================== 页面配置与语言选择 ========================
st.set_page_config(page_title="Inpatient Risk Prediction", layout="wide")

# 初始化 session_state 中的语言选择状态
if 'lang_choice' not in st.session_state:
    st.session_state.lang_choice = None

# 如果语言尚未选择，显示弹窗
if st.session_state.lang_choice is None:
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
    st.stop()

# 语言已选择
lang = st.session_state.lang_choice
text = LANG[lang]

# 加载模型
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

# ======================== 变量配置（与语言无关） ========================
VAR_CONFIG = {
    'doctorm': {'type': 'radio', 'options': [0, 1], 'format': lambda x: text['yes_no'][x]},
    'med':     {'type': 'radio', 'options': [0, 1], 'format': lambda x: text['yes_no'][x]},
    'doctimm':  {'type': 'slider', 'min': 0, 'max': 20, 'step': 1, 'value': 0},
    'agey':     {'type': 'slider', 'min': 18, 'max': 100, 'step': 1, 'value': 60},
    'mobilsev': {'type': 'slider', 'min': 0, 'max': 7, 'step': 1, 'value': 0},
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

LBRF_LABELS = text['lbrf_options']

# ======================== 初始化弹窗状态 ========================
if 'show_dep_dialog' not in st.session_state:
    st.session_state.show_dep_dialog = False
if 'show_cog_dialog' not in st.session_state:
    st.session_state.show_cog_dialog = False

# ======================== 自定义弹窗渲染函数 ========================
def render_dialog(title, content, scoring, dialog_key):
    """渲染自测弹窗（居中卡片样式）"""
    with st.container():
        # 使用 columns 居中
        col1, col2, col3 = st.columns([1, 3, 1])
        with col2:
            st.markdown(
                f"""
                <style>
                .dialog-box {{
                    border: 2px solid #cccccc;
                    padding: 25px 30px;
                    border-radius: 20px;
                    background-color: #ffffff;
                    box-shadow: 0px 8px 20px rgba(0,0,0,0.15);
                    margin: 20px 0;
                }}
                .dialog-box h2 {{
                    margin-top: 0;
                    color: #1f77b4;
                }}
                .dialog-close {{
                    text-align: right;
                }}
                </style>
                <div class="dialog-box">
                    <h2>{title}</h2>
                    {content}
                    {scoring if scoring else ''}
                """,
                unsafe_allow_html=True
            )
            # 关闭按钮
            if st.button(text['close_btn'], key=f"close_{dialog_key}"):
                st.session_state[dialog_key] = False
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

# ======================== 主界面 ========================
st.title(text['title'])
st.markdown(f"{text['subtitle']}\n\n{text['fill_all']}")

# 侧边栏语言切换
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
    st.caption("Version 1.0.0")

# ======================== 显示自定义弹窗（如果激活） ========================
if st.session_state.show_dep_dialog:
    render_dialog(
        title=text['cesd_title'],
        content=text['cesd_content'],
        scoring=text['cesd_scoring'],
        dialog_key='show_dep_dialog'
    )

if st.session_state.show_cog_dialog:
    render_dialog(
        title=text['cog_title'],
        content=text['cog_content'],
        scoring='',  # 认知无额外计分说明，内容已包含
        dialog_key='show_cog_dialog'
    )

# ======================== 表单外：抑郁和认知（带自测按钮） ========================
st.subheader("📋 2018 (r4) Variables - Self-test items")

# 抑郁评分
col1, col2 = st.columns([4, 1])
with col1:
    dep_val = st.slider(
        text['label_dep'],
        min_value=0, max_value=30, step=1, value=5,
        key="dep_slider",
        help=text['help_dep']
    )
with col2:
    st.write("")
    if st.button(text['self_test_btn'], key="guide_dep"):
        st.session_state.show_dep_dialog = True
        st.rerun()

# 认知功能
col1, col2 = st.columns([4, 1])
with col1:
    cog_val = st.slider(
        text['label_cogm'],
        min_value=0, max_value=21, step=1, value=12,
        key="cog_slider",
        help=text['help_cogm']
    )
with col2:
    st.write("")
    if st.button(text['self_test_btn'], key="guide_cog"):
        st.session_state.show_cog_dialog = True
        st.rerun()

st.markdown("---")  # 分隔线

# ======================== 表单（其余变量） ========================
with st.form(key="pred_form"):
    st.subheader(text['r4_vars'] + " (continued)")
    
    cols = st.columns(3)
    input_data = {}
    
    # 其余变量列表（不含 dep 和 cogm，它们已在表单外）
    other_vars = ['doctorm', 'med', 'doctimm', 'agey', 'mobilsev', 'child', 
                  'fcamt', 'shlta', 'chro', 'slpl', 'visl', 'atotfa']
    
    # 从 session_state 获取 dep 和 cogm 值（已在表单外通过 key 存储）
    input_data['dep'] = st.session_state.get('dep_slider', 5)
    input_data['cogm'] = st.session_state.get('cog_slider', 12)
    
    for i, var in enumerate(other_vars):
        col = cols[i % 3]
        cfg = VAR_CONFIG[var]
        label = get_label(var)
        help_text = get_help(var)
        if cfg['type'] == 'radio':
            val = col.radio(
                label,
                options=cfg['options'],
                format_func=cfg['format'],
                index=0,
                key=f"radio_{var}",
                help=help_text
            )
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
        else:  # number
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
        text['label_r4iadl'],
        min_value=0.0, max_value=5.0, step=0.5, value=0.0,
        key="r4iadl",
        help=text['help_r4iadl']
    )
    r5iadl = col2.slider(
        text['label_r5iadl'],
        min_value=0.0, max_value=5.0, step=0.5, value=0.0,
        key="r5iadl",
        help=text['help_r5iadl']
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
