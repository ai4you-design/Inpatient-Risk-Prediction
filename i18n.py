from __future__ import annotations

LANGUAGES = ("zh", "en")

TEXTS = {
    "zh": {
        "title": "🏥 频繁住院风险筛查工具",
        "subtitle": (
            "基于 2018 年（CHARLS 第 4 波）的 16 项信息，估计 2018–2020 年间发生"
            "「频繁住院」（过去一年住院 ≥2 次）的风险。"
        ),
        "outcome_note": (
            "⚠️ 本工具估计的是**频繁住院**（一年内住院 ≥2 次）的概率，"
            "不是「会不会住院」，也不是任何形式的诊断。"
        ),
        "population": (
            "适用人群：45 岁及以上、居住在社区的中国中老年人。"
            "45 岁以下不在建模范围内；75 岁以上人群的外推效度尚未单独验证。"
        ),
        "fill_all": "16 项信息需全部填写；有缺项时本工具拒绝给出风险估计。",
        "method_note": (
            "训练时缺失值采用随机森林迭代插补；本工具不重复插补，要求字段完整"
            "（与论文 Figure 8 说明及 TRIPOD+AI 第 27a 条一致）。"
        ),
        "lang_prompt": "🌐 Select Language / 选择语言",
        "select_language": "选择语言",
        "english": "English",
        "chinese": "中文",
        "predict": "🔮 计算风险",
        "processing": "计算中…",
        "result_title": "📊 预测结果",
        "probability": "预测概率",
        "band_label": "风险分层",
        "sec_basic": "① 基本信息",
        "sec_health": "② 健康与功能",
        "sec_care": "③ 医疗服务利用",
        "sec_econ": "④ 经济与家庭",
        "sec_iadl": "⑤ 工具性日常活动能力（IADL）",
        "baseline_label": "人群基线（测试集）",
        "baseline_note": "测试集人群基线：8.92%（一年内频繁住院）",
        "absolute_note": "该概率为模型估计值，个体实际风险可能高于或低于此值。",
        "multiples_note": "约为测试集人群基线的 {times:.1f} 倍。",
        "tech_title": "技术信息（模型版本与阈值）",
        "tech_model": "模型",
        "tech_model_value": "校准 CatBoost（Platt/sigmoid，5 折分组交叉验证）",
        "tech_fingerprint": "工件指纹（sha256 前 8 位）",
        "tech_exported": "导出日期",
        "tech_band_cuts": "部署分档阈值",
        "tech_youden": "Youden 参考阈值（仅用于论文表 3 / 图 3，不用于本工具分档）",
        "tech_iadl": "IADL 年均变化（（现在 − 3 年前）/ 3）",
        "tech_features": "标准化后的模型输入",
        "tech_feature_name": "变量",
        "tech_feature_value": "标准化值",
        "tech_original": "原始值",
        "version_caption": "模型 {sha8} · 导出 {date}",
        "guide_btn": "📖 自测指南",
        "disclaimer": (
            "免责声明：本工具仅供学术研究与演示。它不是医疗器械，未经任何监管机构批准，"
            "不得用于临床诊断、治疗决策或个人医疗选择。输出仅为风险估计，不是诊断。"
            "研究原型，所有医疗决策应由执业医师做出。"
        ),
        "errors_title": "输入有误，未给出预测：",
        "age_too_young": "本工具仅适用于 45 岁及以上人群。",
        "artifact_error_title": "模型工件缺失或损坏，工具暂不可用。",
        "artifact_error_body": "请联系维护人员并附上错误编号：{code}。",
        "version_error_title": "模型工件与运行环境的版本不一致，已停止输出。请按 requirements.txt 中的版本部署后重启。",
        "env_error_title": "运行环境与模型工件的版本不一致，已停止输出。",
        "env_error_body": "请按 requirements.txt 部署。技术信息：{detail}",
        "log_note": "",
        "lbrf_note": "本工具只使用「是否退休」这一维度：选择 1–6 或 8 时预测结果相同。",
    },
    "en": {
        "title": "🏥 Frequent Hospitalization Risk Screening",
        "subtitle": (
            "Estimates the 2018–2020 risk of frequent hospitalization (≥2 inpatient episodes "
            "in the past year) from 16 items collected at the 2018 CHARLS wave."
        ),
        "outcome_note": (
            "⚠️ This tool estimates the probability of **frequent hospitalization** "
            "(≥2 inpatient episodes in the past year). It is not a probability of any "
            "hospitalization and not a diagnosis."
        ),
        "population": (
            "Intended population: community-dwelling Chinese adults aged 45 years or older. "
            "Adults under 45 were not in the development sample; performance above age 75 "
            "has not been separately validated."
        ),
        "fill_all": "All 16 items are required; the tool refuses to estimate risk when a field is missing.",
        "method_note": (
            "Missing values were imputed with random-forest imputation at training time. "
            "This tool does not re-impute and requires complete fields (consistent with "
            "Figure 8 and TRIPOD+AI item 27a)."
        ),
        "lang_prompt": "🌐 Select Language / 选择语言",
        "select_language": "Language",
        "english": "English",
        "chinese": "中文",
        "predict": "🔮 Estimate risk",
        "processing": "Computing…",
        "result_title": "📊 Result",
        "probability": "Predicted probability",
        "band_label": "Risk band",
        "sec_basic": "① Basic information",
        "sec_health": "② Health and function",
        "sec_care": "③ Health-care utilisation",
        "sec_econ": "④ Economic and family context",
        "sec_iadl": "⑤ Instrumental activities of daily living (IADL)",
        "baseline_label": "Test-set prevalence",
        "baseline_note": "Test-set prevalence: 8.92% (frequent hospitalization within one year)",
        "absolute_note": "The value is a model-based estimate; an individual's actual risk may be higher or lower.",
        "multiples_note": "About {times:.1f}× the test-set prevalence.",
        "tech_title": "Technical details (model version and thresholds)",
        "tech_model": "Model",
        "tech_model_value": "Calibrated CatBoost (Platt/sigmoid, 5-fold grouped CV)",
        "tech_fingerprint": "Artifact fingerprint (first 8 of sha256)",
        "tech_exported": "Exported on",
        "tech_band_cuts": "Deployment band thresholds",
        "tech_youden": "Youden reference threshold (paper Table 3 / Figure 3 only; not used for banding here)",
        "tech_iadl": "Annual IADL change ((now − 3 years ago) / 3)",
        "tech_features": "Standardized model inputs",
        "tech_feature_name": "Variable",
        "tech_feature_value": "Standardized value",
        "tech_original": "Raw value",
        "version_caption": "Model {sha8} · exported {date}",
        "guide_btn": "📖 Self-test guide",
        "disclaimer": (
            "DISCLAIMER: This tool is for academic research and demonstration only. "
            "It is not a medical device, has not been approved by any regulatory authority, "
            "and must not be used for clinical diagnosis, treatment decisions, or personal "
            "medical choices. The output is a risk estimate, not a diagnosis. "
            "Research prototype; all medical decisions must be made by licensed clinicians."
        ),
        "errors_title": "Invalid input; no prediction was produced:",
        "age_too_young": "This tool applies to adults aged 45 years or older only.",
        "artifact_error_title": "Model artifact missing or corrupted; the tool is unavailable.",
        "artifact_error_body": "Please contact the maintainer and quote error code: {code}.",
        "version_error_title": "The model artifact was serialised by a different library version; output disabled. Deploy with the versions pinned in requirements.txt and restart.",
        "env_error_title": "Runtime environment does not match the model artifacts; output disabled.",
        "env_error_body": "Deploy using requirements.txt. Details: {detail}",
        "log_note": "",
        "lbrf_note": "Only the 'retired' dimension is used: options 1–6 and 8 yield the same prediction.",
    },
}

FIELDS = {
    "agey": {
        "zh": {"label": "年龄（岁）", "help": "45–110 岁。模型仅在 45 岁及以上人群中训练与验证。"},
        "en": {"label": "Age (years)", "help": "45–110. The model was trained and validated in adults aged 45+."},
    },
    "lbrf_c": {
        "zh": {"label": "就业类型", "help": "按 CHARLS 就业类型分类。模型只使用「是否退休（第 7 类）」这一维度。"},
        "en": {"label": "Employment type", "help": "CHARLS employment-type categories. Only the retirement dummy (code 7) enters the model."},
    },
    "shlta": {
        "zh": {"label": "自评健康（1–5）", "help": "1=很好，2=好，3=一般，4=差，5=很差。"},
        "en": {"label": "Self-rated health (1–5)", "help": "1=very good, 2=good, 3=fair, 4=poor, 5=very poor."},
    },
    "chro": {
        "zh": {"label": "慢性病数量（0–13）", "help": "医生诊断过的 13 类慢性病（高血压、糖尿病、心脏病、卒中、肺病、癌症、关节炎、肝病、肾病、血脂异常、消化系统疾病、哮喘、精神问题）的合计计数。"},
        "en": {"label": "Number of chronic diseases (0–13)", "help": "Count of 13 physician-diagnosed conditions (hypertension, diabetes, heart disease, stroke, lung disease, cancer, arthritis, liver disease, kidney disease, dyslipidaemia, digestive disease, asthma, psychiatric problems)."},
    },
    "dep": {
        "zh": {"label": "抑郁症状（CES-D-10，0–30）", "help": "10 个条目，按过去一周出现频率 0–3 计分（第 5、8 题反向计分），总分 0–30；分数越高症状越重。点击「自测指南」查看条目。"},
        "en": {"label": "Depressive symptoms (CES-D-10, 0–30)", "help": "Ten items scored 0–3 by frequency in the past week (items 5 and 8 reverse-coded); total 0–30, higher = more severe. See the self-test guide."},
    },
    "cogm": {
        "zh": {"label": "认知功能（0–21）", "help": "情景记忆（即时与延迟回忆 10 词的平均，0–10）+ 心智状况（时间定向 5 + 连续减 7 共 5 + 画五边形 1，0–11）。可出现 0.5 的取值。"},
        "en": {"label": "Cognitive function (0–21)", "help": "Episodic memory (mean of immediate and delayed 10-word recall, 0–10) + mental status (orientation 5 + serial 7s 5 + pentagon 1, 0–11). Half-point values are possible."},
    },
    "mobilsev": {
        "zh": {"label": "活动困难（7 项，0–7）", "help": "走 100 米、连续爬几层楼、从椅子上站起、弯腰/屈膝/下蹲、手臂上举、提 10 斤重物、捡起一枚小硬币；每项「有困难」计 1 分。"},
        "en": {"label": "Mobility difficulties (0–7)", "help": "Seven items: walking 100 m, climbing stairs, rising from a chair, stooping/kneeling, raising arms, lifting 5 kg, picking up a coin; 1 point per difficulty."},
    },
    "visl": {
        "zh": {"label": "远视力（1–5）", "help": "1=差，2=一般，3=好，4=很好，5=极好。分数越高视力越好。"},
        "en": {"label": "Distance vision (1–5)", "help": "1=poor, 2=fair, 3=good, 4=very good, 5=excellent. Higher = better."},
    },
    "slpl": {
        "zh": {"label": "每日睡眠时长（小时，含午睡）", "help": "夜间睡眠 + 白天午睡的平均小时数，0–20 小时，可填 0.25 的步长。"},
        "en": {"label": "Sleep duration (hours/day, incl. nap)", "help": "Average hours of night-time sleep plus daytime napping, 0–20, 0.25-hour steps."},
    },
    "doctorm": {
        "zh": {"label": "过去一个月是否看过门诊", "help": "过去一个月是否因看病去过医院、社区卫生服务中心或诊所。"},
        "en": {"label": "Outpatient visit in the past month", "help": "Any outpatient care in the past month (hospital, community health centre, or clinic)."},
    },
    "med": {
        "zh": {"label": "是否服用慢性病药物", "help": "是否正在服用治疗慢性病的药物。"},
        "en": {"label": "Medication for chronic diseases", "help": "Currently taking any medication for chronic diseases."},
    },
    "doctimm": {
        "zh": {"label": "过去一个月门诊就诊次数（0–30）", "help": "过去一个月到医疗机构就诊的次数。"},
        "en": {"label": "Outpatient visits in the past month (0–30)", "help": "Number of outpatient visits in the past month."},
    },
    "atotfa": {
        "zh": {"label": "非住房金融资产净值（元）", "help": "本人及配偶的现金、存款、股票等非住房金融资产合计。存在负债时可为负数。"},
        "en": {"label": "Non-housing financial assets (CNY, net)", "help": "Cash, deposits and stocks of the respondent and spouse, excluding housing. May be negative when debts exceed assets."},
    },
    "fcamt": {
        "zh": {"label": "过去一年子女给予的经济支持（元）", "help": "过去一年从子女或孙辈获得的经济支持金额。"},
        "en": {"label": "Financial support from children (CNY/year)", "help": "Amount received from children or grandchildren in the past year."},
    },
    "child": {
        "zh": {"label": "在世子女数（0–11）", "help": "在世的子女总数。"},
        "en": {"label": "Number of living children (0–11)", "help": "Total number of living children."},
    },
    "iadl_now": {
        "zh": {"label": "现在的 IADL（0–5）", "help": "5 项工具性日常活动（使用电话、管理财务、服药、购物、做饭）中有困难的项数；分数越高功能受损越重。"},
        "en": {"label": "Current IADL (0–5)", "help": "Number of difficulties among five instrumental activities (telephone, finances, medication, shopping, meals); higher = more impaired."},
    },
    "iadl_change": {
        "zh": {"label": "IADL 年均变化率", "help": "（现在 − 3 年前）/ 3，允许范围 −1.667 ~ +1.667。"},
        "en": {"label": "Annual IADL change", "help": "(now − 3 years ago) / 3, allowed range −1.667 to +1.667."},
    },
    "iadl_prev": {
        "zh": {"label": "3 年前的 IADL（0–5）", "help": "按同一算法在 3 年前测得的得分。年均变化率 =（现在 − 3 年前）/ 3。"},
        "en": {"label": "IADL 3 years ago (0–5)", "help": "Same score measured three years earlier. Annual change = (now − 3 years ago) / 3."},
    },
}

LBRF_OPTIONS = {
    "zh": {
        1: "农业受雇", 2: "农业自营", 3: "非农受雇", 4: "非农自营",
        5: "非农家庭经营", 6: "失业", 7: "退休", 8: "从未工作",
    },
    "en": {
        1: "Agriculturally employed", 2: "Agriculturally self-employed",
        3: "Non-agriculturally employed", 4: "Non-agriculturally self-employed",
        5: "Non-agricultural family business", 6: "Unemployed",
        7: "Retired", 8: "Never worked",
    },
}

YES_NO = {"zh": {0: "否", 1: "是"}, "en": {0: "No", 1: "Yes"}}

BANDS = {
    "low": {
        "zh": {"name": "低风险", "desc": "概率 < 7.20%。测试集中 63.4% 的人属于此档，实际频繁住院率 4.06%（NPV 95.94%）。"},
        "en": {"name": "Low risk", "desc": "Probability < 7.20%. 63.4% of the test sample fell here; observed frequent-hospitalization rate 4.06% (NPV 95.94%)."},
    },
    "mid": {
        "zh": {"name": "需关注", "desc": "概率 7.20%–11.76%。测试集中 16.8% 的人属于此档，实际频繁住院率 12.22%，建议结合临床评估。"},
        "en": {"name": "Intermediate", "desc": "Probability 7.20%–11.76%. 16.8% of the test sample; observed rate 12.22%. Further clinical assessment may be warranted."},
    },
    "high": {
        "zh": {"name": "高风险", "desc": "概率 ≥ 11.76%。测试集中 19.8% 的人属于此档，实际频繁住院率 21.63%（PPV 21.63%，约为基线的 2.4 倍）。"},
        "en": {"name": "High risk", "desc": "Probability ≥ 11.76%. 19.8% of the test sample; observed rate 21.63% (PPV 21.63%, about 2.4× prevalence)."},
    },
}

ERRORS = {
    "zh": {
        "missing": "{field}：缺少取值",
        "not_a_number": "{field}：请输入数字",
        "not_integer": "{field}：请输入整数",
        "out_of_range": "{field}：应在 {min} – {max} 之间",
        "not_allowed_value": "{field}：只能取 {allowed}",
    },
    "en": {
        "missing": "{field}: missing value",
        "not_a_number": "{field}: please enter a number",
        "not_integer": "{field}: please enter an integer",
        "out_of_range": "{field}: must be between {min} and {max}",
        "not_allowed_value": "{field}: allowed values are {allowed}",
    },
}

GUIDES = {
    "zh": {
        "cesd_title": "📋 CES-D-10 抑郁自评量表",
        "cesd_content": """
**指导语**：请根据过去一周内您的情况，对以下 10 个问题进行评分。
每题得分：0=没有或很少（<1 天），1=有时或小部分时间（1–2 天），2=经常或一半时间（3–4 天），3=绝大多数或全部时间（5–7 天）。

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
        "cesd_scoring": """
**计分规则**：将 10 道题的得分相加，总分范围 0–30。
> ⚠️ 第 5 题和第 8 题为反向计分（3→0, 2→1, 1→2, 0→3），加总前请先转换。
        """,
        "cog_title": "🧠 认知功能自测指南（0–21）",
        "cog_content": """
**一、情景记忆（0–10）**
1. 访谈员读 10 个词，受试者立即复述，正确个数计 0–10；
2. 约 5 分钟后再次复述同一组词，正确个数计 0–10；
3. 该维度得分 =（即时 + 延迟）/ 2。

**二、心智状况（0–11）**
1. 时间定向：年、季、月、日、星期，各 1 分（0–5）；
2. 连续减 7：从 100 开始减 5 次，每次正确 1 分（0–5）；
3. 画图：复制两个相交的五边形，正确 1 分（0–1）。

**总分 = 情景记忆（0–10）+ 心智状况（0–11）= 0–21**，允许出现 0.5 的取值。
        """,
    },
    "en": {
        "cesd_title": "📋 CES-D-10 Depression Self-Test",
        "cesd_content": """
**Instructions**: rate the 10 items for the past week.
0 = rarely or none of the time (<1 day), 1 = some or a little (1–2 days), 2 = occasionally or a moderate amount (3–4 days), 3 = most or all of the time (5–7 days).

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
        "cesd_scoring": """
**Scoring**: sum the 10 items (0–30).
> ⚠️ Items 5 and 8 are reverse-scored (3→0, 2→1, 1→2, 0→3).
        """,
        "cog_title": "🧠 Cognitive Function Self-Test Guide (0–21)",
        "cog_content": """
**I. Episodic memory (0–10)**
1. Ten words are read aloud; immediate recall counts 0–10;
2. The same list is recalled after about 5 minutes, 0–10;
3. Dimension score = (immediate + delayed) / 2.

**II. Mental status (0–11)**
1. Orientation to year, season, month, date and day of week: 1 point each (0–5);
2. Serial 7s from 100, five subtractions: 1 point each (0–5);
3. Copying two intersecting pentagons: 1 point (0–1).

**Total = memory (0–10) + mental status (0–11) = 0–21**, half-point values possible.
        """,
    },
}
