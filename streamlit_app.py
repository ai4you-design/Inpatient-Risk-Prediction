from __future__ import annotations

import sys

import pandas as pd
import streamlit as st

from i18n import BANDS, ERRORS, FIELDS, GUIDES, LBRF_OPTIONS, TEXTS, YES_NO
from logging_utils import log_prediction
from model_io import ArtifactError, load_bundle
from preprocess import InputError, build_matrix, derive_iadl_change, risk_band, validate_inputs

st.set_page_config(page_title="Inpatient Risk Prediction", layout="wide")

FEATURE_LABELS = {
    "doctorm": ("过去一个月门诊就医", "Outpatient visit"),
    "med": ("服用慢性病药物", "Medication use"),
    "lbrf_c_7": ("是否退休（哑变量）", "Retired (dummy)"),
    "doctimm": ("门诊就诊次数", "Outpatient visits"),
    "agey": ("年龄", "Age"),
    "dep": ("抑郁症状（CES-D-10）", "Depressive symptoms"),
    "mobilsev": ("活动困难", "Mobility difficulties"),
    "cogm": ("认知功能", "Cognitive function"),
    "child": ("在世子女数", "Living children"),
    "fcamt": ("子女经济支持", "Support from children"),
    "shlta": ("自评健康", "Self-rated health"),
    "chro": ("慢性病数量", "Chronic diseases"),
    "slpl": ("睡眠时长", "Sleep duration"),
    "visl": ("远视力", "Distance vision"),
    "iadl_change": ("IADL 年均变化率", "Annual IADL change"),
    "atotfa": ("非住房金融资产", "Non-housing assets"),
}

BAND_STYLE = {
    "low": ("#e8f5e9", "#1b5e20"),
    "mid": ("#fff8e1", "#8d6e00"),
    "high": ("#ffebee", "#b71c1c"),
}


def _language_gate() -> str:
    if "lang" not in st.session_state:
        st.session_state.lang = None
    if st.session_state.lang in ("zh", "en"):
        return st.session_state.lang

    col = st.columns([1, 2, 1])[1]
    with col:
        st.markdown("## 🌐 Select Language / 选择语言")
        left, right = st.columns(2)
        if left.button("🇬🇧 English", key="lang_en"):
            st.session_state.lang = "en"
            st.rerun()
        if right.button("🇨🇳 中文", key="lang_zh"):
            st.session_state.lang = "zh"
            st.rerun()
    st.stop()
    return "zh"


@st.cache_resource(show_spinner=False)
def _bundle():
    return load_bundle()


def _field_text(field: str, lang: str) -> dict:
    return FIELDS[field][lang]


def _render_widget(field: str, spec: dict, container, lang: str):
    label = _field_text(field, lang)["label"]
    help_text = _field_text(field, lang)["help"]
    if field in ("doctorm", "med"):
        return container.radio(label, options=[0, 1], index=int(spec["default"]),
                               format_func=lambda v: YES_NO[lang][v], help=help_text)
    if field == "lbrf_c":
        options = list(range(1, 9))
        return container.selectbox(
            label, options=options, index=int(spec["default"]) - 1,
            format_func=lambda c: f"{c}. {LBRF_OPTIONS[lang][c]}", help=help_text,
        )
    cast = float if spec.get("type") == "float" else int
    bounds = dict(
        min_value=cast(spec["min"]),
        max_value=cast(spec["max"]),
        step=cast(spec["step"]),
        value=cast(spec["default"]),
    )
    if spec.get("widget") == "slider":
        return container.slider(label, help=help_text, **bounds)
    return container.number_input(label, help=help_text, **bounds)


def _render_errors(errors, lang: str) -> None:
    st.error(TEXTS[lang]["errors_title"])
    templates = ERRORS[lang]
    for err in errors:
        field = err["field"]
        label = FIELDS.get(field, {}).get(lang, {}).get("label", field)
        text = templates.get(err["reason"], err["reason"]).format(
            field=label,
            min=err.get("min", "?"),
            max=err.get("max", "?"),
            allowed=err.get("allowed", "?"),
        )
        st.markdown(f"- {text}")
    if any(e["field"] == "agey" for e in errors):
        st.markdown(f"- {TEXTS[lang]['age_too_young']}")


def _feature_table(raw: dict, matrix, lang: str) -> pd.DataFrame:
    rows = []
    for idx, name in enumerate(["doctorm", "med", "lbrf_c_7", "doctimm", "agey", "dep",
                                "mobilsev", "cogm", "child", "fcamt", "shlta", "chro",
                                "slpl", "visl", "iadl_change", "atotfa"]):
        zh, en = FEATURE_LABELS[name]
        if name == "lbrf_c_7":
            raw_value = "1" if float(matrix[0, idx]) == 1.0 else "0"
        else:
            value = raw.get(name, "")
            raw_value = f"{value:g}" if isinstance(value, (int, float)) else str(value)
        rows.append({
            TEXTS[lang]["tech_feature_name"]: zh if lang == "zh" else en,
            TEXTS[lang]["tech_original"]: str(raw_value),
            TEXTS[lang]["tech_feature_value"]: f"{float(matrix[0, idx]):.4f}",
        })
    return pd.DataFrame(rows)


def main() -> None:
    lang = _language_gate()
    t = TEXTS[lang]

    try:
        bundle = _bundle()
    except ArtifactError as exc:
        print(f"[irp] artifact error: {exc}", file=sys.stderr)
        st.error(t["artifact_error_title"] + " " + t["artifact_error_body"].format(code=exc.code))
        st.stop()
        return

    cfg = bundle.config
    operating = cfg["operating_points"]
    youden = float(cfg["operating_points"]["youden"])
    inputs_cfg = cfg["inputs"]
    stamp = bundle.stamp

    with st.sidebar:
        st.header("⚙️ Settings")
        new_lang = st.radio(t["select_language"], options=["中文", "English"],
                            index=0 if lang == "zh" else 1, key="lang_switch")
        target = "zh" if new_lang == "中文" else "en"
        if target != lang:
            st.session_state.lang = target
            st.rerun()
        st.divider()
        st.caption(t["version_caption"].format(sha8=stamp["sha256_8"], date=stamp["exported_at"]))
        with st.expander("ℹ️ Model"):
            st.markdown(f"**{t['tech_model']}**")
            st.markdown(t["tech_model_value"])
            st.markdown(f"**{t['tech_band_cuts']}**")
            st.markdown(f"{float(operating['low_max']):.4f} / {float(operating['high_min']):.4f}")
            st.markdown(f"**{t['tech_fingerprint']}**")
            st.code(stamp["sha256_8"], language=None)

    st.title(t["title"])
    st.markdown(t["subtitle"])
    st.info(t["outcome_note"])
    st.caption(t["population"])
    st.caption(t["fill_all"] + " " + t["method_note"])

    dep_cfg, cog_cfg = inputs_cfg["dep"], inputs_cfg["cogm"]

    with st.form("prediction_form"):
        st.subheader(t["sec_basic"])
        left, right = st.columns(2)
        agey = _render_widget("agey", inputs_cfg["agey"], left, lang)
        lbrf_c = _render_widget("lbrf_c", inputs_cfg["lbrf_c"], right, lang)
        st.caption(t["lbrf_note"])

        st.subheader(t["sec_health"])
        cols = st.columns(3)
        shlta = _render_widget("shlta", inputs_cfg["shlta"], cols[0], lang)
        chro = _render_widget("chro", inputs_cfg["chro"], cols[1], lang)
        mobilsev = _render_widget("mobilsev", inputs_cfg["mobilsev"], cols[2], lang)

        cols = st.columns(3)
        visl = _render_widget("visl", inputs_cfg["visl"], cols[0], lang)
        slpl = _render_widget("slpl", inputs_cfg["slpl"], cols[1], lang)
        child = _render_widget("child", inputs_cfg["child"], cols[2], lang)

        dep = _render_widget("dep", dep_cfg, st, lang)
        with st.expander(GUIDES[lang]["cesd_title"]):
            st.markdown(GUIDES[lang]["cesd_content"])
            st.markdown(GUIDES[lang]["cesd_scoring"])
        cogm = _render_widget("cogm", cog_cfg, st, lang)
        with st.expander(GUIDES[lang]["cog_title"]):
            st.markdown(GUIDES[lang]["cog_content"])

        st.subheader(t["sec_care"])
        cols = st.columns(3)
        doctorm = _render_widget("doctorm", inputs_cfg["doctorm"], cols[0], lang)
        med = _render_widget("med", inputs_cfg["med"], cols[1], lang)
        doctimm = _render_widget("doctimm", inputs_cfg["doctimm"], cols[2], lang)

        st.subheader(t["sec_econ"])
        cols = st.columns(2)
        atotfa = _render_widget("atotfa", inputs_cfg["atotfa"], cols[0], lang)
        fcamt = _render_widget("fcamt", inputs_cfg["fcamt"], cols[1], lang)

        st.subheader(t["sec_iadl"])
        cols = st.columns(2)
        iadl_now = _render_widget("iadl_now", inputs_cfg["iadl_now"], cols[0], lang)
        iadl_prev = _render_widget("iadl_prev", inputs_cfg["iadl_prev"], cols[1], lang)

        submitted = st.form_submit_button(t["predict"], type="primary")

    if submitted:
        raw = {
            "agey": agey, "lbrf_c": lbrf_c, "shlta": shlta, "chro": chro,
            "mobilsev": mobilsev, "visl": visl, "slpl": slpl, "child": child,
            "dep": dep, "cogm": cogm, "doctorm": doctorm, "med": med,
            "doctimm": doctimm, "atotfa": atotfa, "fcamt": fcamt,
            "iadl_now": iadl_now, "iadl_prev": iadl_prev,
        }
        errors = validate_inputs(raw, inputs_cfg)
        if errors:
            _render_errors(errors, lang)
        else:
            with st.spinner(t["processing"]):
                try:
                    raw["iadl_change"] = derive_iadl_change(raw["iadl_now"], raw["iadl_prev"])
                    matrix = build_matrix(raw, bundle.params)
                except InputError as exc:
                    _render_errors(exc.errors, lang)
                    matrix = None
                if matrix is not None:
                    try:
                        prob = float(bundle.model.predict_proba(matrix)[0, 1])
                    except Exception as exc:
                        print(f"[irp] predict failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                        st.error(t["predict_error"])
                        prob = None
                if matrix is not None and prob is not None:
                    band = risk_band(prob, operating)
                    log_prediction({
                        "model": cfg["model"]["artifact"],
                        "sha256_8": stamp["sha256_8"],
                        "prob": round(prob, 6),
                        "band": band,
                        "inputs": {k: raw[k] for k in (
                            "agey", "lbrf_c", "shlta", "chro", "mobilsev", "visl", "slpl",
                            "child", "dep", "cogm", "doctorm", "med", "doctimm", "atotfa",
                            "fcamt", "iadl_change")},
                    })
                    _render_result(prob, band, raw, matrix, cfg, operating, youden, stamp, lang)


def _render_result(prob, band, raw, matrix, cfg, operating, youden, stamp, lang) -> None:
    t = TEXTS[lang]
    band_info = BANDS[band][lang]
    background, foreground = BAND_STYLE[band]

    st.subheader(t["result_title"])
    left, middle, right = st.columns(3)
    left.metric(t["probability"], f"{prob * 100:.2f}%")
    middle.metric(t["band_label"], band_info["name"])
    prevalence = float(cfg["prevalence"])
    right.metric(t["baseline_label"], f"{prevalence * 100:.2f}%")

    st.markdown(
        f"<div style='background:{background};color:{foreground};padding:18px 20px;"
        f"border-radius:12px;border-left:10px solid {foreground};margin:8px 0 12px 0;'>"
        f"<b style='font-size:1.35em;'>{band_info['name']}</b><br>{band_info['desc']}</div>",
        unsafe_allow_html=True,
    )
    if prob > 0:
        st.caption(t["multiples_note"].format(times=prob / prevalence) + " " + t["absolute_note"])
    else:
        st.caption(t["absolute_note"])

    with st.expander(t["tech_title"]):
        st.markdown(f"**{t['tech_model']}** — {t['tech_model_value']}")
        st.markdown(f"**{t['tech_fingerprint']}**: `{stamp['sha256_8']}`")
        st.markdown(f"**{t['tech_exported']}**: {stamp['exported_at']}")
        st.markdown(
            f"**{t['tech_band_cuts']}**: low < {float(operating['low_max']):.4f} ≤ "
            f"intermediate < {float(operating['high_min']):.4f} ≤ high"
        )
        st.markdown(f"**{t['tech_youden']}**: {youden:.4f}")
        st.markdown(f"**{t['tech_iadl']}**: {raw['iadl_change']:.4f}")
        st.markdown(f"**{t['tech_features']}**")
        st.dataframe(_feature_table(raw, matrix, lang), hide_index=True)

    st.divider()
    st.markdown(
        "<div style='font-size:1.05em;border:3px solid #FF0000;padding:18px;"
        "background-color:#FFF0F0;border-radius:10px;'>"
        f"<b>{t['disclaimer']}</b></div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
