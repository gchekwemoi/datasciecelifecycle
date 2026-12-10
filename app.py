"""Streamlit decision-support prototype for financial exclusion in Uganda (B38630, B38626)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "B38630_B38626_recommended_model.pkl"
NLP_SUMMARY_PATH = BASE_DIR / "Supporting files" / "nlp_theme_summary.json"

UGANDA_WEIGHTED_EXCLUSION_PCT = 27.17
NFIS_II_TARGET_EXCLUSION_PCT = 15.00


def build_single_design_row(profile: dict, bundle: dict) -> pd.DataFrame:
    """Transform a raw respondent profile dict into the M2b design matrix row."""
    prep = bundle["preprocessor_params"]
    age_dec = (float(profile["age"]) - float(prep["age_mean"])) / 10.0
    educ = float(profile["educ_clean"])
    female_bin = float(profile["female_bin"])
    rural_bin = float(profile["rural_bin"])
    owns_phone = float(profile["owns_phone"])

    row = {
        "const": 1.0,
        "age_dec": age_dec,
        "age_dec_sq": age_dec ** 2,
        "female_bin": female_bin,
        "rural_bin": rural_bin,
        "educ_secondary": float(educ == 2.0),
        "educ_tertiary": float(educ == 3.0),
        "inc_q": float(profile["inc_q_clean"]),
        "in_workforce": float(profile["in_workforce"]),
        "owns_phone": owns_phone,
        "has_smartphone": float(owns_phone == 1.0 and profile["phone_type_clean"] == "smartphone"),
        "reads_sms": float(owns_phone == 1.0 and profile["reads_sms_clean"] == "yes"),
        "scam_exposed": float(owns_phone == 1.0 and profile["scam_exposed_clean"] == "yes"),
        "internet_use": float(profile["internet_use_bin"]),
        "has_national_id": float(profile["has_national_id"]),
        "emergency_diff": float(profile["emergency_fund_diff"]),
        "weather_shock": float(profile["weather_shock"]),
        "received_wages": float(profile["received_wages"]),
        "received_ag_pay": float(profile["received_ag_pay"]),
        "country_COD": float(profile["economycode"] == "COD"),
        "country_ETH": float(profile["economycode"] == "ETH"),
        "country_KEN": float(profile["economycode"] == "KEN"),
        "country_TZA": float(profile["economycode"] == "TZA"),
        "female_x_rural": female_bin * rural_bin,
    }
    return pd.DataFrame([row])[bundle["feature_names"]]


def score_respondent(profile: dict, bundle: dict) -> tuple[float, float, float]:
    """Return predicted exclusion probability and delta-method 95% CI (prob, ci_low, ci_high)."""
    x_df = build_single_design_row(profile, bundle)
    res = bundle["statsmodels_result"]
    xv = x_df.iloc[0].to_numpy(dtype=float)
    eta = float(xv @ res.params.to_numpy(dtype=float))
    cov = res.cov_params().to_numpy(dtype=float)
    se_eta = float(np.sqrt(max(float(xv @ cov @ xv), 0.0)))
    prob = float(1.0 / (1.0 + np.exp(-eta)))
    ci_lo = float(1.0 / (1.0 + np.exp(-(eta - 1.96 * se_eta))))
    ci_hi = float(1.0 / (1.0 + np.exp(-(eta + 1.96 * se_eta))))
    return prob, ci_lo, ci_hi


def build_recommendations(profile: dict, prob: float, threshold: float) -> list[dict]:
    """Generate profile-specific actions grounded in Part B Odds Ratios and Part C NLP themes."""
    recs: list[dict] = []

    if profile["owns_phone"] == 0:
        recs.append({
            "priority": "High",
            "lever": "Basic handset and agent-assisted onboarding",
            "evidence": "Phone ownership cuts exclusion odds by 74% (OR = 0.256, AME = -17.15 pp); 42.5% of Ugandan press docs cover agent access.",
            "action": "Route this citizen through USSD or shared-agent registration and handset micro-financing.",
        })
    elif profile["internet_use_bin"] == 0 or profile["reads_sms_clean"] == "no":
        recs.append({
            "priority": "Medium",
            "lever": "USSD / voice-assisted digital literacy",
            "evidence": "Reading SMS lowers exclusion odds (OR = 0.661, AME = -5.21 pp), and internet use cuts odds further (OR = 0.462).",
            "action": "Offer local-language USSD menus and assisted agent onboarding instead of smartphone-only apps.",
        })

    if profile["has_national_id"] == 0:
        recs.append({
            "priority": "High",
            "lever": "Tiered KYC and NIRA national ID registration",
            "evidence": "Holding a national ID reduces exclusion odds by 39% (OR = 0.605, AME = -6.33 pp); 52.53% of unbanked Ugandans and 59.4% of media docs cite ID/KYC regulation.",
            "action": "Apply Bank of Uganda low-value tiered KYC limits while scheduling NIRA ID outreach.",
        })

    if profile["female_bin"] == 1 and profile["rural_bin"] == 1:
        recs.append({
            "priority": "High",
            "lever": "Rural women agent and savings-group linkage",
            "evidence": "Rural residence compounds female exclusion (female x rural OR = 1.900, AME = +8.08 pp); 34.17% of unbanked Ugandans cite agent distance.",
            "action": "Prioritise female village mobile money agents and link local VSLAs to digital group wallets.",
        })

    if profile["age"] <= 24 or profile["age"] >= 65:
        recs.append({
            "priority": "Medium",
            "lever": "Life-cycle onboarding and fraud protection",
            "evidence": "Uganda exclusion follows a U-shape (25.41% for ages 15-24 and 28.57% for 65+); 31.16% cite security worries and 45.9% of press docs cover fraud/scams.",
            "action": "Pair youth/senior onboarding with clear PIN-safety briefings and zero-fee starter transfers.",
        })

    if profile["received_wages"] == 0 and profile["received_ag_pay"] == 0:
        recs.append({
            "priority": "Medium",
            "lever": "Digital agricultural and wage payment rails",
            "evidence": "Formal wage receipt (OR = 0.568) and agricultural payments (OR = 0.708) significantly reduce exclusion; 48.1% of media articles cover fees and levies.",
            "action": "Incentivise produce buyers and cooperatives to disburse payments into zero-fee mobile wallets.",
        })

    if not recs:
        status_note = "above" if prob >= threshold else "below"
        recs.append({
            "priority": "Low",
            "lever": "Usage deepening and consumer protection",
            "evidence": f"Predicted exclusion risk ({prob*100:.1f}%) sits {status_note} the {threshold*100:.0f}% screening threshold with core phone and ID prerequisites met.",
            "action": "Focus on active savings, merchant QR payments, and transparent tariff alerts.",
        })

    return recs


@st.cache_resource
def load_model_bundle() -> dict:
    with MODEL_PATH.open("rb") as fh:
        return pickle.load(fh)


@st.cache_data
def load_nlp_summary() -> dict:
    if NLP_SUMMARY_PATH.exists():
        return json.loads(NLP_SUMMARY_PATH.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    st.set_page_config(page_title="Uganda financial inclusion decision support", layout="wide")
    bundle = load_model_bundle()
    nlp_summary = load_nlp_summary()
    threshold = float(bundle["tuned_threshold"])

    st.title("Uganda financial exclusion risk and decision support")
    st.caption(
        f"Group B38630 & B38626 | Active model: {bundle['model_name']} | "
        f"Screening threshold: {threshold:.2f} | NFIS II 2028 target: 85% inclusion (15% exclusion)"
    )

    tab_predict, tab_nlp = st.tabs(["Risk screening and recommendations", "NLP media themes and monitoring"])

    with tab_predict:
        col_in, col_out = st.columns([1.15, 1.35], gap="large")

        with col_in:
            st.subheader("Adult profile inputs")
            c1, c2 = st.columns(2)
            with c1:
                country = st.selectbox("Country", ["UGA", "KEN", "TZA", "COD", "ETH"], index=0)
                age = st.slider("Age (years)", min_value=15, max_value=95, value=24)
                gender_lbl = st.radio("Gender", ["Female", "Male"], horizontal=True, index=0)
                residence_lbl = st.radio("Residence", ["Rural", "Urban"], horizontal=True, index=0)
                educ_lbl = st.selectbox("Education completed", ["Primary or less", "Secondary", "Tertiary+"], index=0)
                inc_q = st.slider("Household income quintile (1=poorest, 5=richest)", min_value=1, max_value=5, value=2)
                in_wf_lbl = st.checkbox("In the workforce", value=True)
                has_id_lbl = st.checkbox("Holds foundational national ID", value=False)
            with c2:
                owns_phone_lbl = st.checkbox("Owns a mobile phone", value=True)
                if owns_phone_lbl:
                    phone_type_lbl = st.selectbox("Phone type", ["basic_phone", "smartphone"], index=0)
                    reads_sms_lbl = st.radio("Can read SMS", ["yes", "no"], horizontal=True, index=0)
                    scam_lbl = st.radio("Received scam call or SMS", ["no", "yes"], horizontal=True, index=0)
                else:
                    phone_type_lbl = "no_phone"
                    reads_sms_lbl = "no_phone"
                    scam_lbl = "no_phone"
                internet_lbl = st.checkbox("Used internet in past 3 months", value=False)
                emerg_lbl = st.selectbox("Emergency funds difficulty", ["Very difficult", "Somewhat difficult", "Not difficult"], index=0)
                weather_lbl = st.checkbox("Experienced recent severe weather shock", value=False)
                wage_lbl = st.checkbox("Received wage payment", value=False)
                ag_lbl = st.checkbox("Received agricultural payment", value=False)

        educ_map = {"Primary or less": 1.0, "Secondary": 2.0, "Tertiary+": 3.0}
        emerg_map = {"Very difficult": 3.0, "Somewhat difficult": 2.0, "Not difficult": 1.0}

        profile = {
            "economycode": country,
            "age": int(age),
            "female_bin": 1 if gender_lbl == "Female" else 0,
            "rural_bin": 1 if residence_lbl == "Rural" else 0,
            "educ_clean": educ_map[educ_lbl],
            "inc_q_clean": float(inc_q),
            "in_workforce": 1 if in_wf_lbl else 0,
            "owns_phone": 1 if owns_phone_lbl else 0,
            "phone_type_clean": phone_type_lbl,
            "reads_sms_clean": reads_sms_lbl,
            "scam_exposed_clean": scam_lbl,
            "internet_use_bin": 1 if internet_lbl else 0,
            "has_national_id": 1 if has_id_lbl else 0,
            "emergency_fund_diff": emerg_map[emerg_lbl],
            "weather_shock": 1 if weather_lbl else 0,
            "received_wages": 1 if wage_lbl else 0,
            "received_ag_pay": 1 if ag_lbl else 0,
        }

        prob, ci_lo, ci_hi = score_respondent(profile, bundle)
        flagged = prob >= threshold

        with col_out:
            st.subheader("Prediction output")
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted exclusion risk", f"{prob*100:.1f}%", delta=f"{prob*100 - UGANDA_WEIGHTED_EXCLUSION_PCT:+.1f} pp vs UGA avg")
            m2.metric("95% confidence interval", f"[{ci_lo*100:.1f}%, {ci_hi*100:.1f}%]")
            m3.metric("Classification (th=0.38)", "High risk (Excluded)" if flagged else "Lower risk (Included)")

            st.progress(min(max(prob, 0.0), 1.0))
            st.caption(
                f"Benchmark reference: Uganda national weighted exclusion is {UGANDA_WEIGHTED_EXCLUSION_PCT:.2f}%, "
                f"and NFIS II targets {NFIS_II_TARGET_EXCLUSION_PCT:.1f}% exclusion (85% inclusion) by 2028."
            )

            st.subheader("Recommendation panel")
            recs = build_recommendations(profile, prob, threshold)
            for item in recs:
                st.info(f"[{item['priority']} priority] {item['lever']}: {item['action']}\n\nEvidence: {item['evidence']}")

    with tab_nlp:
        st.subheader("Uganda press themes and Findex 2024 barrier linkage")
        if nlp_summary:
            clusters = pd.DataFrame(nlp_summary.get("clusters", []))
            if not clusters.empty:
                clusters_disp = clusters.copy()
                clusters_disp["top_terms"] = clusters_disp["top_terms"].apply(lambda x: ", ".join(x))
                st.dataframe(clusters_disp, width="stretch", hide_index=True)

            linkage = pd.DataFrame(nlp_summary.get("theme_linkage", []))
            if not linkage.empty:
                st.subheader("Media share vs Uganda Findex self-reported barriers")
                st.dataframe(linkage, width="stretch", hide_index=True)
                chart_df = linkage.set_index("theme")[["media_share_pct", "findex_share_pct"]]
                chart_df.columns = ["Ugandan press (%)", "Uganda Findex barrier (%)"]
                st.bar_chart(chart_df)

        st.subheader("Production monitoring plan")
        mon_df = pd.DataFrame([
            {"Signal": "Covariate drift (PSI)", "Threshold": "PSI > 0.20 warning; > 0.25 retrain", "Cadence": "Quarterly", "Owner": "BoU / MoFPED analytics"},
            {"Signal": "Prediction drift", "Threshold": "Flagged rate shifts > 5 pp vs 0.38 baseline", "Cadence": "Quarterly", "Owner": "Data science team"},
            {"Signal": "Uganda validation ROC-AUC", "Threshold": "AUC < 0.72 triggers model review", "Cadence": "Per survey wave", "Owner": "BoU / FSD Uganda"},
            {"Signal": "Calibration error (ECE)", "Threshold": "ECE > 0.06 triggers recalibration", "Cadence": "Per survey wave", "Owner": "Model risk officer"},
        ])
        st.dataframe(mon_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
