"""Streamlit UI for the Smart Fake News Detection System."""

from __future__ import annotations

import os
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

SAMPLES = {
    "Real Journalism": {
        "title": "Central Bank Holds Benchmark Interest Rate Steady Amid Cooling Services Inflation",
        "text": (
            "Monetary policymakers voted 10 to 2 on Wednesday to leave the benchmark overnight "
            "rate unchanged at 4.25 percent, citing gradual moderation in shelter and services "
            "inflation alongside steady payroll growth. According to the central bank's quarterly "
            "statement, future rate decisions will remain dependent on labor and consumer price data."
        ),
    },
    "Fake Clickbait": {
        "title": "SHOCKING LEAK: Miracle Lemon Mixture Melts All Disease Overnight—Big Pharma Panics!!",
        "text": (
            "BREAKING!! Whistleblowers just EXPOSED an urgent cover-up that the mainstream media "
            "is hiding from you! A banned doctor revealed a secret kitchen recipe 100% guaranteed "
            "to cure chronic illness in 48 hours without hospitals. They don't want you to know "
            "this—wake up and share before they delete it!!"
        ),
    },
    "Subtle Misinformation": {
        "title": "Draft Regulatory Memo Suggests Transit Buses Will Require Domestic Passports",
        "text": (
            "According to an unconfirmed internal circular cited by commentary blogs on Tuesday, "
            "intercity bus carriers could soon be mandated to verify federal passports before "
            "boarding regional passengers. Neither the transportation department nor major bus "
            "operators listed any rulemaking notice in the federal register, though commentators "
            "claimed implementation would begin quietly before year-end."
        ),
    },
}

st.set_page_config(
    page_title="Smart Fake News Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .verdict-card {
        padding: 1.15rem 1.4rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .verdict-real {
        background-color: rgba(16, 185, 129, 0.12);
        border-left-color: #10b981;
    }
    .verdict-fake {
        background-color: rgba(239, 68, 68, 0.12);
        border-left-color: #ef4444;
    }
    .verdict-uncertain {
        background-color: rgba(245, 158, 11, 0.14);
        border-left-color: #f59e0b;
    }
    .cue-pill-fake {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        margin: 0.15rem;
        border-radius: 999px;
        background-color: rgba(239, 68, 68, 0.16);
        color: #f87171;
        font-size: 0.84rem;
        font-weight: 600;
    }
    .cue-pill-real {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        margin: 0.15rem;
        border-radius: 999px;
        background-color: rgba(16, 185, 129, 0.16);
        color: #34d399;
        font-size: 0.84rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_request(
    method: str,
    api_url: str,
    endpoint: str,
    timeout: int = 20,
    **kwargs: Any,
) -> tuple[dict[str, Any] | None, str | None]:
    url = f"{api_url.rstrip('/')}{endpoint}"
    try:
        resp = requests.request(method, url, timeout=timeout, **kwargs)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            return None, f"API Error ({resp.status_code}): {detail}"
        return resp.json(), None
    except requests.ConnectionError:
        return (
            None,
            f"Cannot connect to FastAPI backend at {api_url}. Start the backend first.",
        )
    except requests.Timeout:
        return None, "Request to FastAPI backend timed out."
    except Exception as exc:
        return None, f"Unexpected request error: {exc}"


def render_verdict_card(result: dict[str, Any]) -> None:
    verdict = result["verdict"]
    if verdict == "LIKELY REAL":
        css_class = "verdict-real"
        emoji = "✅"
    elif verdict == "LIKELY FAKE":
        css_class = "verdict-fake"
        emoji = "🚨"
    else:
        css_class = "verdict-uncertain"
        emoji = "⚠️"

    conf_pct = result["confidence"] * 100
    fake_pct = result["fake_probability"] * 100
    real_pct = result["real_probability"] * 100

    st.markdown(
        f"""
        <div class="verdict-card {css_class}">
            <h3 style="margin:0 0 0.35rem 0;">{emoji} Verdict: {verdict}</h3>
            <p style="margin:0; font-size:0.98rem;">
                <strong>Binary Label:</strong> {result['prediction']} &nbsp;|&nbsp;
                <strong>Confidence:</strong> {conf_pct:.1f}% &nbsp;|&nbsp;
                <strong>Risk Level:</strong> {result['risk_level']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.caption(f"Credible / Real Probability: **{real_pct:.1f}%**")
        st.progress(min(max(result["real_probability"], 0.0), 1.0))
    with col2:
        st.caption(f"Fake / Misinformation Probability: **{fake_pct:.1f}%**")
        st.progress(min(max(result["fake_probability"], 0.0), 1.0))

    for warning in result.get("warnings", []):
        st.warning(warning)


def render_explanation(result: dict[str, Any]) -> None:
    st.subheader("Explainability & Linguistic Signals")

    exp = result.get("explanation", {})
    top_contribs = exp.get("top_contributions", [])

    if top_contribs:
        df_contrib = pd.DataFrame(top_contribs)
        chart = (
            alt.Chart(df_contrib)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("contribution:Q", title="Contribution (+ pushes FAKE, - pushes REAL)"),
                y=alt.Y("feature:N", sort="-x", title="Feature / N-gram"),
                color=alt.condition(
                    alt.datum.contribution > 0,
                    alt.value("#ef4444"),
                    alt.value("#10b981"),
                ),
                tooltip=["feature", "contribution", "direction"],
            )
            .properties(height=min(360, max(180, len(df_contrib) * 26)))
        )
        st.altair_chart(chart, use_container_width=True)
    else:
        st.info("No strong n-gram weights matched in the vocabulary for this short text.")

    cues = result.get("matched_cues", {})
    cue_col1, cue_col2 = st.columns(2)
    with cue_col1:
        st.markdown("**Sensational / Clickbait Cues Detected**")
        sens = cues.get("sensational_cues", [])
        if sens:
            pills = "".join(f'<span class="cue-pill-fake">{c}</span>' for c in sens)
            st.markdown(pills, unsafe_allow_html=True)
        else:
            st.caption("None detected.")
    with cue_col2:
        st.markdown("**Attribution / Credibility Cues Detected**")
        cred = cues.get("credibility_cues", [])
        if cred:
            pills = "".join(f'<span class="cue-pill-real">{c}</span>' for c in cred)
            st.markdown(pills, unsafe_allow_html=True)
        else:
            st.caption("None detected.")

    signals = result.get("stylistic_signals", {})
    if signals:
        st.markdown("**Stylistic & Readability Metrics**")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Word Count", int(signals.get("word_count", 0)))
        m2.metric("CAPS Word Ratio", f"{signals.get('caps_word_ratio', 0) * 100:.1f}%")
        m3.metric("Exclamation Rate", f"{signals.get('exclamation_density', 0):.2f}%")
        m4.metric("Avg Sentence Len", f"{signals.get('avg_sentence_len', 0):.1f} w")
        m5.metric("Lexical Diversity", f"{signals.get('lexical_diversity', 0):.2f}")


def render_sidebar() -> str:
    with st.sidebar:
        st.title("🛡️ Smart Fake News Detector")
        st.caption("Python • FastAPI • Scikit-Learn • Streamlit")

        api_url = st.text_input("FastAPI Backend URL", value=DEFAULT_API_URL)
        health, err = api_request("GET", api_url, "/health", timeout=4)
        if health:
            st.success(
                f"API Online • {health.get('dataset_size', '?')} training articles",
                icon="🟢",
            )
            st.caption(f"Model: `{health.get('model_name', 'Unknown')}`")
        else:
            st.error("API Offline", icon="🔴")
            st.caption(err)

        st.divider()
        st.markdown(
            """
            **How It Works**
            1. **TF-IDF N-Grams** capture vocabulary & phrasing patterns (1–2 word phrases).
            2. **Linguistic Signals** measure ALL-CAPS usage, punctuation intensity, sensational triggers, and source attribution cues.
            3. **Explainable Classifier** scores credibility and reveals which exact words pushed the prediction.
            """
        )
        st.info(
            "Automated predictions assist verification and should be paired with primary-source fact checking."
        )
    return api_url


def tab_single_analyzer(api_url: str) -> None:
    st.header("Analyze News Article or URL")

    if "article_title" not in st.session_state:
        st.session_state["article_title"] = ""
    if "article_text" not in st.session_state:
        st.session_state["article_text"] = ""
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None

    mode = st.radio(
        "Input Source",
        options=["Paste Headline & Article Text", "Fetch from Public URL"],
        horizontal=True,
    )

    if mode == "Paste Headline & Article Text":
        st.caption("Load a quick sample or paste your own article:")
        s_cols = st.columns(len(SAMPLES) + 1)
        for idx, (label, sample) in enumerate(SAMPLES.items()):
            if s_cols[idx].button(f"Load: {label}", use_container_width=True):
                st.session_state["article_title"] = sample["title"]
                st.session_state["article_text"] = sample["text"]
                st.session_state["last_result"] = None
        if s_cols[-1].button("Clear", use_container_width=True):
            st.session_state["article_title"] = ""
            st.session_state["article_text"] = ""
            st.session_state["last_result"] = None

        with st.form("text_analyze_form"):
            title_input = st.text_input(
                "Headline (Optional)",
                key="article_title",
                placeholder="Enter the news headline...",
            )
            text_input = st.text_area(
                "Article Body / Claim Text",
                key="article_text",
                height=210,
                placeholder="Paste the news article paragraphs or social media claim here...",
            )
            submitted = st.form_submit_button("Analyze Credibility", type="primary")

        if submitted:
            if not text_input.strip():
                st.error("Please enter article body text to analyze.")
            else:
                with st.spinner("Analyzing text with FastAPI ML engine..."):
                    res, err = api_request(
                        "POST",
                        api_url,
                        "/api/v1/predict",
                        json={"title": title_input, "text": text_input, "save_history": True},
                    )
                if err:
                    st.error(err)
                else:
                    st.session_state["last_result"] = res

    else:
        with st.form("url_analyze_form"):
            url_input = st.text_input(
                "Public Article URL",
                placeholder="https://www.example.com/news/article-title",
            )
            url_submitted = st.form_submit_button("Fetch & Analyze URL", type="primary")

        if url_submitted:
            if not url_input.strip():
                st.error("Please enter a valid http:// or https:// URL.")
            else:
                with st.spinner("Fetching webpage and extracting article content..."):
                    res, err = api_request(
                        "POST",
                        api_url,
                        "/api/v1/predict-url",
                        timeout=25,
                        json={"url": url_input.strip(), "save_history": True},
                    )
                if err:
                    st.error(err)
                else:
                    st.session_state["last_result"] = res

    result = st.session_state.get("last_result")
    if result:
        st.divider()
        if "extracted_title" in result:
            st.subheader(result["extracted_title"] or "Extracted Article")
            st.caption(f"Source Domain: `{result.get('domain', 'unknown')}`")
            with st.expander("View Extracted Article Text"):
                st.write(result.get("extracted_text", ""))

        render_verdict_card(result)
        render_explanation(result)

        record_id = result.get("record_id")
        if record_id is not None:
            st.divider()
            st.caption(f"Saved to history as Record #{record_id}. Was this prediction accurate?")
            fb1, fb2, _ = st.columns([1, 1, 4])
            if fb1.button("👍 Confirm REAL", key=f"fb_real_{record_id}"):
                _, fb_err = api_request(
                    "POST",
                    api_url,
                    f"/api/v1/history/{record_id}/feedback",
                    json={"user_label": "REAL", "note": "Verified in analyzer"},
                )
                if fb_err:
                    st.error(fb_err)
                else:
                    st.success("Feedback saved: Marked as REAL.")
            if fb2.button("👎 Confirm FAKE", key=f"fb_fake_{record_id}"):
                _, fb_err = api_request(
                    "POST",
                    api_url,
                    f"/api/v1/history/{record_id}/feedback",
                    json={"user_label": "FAKE", "note": "Verified in analyzer"},
                )
                if fb_err:
                    st.error(fb_err)
                else:
                    st.success("Feedback saved: Marked as FAKE.")


def tab_batch_analyzer(api_url: str) -> None:
    st.header("Batch CSV Analyzer")
    st.write("Upload a CSV file containing news headlines and article texts (up to 500 rows).")

    sample_csv = pd.DataFrame(
        [
            {"title": SAMPLES["Real Journalism"]["title"], "text": SAMPLES["Real Journalism"]["text"]},
            {"title": SAMPLES["Fake Clickbait"]["title"], "text": SAMPLES["Fake Clickbait"]["text"]},
            {
                "title": SAMPLES["Subtle Misinformation"]["title"],
                "text": SAMPLES["Subtle Misinformation"]["text"],
            },
        ]
    ).to_csv(index=False)

    st.download_button(
        "Download Sample CSV Template",
        data=sample_csv,
        file_name="sample_news_batch.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload News CSV", type=["csv"])
    if uploaded is not None:
        try:
            preview_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")
            return

        st.write(f"Loaded **{len(preview_df)}** rows with columns: `{list(preview_df.columns)}`")
        col1, col2 = st.columns(2)
        text_col = col1.selectbox(
            "Text Column (Required)",
            options=list(preview_df.columns),
            index=list(preview_df.columns).index("text") if "text" in preview_df.columns else 0,
        )
        title_options = ["(None)"] + list(preview_df.columns)
        default_title_idx = (
            title_options.index("title") if "title" in preview_df.columns else 0
        )
        title_col = col2.selectbox("Title Column (Optional)", options=title_options, index=default_title_idx)

        if st.button("Run Batch Analysis", type="primary"):
            uploaded.seek(0)
            files = {"file": (uploaded.name, uploaded.getvalue(), "text/csv")}
            params = {
                "text_column": text_col,
                "title_column": "" if title_col == "(None)" else title_col,
            }
            with st.spinner("Running batch inference..."):
                res, err = api_request(
                    "POST",
                    api_url,
                    "/api/v1/predict-csv",
                    timeout=60,
                    files=files,
                    params=params,
                )
            if err:
                st.error(err)
            elif res:
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Articles", res["total"])
                k2.metric("Likely Real", res["real_count"])
                k3.metric("Likely Fake", res["fake_count"])
                k4.metric("Uncertain", res["uncertain_count"])

                results_df = pd.DataFrame(res["results"])
                verdict_counts = (
                    results_df["verdict"].value_counts().reset_index()
                )
                verdict_counts.columns = ["verdict", "count"]
                chart = (
                    alt.Chart(verdict_counts)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("verdict:N", title="Verdict"),
                        y=alt.Y("count:Q", title="Articles"),
                        color=alt.Color(
                            "verdict:N",
                            scale=alt.Scale(
                                domain=["LIKELY REAL", "UNCERTAIN", "LIKELY FAKE"],
                                range=["#10b981", "#f59e0b", "#ef4444"],
                            ),
                        ),
                    )
                    .properties(height=240)
                )
                st.altair_chart(chart, use_container_width=True)
                st.dataframe(results_df, use_container_width=True, hide_index=True)

                st.download_button(
                    "Download Predictions CSV",
                    data=results_df.to_csv(index=False),
                    file_name="fake_news_predictions.csv",
                    mime="text/csv",
                )


def tab_model_insights(api_url: str) -> None:
    st.header("Model Performance & Explainability Insights")

    info, err = api_request("GET", api_url, "/api/v1/model-info")
    if err or not info:
        st.error(err or "Unable to fetch model metrics.")
        return

    pm = info["primary_metrics"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Test Accuracy", f"{pm['accuracy'] * 100:.1f}%")
    c2.metric("Precision", f"{pm['precision'] * 100:.1f}%")
    c3.metric("Recall", f"{pm['recall'] * 100:.1f}%")
    c4.metric("F1 Score", f"{pm['f1_score'] * 100:.1f}%")
    c5.metric("5-Fold CV F1", f"{pm.get('cv_f1_mean', 0) * 100:.1f}%")

    st.caption(
        f"Dataset: **{info['dataset_size']}** articles "
        f"({info['class_distribution']['REAL']} REAL, {info['class_distribution']['FAKE']} FAKE) • "
        f"**{info['total_features']}** combined TF-IDF & linguistic features • "
        f"Last trained: `{info['trained_at']}`"
    )

    left, right = st.columns([1, 2])
    with left:
        st.subheader("Confusion Matrix")
        cm = pm["confusion_matrix"]
        cm_rows = [
            {"Actual": "REAL", "Predicted": "REAL", "Count": cm[0][0]},
            {"Actual": "REAL", "Predicted": "FAKE", "Count": cm[0][1]},
            {"Actual": "FAKE", "Predicted": "REAL", "Count": cm[1][0]},
            {"Actual": "FAKE", "Predicted": "FAKE", "Count": cm[1][1]},
        ]
        cm_df = pd.DataFrame(cm_rows)
        heatmap = (
            alt.Chart(cm_df)
            .mark_rect()
            .encode(
                x=alt.X("Predicted:N"),
                y=alt.Y("Actual:N"),
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")),
                tooltip=["Actual", "Predicted", "Count"],
            )
            .properties(height=230)
        )
        text = heatmap.mark_text(fontSize=16, fontWeight="bold").encode(
            text="Count:Q",
            color=alt.value("white"),
        )
        st.altair_chart(heatmap + text, use_container_width=True)

    with right:
        st.subheader("Classifier Benchmark Comparison")
        bench_df = pd.DataFrame(info["benchmarks"])[
            ["model", "accuracy", "precision", "recall", "f1_score", "roc_auc"]
        ]
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

    ind_col1, ind_col2 = st.columns(2)
    with ind_col1:
        st.subheader("Top Global FAKE Indicators")
        st.dataframe(
            pd.DataFrame(info["top_fake_indicators"]),
            use_container_width=True,
            hide_index=True,
        )
    with ind_col2:
        st.subheader("Top Global REAL Indicators")
        st.dataframe(
            pd.DataFrame(info["top_real_indicators"]),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.subheader("Retrain Model")
    include_fb = st.checkbox(
        "Include human-verified feedback records from history during retraining",
        value=True,
    )
    if st.button("Retrain Pipeline Now"):
        with st.spinner("Training model and recomputing benchmarks..."):
            retrain_res, r_err = api_request(
                "POST",
                api_url,
                "/api/v1/retrain",
                timeout=60,
                json={"include_feedback": include_fb},
            )
        if r_err:
            st.error(r_err)
        else:
            st.success(
                f"Model retrained! Incorporated {retrain_res['feedback_samples_used']} feedback samples."
            )
            st.rerun()


def tab_history_feedback(api_url: str) -> None:
    st.header("Prediction History & Feedback")

    top_c1, top_c2 = st.columns([3, 1])
    search_query = top_c1.text_input("Search history by headline or snippet", value="")
    if top_c2.button("Refresh History", use_container_width=True):
        st.rerun()

    hist, err = api_request(
        "GET",
        api_url,
        "/api/v1/history",
        params={"limit": 100, "search": search_query or None},
    )
    if err or not hist:
        st.error(err or "Failed to load history.")
        return

    stats = hist["stats"]
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Total Analyzed", stats["total"])
    s2.metric("Likely Real", stats["real_count"])
    s3.metric("Likely Fake", stats["fake_count"])
    s4.metric("Uncertain", stats["uncertain_count"])
    s5.metric("Feedback Labels", stats["feedback_count"])

    items = hist["items"]
    if not items:
        st.info("No prediction history yet. Analyze an article in the first tab to populate history.")
        return

    hist_df = pd.DataFrame(items)[
        [
            "id",
            "created_at",
            "source_type",
            "title",
            "verdict",
            "confidence",
            "user_feedback",
            "text_preview",
        ]
    ]
    st.dataframe(hist_df, use_container_width=True, hide_index=True)

    st.subheader("Manage Record / Submit Feedback")
    record_ids = [item["id"] for item in items]
    selected_id = st.selectbox("Select Record ID", options=record_ids)

    f1, f2, f3 = st.columns([1, 2, 1])
    fb_label = f1.selectbox("Verified True Label", options=["REAL", "FAKE"])
    fb_note = f2.text_input("Optional Reviewer Note", placeholder="e.g., Confirmed via official press release")
    if f3.button("Save Feedback", type="primary", use_container_width=True):
        _, fb_err = api_request(
            "POST",
            api_url,
            f"/api/v1/history/{selected_id}/feedback",
            json={"user_label": fb_label, "note": fb_note or None},
        )
        if fb_err:
            st.error(fb_err)
        else:
            st.success(f"Feedback saved for record #{selected_id}.")
            st.rerun()

    if st.button("Delete Selected Record", type="secondary"):
        _, del_err = api_request("DELETE", api_url, f"/api/v1/history/{selected_id}")
        if del_err:
            st.error(del_err)
        else:
            st.success(f"Deleted record #{selected_id}.")
            st.rerun()


def main() -> None:
    api_url = render_sidebar()
    tabs = st.tabs(
        [
            "🔍 Analyze Article",
            "📄 Batch CSV Analyzer",
            "📊 Model Insights",
            "🗂️ History & Feedback",
        ]
    )
    with tabs[0]:
        tab_single_analyzer(api_url)
    with tabs[1]:
        tab_batch_analyzer(api_url)
    with tabs[2]:
        tab_model_insights(api_url)
    with tabs[3]:
        tab_history_feedback(api_url)


if __name__ == "__main__":
    main()
