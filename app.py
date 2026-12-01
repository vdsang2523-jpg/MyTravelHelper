"""Streamlit user interface for MyTravelHelper — Local Hugging Face Travel Assistant."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from charts import (
    plot_aspect_sentiment,
    plot_intent_distribution,
    plot_sentiment_probabilities,
    plot_topic_radar,
    plot_topic_scores,
    render_highlighted_entities_html,
)
from config import (
    APP_SUBTITLE,
    APP_TITLE,
    DEFAULT_ASPECTS,
    ENTITY_STYLES,
    MODEL_REGISTRY,
    SAMPLE_REQUESTS,
    SAMPLE_REVIEWS,
    SENTIMENT_COLORS,
    TRAVEL_TOPICS,
    USER_INTENTS,
)
from model_hub import (
    get_local_cache_status,
    get_model_catalog_dataframe,
    search_hf_models,
)
from nlp_engine import TravelNLPEngine
from validators import ValidationError, parse_custom_labels

st.set_page_config(
    page_title=f"{APP_TITLE} — AI Travel Assistant",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading local Hugging Face Transformer models on CPU...")
def get_nlp_engine() -> TravelNLPEngine:
    """Create and cache a singleton TravelNLPEngine across Streamlit reruns."""
    return TravelNLPEngine(device=-1)


def _render_sidebar(engine: TravelNLPEngine) -> tuple[float, float]:
    """Render sidebar controls, model status summary, and threshold sliders."""
    with st.sidebar:
        st.markdown("## 🧭 MyTravelHelper")
        st.caption("Free Local Hugging Face `transformers` + CPU PyTorch")
        st.divider()

        st.markdown("### ⚙️ Analysis Settings")
        absa_threshold = st.slider(
            "Aspect Mention Threshold",
            min_value=0.30,
            max_value=0.90,
            value=0.65,
            step=0.05,
            help="Minimum zero-shot entailment score to treat an implicit aspect as mentioned.",
        )
        topic_threshold = st.slider(
            "Topic Detection Threshold",
            min_value=0.25,
            max_value=0.85,
            value=0.45,
            step=0.05,
            help="Minimum multi-label entailment score to mark a travel topic as detected.",
        )

        if st.button("⚡ Preload All 3 Models", width="stretch"):
            timings = engine.preload_all()
            st.success(
                f"Loaded on CPU — Sentiment: {timings['sentiment']}s | "
                f"Zero-Shot: {timings['zero_shot']}s | NER: {timings['ner']}s"
            )

        st.divider()
        st.markdown("### 🤗 Local Model Suite")
        for spec in MODEL_REGISTRY.values():
            st.markdown(
                f"**{spec['pipeline_task']}**  \n"
                f"`{spec['model_id']}` ({spec['parameters']}, ~{spec['size_mb']} MB)"
            )

    return absa_threshold, topic_threshold


def _render_entity_legend() -> None:
    """Display compact color legend for highlighted entity categories."""
    badges = []
    for code, style in ENTITY_STYLES.items():
        badges.append(
            f'<span style="background:{style["bg"]};color:{style["fg"]};'
            f'border:1px solid {style["border"]};padding:2px 8px;margin-right:6px;'
            f'border-radius:999px;font-size:12px;font-weight:600;display:inline-block;">'
            f'{code}: {style["label"]}</span>'
        )
    st.markdown(" ".join(badges), unsafe_allow_html=True)


def main() -> None:
    """Main Streamlit entry point for MyTravelHelper."""
    engine = get_nlp_engine()
    absa_threshold, topic_threshold = _render_sidebar(engine)

    st.title(f"🧭 {APP_TITLE}")
    st.markdown(f"**{APP_SUBTITLE}**")

    tab_absa, tab_topics, tab_intent, tab_batch, tab_hub = st.tabs(
        [
            "🏨 Review & Aspect Sentiment",
            "🏷️ Review Topic Detection",
            "✈️ Request Intent & Entities",
            "📊 Batch Review Insights",
            "🤗 Model Hub & Environment",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Overall Sentiment + Aspect-Based Sentiment Analysis (ABSA)
    # ------------------------------------------------------------------
    with tab_absa:
        st.subheader("Travel Review Sentiment & Aspect-Based Analysis (ABSA)")
        preset_titles = ["Custom Input"] + [
            f"{item['title']} ({item['destination']})" for item in SAMPLE_REVIEWS
        ]
        chosen_preset = st.selectbox("Choose a sample travel review or enter your own:", preset_titles, index=1)
        default_review = (
            SAMPLE_REVIEWS[preset_titles.index(chosen_preset) - 1]["text"]
            if chosen_preset != "Custom Input"
            else ""
        )

        review_text = st.text_area(
            "Travel Review Text:",
            value=default_review,
            height=130,
            placeholder="Paste a hotel, flight, restaurant, or destination review here...",
        )
        aspect_input = st.text_input(
            "Aspects to Evaluate (comma-separated):",
            value=", ".join(DEFAULT_ASPECTS),
            help="Include standard aspects (Price, Service, Rooms, Food, Location) or add custom ones.",
        )

        if st.button("🔍 Analyze Review & Aspects", type="primary", key="btn_absa"):
            try:
                aspects = parse_custom_labels(aspect_input)
                with st.spinner("Running local Sentiment & Aspect-Based NLI pipelines..."):
                    overall = engine.analyze_sentiment(review_text)
                    absa = engine.analyze_aspect_sentiment(
                        review_text,
                        aspects=aspects,
                        relevance_threshold=absa_threshold,
                    )

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Overall Sentiment", overall["label"])
                c2.metric("Confidence", f"{overall['confidence'] * 100:.1f}%")
                c3.metric("Estimated Rating", f"⭐ {overall['estimated_stars']} / 5.0")
                c4.metric("Mentioned Aspects", f"{absa['mentioned_count']} / {len(aspects)}")

                col_left, col_right = st.columns([1, 1.35])
                with col_left:
                    st.plotly_chart(plot_sentiment_probabilities(overall), width="stretch")
                with col_right:
                    st.plotly_chart(plot_aspect_sentiment(absa["aspects"]), width="stretch")

                st.markdown("#### Detailed Aspect Breakdown & Clause Evidence")
                absa_df = pd.DataFrame(absa["aspects"])
                absa_df["confidence"] = (absa_df["confidence"] * 100).round(1).astype(str) + "%"
                absa_df["relevance"] = (absa_df["relevance"] * 100).round(1).astype(str) + "%"
                st.dataframe(
                    absa_df.rename(
                        columns={
                            "aspect": "Aspect",
                            "mentioned": "Mentioned?",
                            "sentiment": "Sentiment",
                            "confidence": "Confidence",
                            "polarity": "Polarity [-1, +1]",
                            "relevance": "Relevance",
                            "evidence": "Supporting Review Clause(s)",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
            except ValidationError as exc:
                st.warning(str(exc))

    # ------------------------------------------------------------------
    # TAB 2: Multi-Label Travel Review Topic Detection
    # ------------------------------------------------------------------
    with tab_topics:
        st.subheader("Multi-Label Topic Detection in Travel Reviews")
        topic_preset = st.selectbox(
            "Select a sample review for topic analysis:",
            preset_titles,
            index=1,
            key="topic_preset",
        )
        default_topic_text = (
            SAMPLE_REVIEWS[preset_titles.index(topic_preset) - 1]["text"]
            if topic_preset != "Custom Input"
            else ""
        )
        topic_review_text = st.text_area(
            "Review Text for Topic Detection:",
            value=default_topic_text,
            height=120,
            key="topic_textarea",
        )
        custom_topics_raw = st.text_input(
            "Candidate Topics (comma-separated):",
            value=", ".join(TRAVEL_TOPICS),
        )

        if st.button("🏷️ Detect Mentioned Topics", type="primary", key="btn_topics"):
            try:
                topics_list = parse_custom_labels(custom_topics_raw)
                with st.spinner("Evaluating multi-label zero-shot entailment across travel topics..."):
                    topic_res = engine.detect_topics(
                        topic_review_text,
                        candidate_topics=topics_list,
                        threshold=topic_threshold,
                    )

                detected = topic_res["detected_topics"]
                if detected:
                    pills = " ".join(
                        f'<span style="background:#E0F2FE;color:#0369A1;border:1px solid #7DD3FC;'
                        f'padding:4px 12px;margin:3px;border-radius:999px;font-weight:600;'
                        f'display:inline-block;">🏷️ {t["topic"]} ({t["score"] * 100:.1f}%)</span>'
                        for t in detected
                    )
                    st.markdown(f"**Detected Topics ({len(detected)}):**<br>{pills}", unsafe_allow_html=True)
                else:
                    st.info("No topic exceeded the current threshold. Try lowering the Topic Threshold in the sidebar.")

                ch1, ch2 = st.columns([1.2, 1])
                with ch1:
                    st.plotly_chart(plot_topic_scores(topic_res), width="stretch")
                with ch2:
                    st.plotly_chart(plot_topic_radar(topic_res), width="stretch")

            except ValidationError as exc:
                st.warning(str(exc))

    # ------------------------------------------------------------------
    # TAB 3: User Request Intent Classification & Entity Extraction
    # ------------------------------------------------------------------
    with tab_intent:
        st.subheader("Smart Travel Request Understanding — Intent Classification & NER")
        req_titles = ["Custom Request"] + [item["title"] for item in SAMPLE_REQUESTS]
        selected_req = st.selectbox("Choose a sample traveler request or write your own:", req_titles, index=1)
        default_req_text = (
            SAMPLE_REQUESTS[req_titles.index(selected_req) - 1]["text"]
            if selected_req != "Custom Request"
            else ""
        )

        request_text = st.text_area(
            "Traveler Request:",
            value=default_req_text,
            height=110,
            placeholder="e.g., Book a flight from Hanoi to Paris on June 12 for 2 adults under $1,100...",
        )
        intents_raw = st.text_input(
            "Candidate Intents (comma-separated):",
            value=", ".join(USER_INTENTS.keys()),
        )

        if st.button("🧭 Classify Intent & Extract Entities", type="primary", key="btn_intent"):
            try:
                intent_labels = parse_custom_labels(intents_raw)
                with st.spinner("Classifying request intent and extracting named & structured entities..."):
                    analysis = engine.analyze_user_request(request_text, candidate_intents=intent_labels)

                intent_res = analysis["intent"]
                ent_res = analysis["entities"]
                slots = ent_res["slots"]

                st.info(analysis["assistant_reply"])

                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Intent", f"{intent_res['icon']} {intent_res['top_intent']}")
                m2.metric("Intent Confidence", f"{intent_res['confidence'] * 100:.1f}%")
                m3.metric("Extracted Entities & Slots", str(ent_res["entity_count"]))

                st.markdown("#### Annotated Traveler Request")
                _render_entity_legend()
                st.markdown(
                    render_highlighted_entities_html(ent_res["text"], ent_res["entities"]),
                    unsafe_allow_html=True,
                )

                left_col, right_col = st.columns([1.15, 1])
                with left_col:
                    st.plotly_chart(plot_intent_distribution(intent_res), width="stretch")
                with right_col:
                    st.markdown("#### Structured Travel Booking Slots")
                    slot_rows = [
                        {"Slot": "Origin → Destination", "Value": f"{slots['origin']} → {slots['destination']}" if slots["origin"] and slots["destination"] else "—"},
                        {"Slot": "Locations (LOC)", "Value": ", ".join(slots["locations"]) or "—"},
                        {"Slot": "Hotels / Airlines (ORG)", "Value": ", ".join(slots["organizations"]) or "—"},
                        {"Slot": "Travelers (PER)", "Value": ", ".join(slots["persons"]) or "—"},
                        {"Slot": "Dates & Duration", "Value": ", ".join(slots["dates_durations"]) or "—"},
                        {"Slot": "Budget / Price", "Value": ", ".join(slots["budgets"]) or "—"},
                        {"Slot": "Party / Room Count", "Value": ", ".join(slots["party_size"]) or "—"},
                    ]
                    st.dataframe(pd.DataFrame(slot_rows), width="stretch", hide_index=True)

                    if ent_res["entities"]:
                        st.markdown("#### Raw Entity Span Table")
                        ent_df = pd.DataFrame(ent_res["entities"])[
                            ["word", "entity_group", "label_name", "score", "source"]
                        ]
                        st.dataframe(ent_df, width="stretch", hide_index=True)

            except ValidationError as exc:
                st.warning(str(exc))

    # ------------------------------------------------------------------
    # TAB 4: Batch Review Insights & CSV Export (Extended Feature)
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Travel Review Analyzer & Export")
        st.caption("Analyze multiple reviews simultaneously (one review per line or upload a CSV with a `review` column).")

        uploaded_csv = st.file_uploader("Optional: Upload CSV file containing a `review` or `text` column", type=["csv"])
        default_batch = "\n".join(item["text"] for item in SAMPLE_REVIEWS)
        batch_text = st.text_area("Or enter one review per line:", value=default_batch, height=160)

        if st.button("📊 Run Batch Analysis", type="primary", key="btn_batch"):
            reviews_to_run: list[str] = []
            if uploaded_csv is not None:
                csv_df = pd.read_csv(uploaded_csv)
                col_match = next(
                    (c for c in csv_df.columns if c.strip().lower() in ("review", "text", "comment", "content")),
                    csv_df.columns[0],
                )
                reviews_to_run = [str(v) for v in csv_df[col_match].dropna().tolist()[:25]]
            else:
                reviews_to_run = [line.strip() for line in batch_text.splitlines() if line.strip()]

            if not reviews_to_run:
                st.warning("Please provide at least one travel review.")
            else:
                with st.spinner(f"Analyzing {len(reviews_to_run)} reviews locally on CPU..."):
                    batch_df = engine.analyze_batch_reviews(reviews_to_run, topic_threshold=topic_threshold)

                pos_pct = (batch_df["Sentiment"] == "Positive").mean() * 100 if not batch_df.empty else 0.0
                avg_stars = batch_df["Est. Stars"].mean() if not batch_df.empty else 0.0

                b1, b2, b3 = st.columns(3)
                b1.metric("Reviews Processed", str(len(batch_df)))
                b2.metric("Positive Share", f"{pos_pct:.1f}%")
                b3.metric("Average Est. Rating", f"⭐ {avg_stars:.2f} / 5.0")

                st.dataframe(batch_df, width="stretch", hide_index=True)
                st.download_button(
                    "⬇️ Download Batch Results (CSV)",
                    data=batch_df.to_csv(index=False).encode("utf-8"),
                    file_name="mytravelhelper_batch_analysis.csv",
                    mime="text/csv",
                )

    # ------------------------------------------------------------------
    # TAB 5: Hugging Face Model Hub Explorer & Cache Verification
    # ------------------------------------------------------------------
    with tab_hub:
        st.subheader("Selected Hugging Face Models & Live Hub Discovery")
        st.dataframe(get_model_catalog_dataframe(), width="stretch", hide_index=True)

        cache_info = get_local_cache_status()
        st.markdown(f"**Standard Local Hugging Face Cache Path:** `{cache_info['hf_cache_dir']}`")
        st.dataframe(pd.DataFrame(cache_info["models"]), width="stretch", hide_index=True)

        st.divider()
        st.markdown("#### 🔎 Discover Free Models on Hugging Face Hub (`huggingface_hub.HfApi`)")
        hc1, hc2, hc3 = st.columns([1.2, 1.2, 0.8])
        with hc1:
            hub_task = st.selectbox(
                "Pipeline Task:",
                ["text-classification", "zero-shot-classification", "token-classification"],
            )
        with hc2:
            hub_query = st.text_input("Optional Search Keyword:", value="sentiment" if hub_task == "text-classification" else "")
        with hc3:
            hub_limit = st.number_input("Max Results:", min_value=3, max_value=15, value=5)

        if st.button("🌐 Query Hugging Face Hub", key="btn_hub"):
            try:
                with st.spinner("Querying Hugging Face Hub REST API..."):
                    df_hub = search_hf_models(
                        pipeline_tag=hub_task,
                        search_query=hub_query.strip() or None,
                        limit=int(hub_limit),
                    )
                st.dataframe(df_hub, width="stretch", hide_index=True)
            except Exception as exc:
                st.error(f"Unable to reach Hugging Face Hub API: {exc}")


if __name__ == "__main__":
    main()
