"""Automated pytest suite verifying validation, NLP pipelines, Hub tools, and charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from charts import (
    plot_aspect_sentiment,
    plot_intent_distribution,
    plot_sentiment_probabilities,
    plot_topic_radar,
    plot_topic_scores,
    render_highlighted_entities_html,
)
from config import DEFAULT_ASPECTS, MODEL_REGISTRY, SAMPLE_REQUESTS, SAMPLE_REVIEWS
from model_hub import (
    get_local_cache_status,
    get_model_catalog_dataframe,
    search_hf_models,
)
from nlp_engine import TravelNLPEngine
from validators import (
    ValidationError,
    extract_route_hint,
    extract_structured_travel_slots,
    parse_custom_labels,
    split_into_clauses,
    validate_text_input,
)


# ---------------------------------------------------------------------------
# Deterministic Mock Hugging Face Pipelines for Fast Unit Verification
# ---------------------------------------------------------------------------
class DummySentimentPipe:
    """Mock Hugging Face `text-classification` sentiment pipeline."""

    def __call__(self, text: str) -> list[list[dict[str, Any]]]:
        low = text.lower()
        neg_words = ("cold", "overpriced", "expensive", "terrible", "late", "rude", "broken", "dirty")
        pos_words = ("spacious", "spotless", "warm", "attentive", "magical", "delicious", "clean", "great")

        pos_hits = sum(w in low for w in pos_words)
        neg_hits = sum(w in low for w in neg_words)

        if pos_hits > neg_hits:
            return [[{"label": "positive", "score": 0.84}, {"label": "neutral", "score": 0.11}, {"label": "negative", "score": 0.05}]]
        if neg_hits > pos_hits:
            return [[{"label": "negative", "score": 0.81}, {"label": "neutral", "score": 0.12}, {"label": "positive", "score": 0.07}]]
        return [[{"label": "neutral", "score": 0.56}, {"label": "positive", "score": 0.24}, {"label": "negative", "score": 0.20}]]


class DummyZeroShotPipe:
    """Mock Hugging Face `zero-shot-classification` NLI pipeline."""

    def __call__(
        self,
        text: str,
        candidate_labels: list[str],
        multi_label: bool = False,
        hypothesis_template: str = "This example is {}.",
    ) -> dict[str, Any]:
        low = text.lower()
        # Sentiment polarity hypotheses
        if set(lbl.lower() for lbl in candidate_labels) == {"positive", "neutral", "negative"}:
            if any(w in low for w in ("cold", "overpriced", "expensive", "terrible", "broken")):
                return {"sequence": text, "labels": ["negative", "neutral", "positive"], "scores": [0.85, 0.10, 0.05]}
            return {"sequence": text, "labels": ["positive", "neutral", "negative"], "scores": [0.86, 0.09, 0.05]}

        scored: list[tuple[str, float]] = []
        for lbl in candidate_labels:
            tokens = [tok for tok in lbl.lower().replace("&", " ").split() if len(tok) >= 3]
            hit = any(tok in low for tok in tokens)
            if "flight" in lbl.lower() and "flight" in low:
                hit = True
            if "hotel" in lbl.lower() and ("hotel" in low or "resort" in low or "room" in low):
                hit = True
            if "accommodation" in lbl.lower() and ("room" in low or "resort" in low or "stay" in low):
                hit = True
            scored.append((lbl, 0.88 if hit else 0.14))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        if not multi_label:
            total = sum(s for _, s in scored) or 1.0
            scored = [(l, s / total) for l, s in scored]

        return {
            "sequence": text,
            "labels": [l for l, _ in scored],
            "scores": [s for _, s in scored],
        }


class DummyNERPipe:
    """Mock Hugging Face `token-classification` NER pipeline."""

    def __call__(self, text: str) -> list[dict[str, Any]]:
        entities = []
        catalog = [
            ("Ho Chi Minh City", "LOC"),
            ("Tokyo", "LOC"),
            ("Da Nang", "LOC"),
            ("Vietnam Airlines", "ORG"),
            ("Hilton", "ORG"),
            ("Anna Nguyen", "PER"),
        ]
        for surface, grp in catalog:
            idx = text.find(surface)
            if idx != -1:
                entities.append(
                    {
                        "entity_group": grp,
                        "word": surface,
                        "score": 0.96,
                        "start": idx,
                        "end": idx + len(surface),
                    }
                )
        return entities


@pytest.fixture()
def mock_engine() -> TravelNLPEngine:
    return TravelNLPEngine(
        sentiment_pipe=DummySentimentPipe(),
        zero_shot_pipe=DummyZeroShotPipe(),
        ner_pipe=DummyNERPipe(),
    )


# ---------------------------------------------------------------------------
# 1. Input Validation & Clause Segmentation Tests
# ---------------------------------------------------------------------------
def test_validate_text_input_normalizes_whitespace() -> None:
    assert validate_text_input("   Lovely   hotel   in  Hanoi!  ") == "Lovely hotel in Hanoi!"


def test_validate_text_input_rejects_empty_and_non_string() -> None:
    with pytest.raises(ValidationError):
        validate_text_input("   ")
    with pytest.raises(ValidationError):
        validate_text_input(12345)  # type: ignore[arg-type]


def test_validate_text_input_enforces_length_bounds() -> None:
    with pytest.raises(ValidationError):
        validate_text_input("Hi", min_length=3)
    with pytest.raises(ValidationError):
        validate_text_input("x" * 101, max_length=100)


def test_parse_custom_labels_deduplicates_and_trims() -> None:
    labels = parse_custom_labels("Price, Service, price, Rooms , Food\nLocation")
    assert labels == ["Price", "Service", "Rooms", "Food", "Location"]


def test_parse_custom_labels_rejects_empty() -> None:
    with pytest.raises(ValidationError):
        parse_custom_labels(" ,  ; ")


def test_split_into_clauses_handles_contrastive_conjunctions_and_decimals() -> None:
    review = "The room cost $199.50 per night and was spotless, but the breakfast food was cold."
    clauses = split_into_clauses(review)
    assert len(clauses) == 2
    assert "$199.50" in clauses[0]
    assert "breakfast food was cold" in clauses[1]


def test_extract_structured_slots_and_route() -> None:
    req = "Book a flight from Ho Chi Minh City to Tokyo for 2 adults from Oct 10 to Oct 18 under $950."
    slots = extract_structured_travel_slots(req)
    groups = {s["entity_group"] for s in slots}
    assert {"DATE", "MONEY", "PARTY"}.issubset(groups)
    route = extract_route_hint(req)
    assert route["origin"] == "Ho Chi Minh City"
    assert route["destination"] == "Tokyo"
    date_only = extract_route_hint("Reschedule my reservation from May 4 to May 12.")
    assert date_only["origin"] is None and date_only["destination"] is None


# ---------------------------------------------------------------------------
# 2. NLP Engine Tests (Sentiment, ABSA, Topics, Intent, Entities, Batch)
# ---------------------------------------------------------------------------
def test_analyze_sentiment_returns_normalized_distribution(mock_engine: TravelNLPEngine) -> None:
    res = mock_engine.analyze_sentiment("The hotel rooms were spacious, spotless, and warm!")
    assert res["label"] == "Positive"
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["polarity"] > 0
    assert 1.0 <= res["estimated_stars"] <= 5.0
    assert abs(sum(res["scores"].values()) - 1.0) < 1e-3


def test_analyze_aspect_sentiment_mixed_polarity(mock_engine: TravelNLPEngine) -> None:
    review = SAMPLE_REVIEWS[0]["text"]
    res = mock_engine.analyze_aspect_sentiment(review, aspects=["Rooms", "Service", "Food", "Price"])
    by_aspect = {r["aspect"]: r for r in res["aspects"]}

    assert by_aspect["Rooms"]["mentioned"] is True
    assert by_aspect["Rooms"]["sentiment"] == "Positive"
    assert by_aspect["Food"]["mentioned"] is True
    assert by_aspect["Food"]["sentiment"] == "Negative"
    assert by_aspect["Price"]["sentiment"] == "Negative"


def test_detect_topics_multi_label(mock_engine: TravelNLPEngine) -> None:
    res = mock_engine.detect_topics(SAMPLE_REVIEWS[0]["text"], threshold=0.45)
    detected_names = [t["topic"] for t in res["detected_topics"]]
    assert "Accommodation & Rooms" in detected_names
    assert "Food & Dining" in detected_names


def test_classify_intent_and_extract_entities(mock_engine: TravelNLPEngine) -> None:
    req = SAMPLE_REQUESTS[0]["text"]
    analysis = mock_engine.analyze_user_request(req)
    assert analysis["intent"]["top_intent"] == "Flight Booking"
    slots = analysis["entities"]["slots"]
    assert "Ho Chi Minh City" in slots["locations"]
    assert "Tokyo" in slots["locations"]
    assert "Vietnam Airlines" in slots["organizations"]
    assert "$950" in slots["budgets"]
    assert "2 adults" in slots["party_size"]


def test_analyze_batch_reviews_dataframe(mock_engine: TravelNLPEngine) -> None:
    df = mock_engine.analyze_batch_reviews([r["text"] for r in SAMPLE_REVIEWS[:3]])
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert {"Sentiment", "Est. Stars", "Detected Topics"}.issubset(set(df.columns))


# ---------------------------------------------------------------------------
# 3. Charts, HTML Highlighting & Model Hub Verification Tests
# ---------------------------------------------------------------------------
def test_plotly_chart_builders_and_html_highlighter(mock_engine: TravelNLPEngine) -> None:
    full = mock_engine.analyze_full_review(SAMPLE_REVIEWS[0]["text"], aspects=DEFAULT_ASPECTS)
    req = mock_engine.analyze_user_request(SAMPLE_REQUESTS[0]["text"])

    assert plot_sentiment_probabilities(full["overall_sentiment"]).data
    assert plot_aspect_sentiment(full["aspect_sentiment"]["aspects"]).data
    assert plot_topic_scores(full["topics"]).data
    assert plot_topic_radar(full["topics"]).data
    assert plot_intent_distribution(req["intent"]).data

    html_out = render_highlighted_entities_html("Visit Tokyo <script>alert(1)</script>", req["entities"]["entities"])
    assert "&lt;script&gt;" in html_out


def test_model_catalog_and_submission_folder_cleanliness() -> None:
    catalog_df = get_model_catalog_dataframe()
    assert len(catalog_df) == len(MODEL_REGISTRY)
    status = get_local_cache_status(Path(__file__).resolve().parent)
    assert status["submission_folder_clean"] is True
    assert status["stray_weight_files"] == []


def test_search_hf_models_with_fake_api() -> None:
    class FakeModelItem:
        def __init__(self, mid: str) -> None:
            self.id = mid
            self.pipeline_tag = "text-classification"
            self.downloads = 500000
            self.likes = 200
            self.tags = ["transformers", "safetensors", "license:apache-2.0"]

    class FakeHfApi:
        def list_models(self, **kwargs: Any) -> list[FakeModelItem]:
            return [FakeModelItem("demo/sentiment-model")]

    df = search_hf_models("text-classification", api=FakeHfApi())  # type: ignore[arg-type]
    assert len(df) == 1
    assert df.iloc[0]["license"] == "apache-2.0"
