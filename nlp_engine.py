"""Core local Hugging Face Transformers NLP engine for MyTravelHelper."""

from __future__ import annotations

import re
import time
from typing import Any

import pandas as pd
from transformers import pipeline

from config import (
    ASPECT_KEYWORDS,
    DEFAULT_ASPECTS,
    ENTITY_STYLES,
    MODEL_REGISTRY,
    TRAVEL_TOPICS,
    USER_INTENTS,
)
from validators import (
    extract_route_hint,
    extract_structured_travel_slots,
    parse_custom_labels,
    split_into_clauses,
    validate_text_input,
)

_LABEL_MAP = {
    "positive": "Positive",
    "pos": "Positive",
    "label_2": "Positive",
    "neutral": "Neutral",
    "neu": "Neutral",
    "label_1": "Neutral",
    "negative": "Negative",
    "neg": "Negative",
    "label_0": "Negative",
}


class TravelNLPEngine:
    """Modular NLP pipeline wrapper executing free Hugging Face models locally on CPU."""

    def __init__(
        self,
        sentiment_pipe: Any | None = None,
        zero_shot_pipe: Any | None = None,
        ner_pipe: Any | None = None,
        device: int = -1,
    ) -> None:
        self.device = device
        self._sentiment_pipe = sentiment_pipe
        self._zero_shot_pipe = zero_shot_pipe
        self._ner_pipe = ner_pipe

    @property
    def sentiment_pipe(self) -> Any:
        """Lazy-load the multilingual 3-class sentiment classification pipeline on CPU."""
        if self._sentiment_pipe is None:
            self._sentiment_pipe = pipeline(
                task=MODEL_REGISTRY["sentiment"]["pipeline_task"],
                model=MODEL_REGISTRY["sentiment"]["model_id"],
                top_k=None,
                truncation=True,
                max_length=512,
                device=self.device,
            )
        return self._sentiment_pipe

    @property
    def zero_shot_pipe(self) -> Any:
        """Lazy-load the DeBERTa-v3 NLI zero-shot classification pipeline on CPU."""
        if self._zero_shot_pipe is None:
            self._zero_shot_pipe = pipeline(
                task=MODEL_REGISTRY["zero_shot"]["pipeline_task"],
                model=MODEL_REGISTRY["zero_shot"]["model_id"],
                device=self.device,
            )
        return self._zero_shot_pipe

    @property
    def ner_pipe(self) -> Any:
        """Lazy-load the DistilBERT Named Entity Recognition pipeline on CPU."""
        if self._ner_pipe is None:
            self._ner_pipe = pipeline(
                task=MODEL_REGISTRY["ner"]["pipeline_task"],
                model=MODEL_REGISTRY["ner"]["model_id"],
                aggregation_strategy="simple",
                device=self.device,
            )
        return self._ner_pipe

    def preload_all(self) -> dict[str, float]:
        """Eagerly initialize all three local Hugging Face pipelines and return load times (s)."""
        timings: dict[str, float] = {}
        for name, getter in (
            ("sentiment", lambda: self.sentiment_pipe),
            ("zero_shot", lambda: self.zero_shot_pipe),
            ("ner", lambda: self.ner_pipe),
        ):
            start = time.perf_counter()
            _ = getter()
            timings[name] = round(time.perf_counter() - start, 3)
        return timings

    @staticmethod
    def _normalize_sentiment_scores(raw_output: Any) -> dict[str, float]:
        """Normalize `text-classification` output into Positive / Neutral / Negative probabilities."""
        items = raw_output[0] if (isinstance(raw_output, list) and raw_output and isinstance(raw_output[0], list)) else raw_output
        scores = {"Positive": 0.0, "Neutral": 0.0, "Negative": 0.0}
        for entry in items:
            raw_label = str(entry.get("label", "")).strip().lower()
            mapped = _LABEL_MAP.get(raw_label, raw_label.capitalize())
            if mapped in scores:
                scores[mapped] += float(entry.get("score", 0.0))

        total = sum(scores.values())
        if total > 0:
            scores = {k: round(v / total, 4) for k, v in scores.items()}
        return scores

    def analyze_sentiment(self, text: str) -> dict[str, Any]:
        """Analyze overall travel review sentiment, polarity [-1, +1], and 1–5 star rating."""
        cleaned = validate_text_input(text, field_name="Review text")
        t0 = time.perf_counter()
        raw = self.sentiment_pipe(cleaned)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        scores = self._normalize_sentiment_scores(raw)
        dominant_label = max(scores, key=lambda k: scores[k])
        confidence = round(scores[dominant_label], 4)
        polarity = round(scores["Positive"] - scores["Negative"], 4)
        estimated_stars = round(1.0 + 4.0 * ((polarity + 1.0) / 2.0), 1)

        return {
            "text": cleaned,
            "label": dominant_label,
            "confidence": confidence,
            "polarity": polarity,
            "estimated_stars": estimated_stars,
            "scores": scores,
            "latency_ms": elapsed_ms,
            "model_id": MODEL_REGISTRY["sentiment"]["model_id"],
        }

    @staticmethod
    def _clause_matches_aspect(clause: str, aspect: str) -> bool:
        """Check whether a clause explicitly references an aspect or its domain keywords."""
        lower_clause = clause.lower()
        aspect_key = aspect.strip().lower()

        # Disambiguate compound price phrases like "room price" or "room rate" from room quality
        if aspect_key in ("room", "rooms"):
            lower_clause = re.sub(r"\broom\s+(?:price|pricing|rate|rates|cost|fee|charge)s?\b", "pricing", lower_clause)

        if re.search(rf"\b{re.escape(aspect_key)}\b", lower_clause):
            return True

        keywords = ASPECT_KEYWORDS.get(aspect_key, ())
        for kw in keywords:
            if kw in ("$", "€"):
                if kw in lower_clause:
                    return True
            elif re.search(rf"\b{re.escape(kw)}\b", lower_clause):
                return True
        return False

    def analyze_aspect_sentiment(
        self,
        text: str,
        aspects: list[str] | str | None = None,
        relevance_threshold: float = 0.65,
    ) -> dict[str, Any]:
        """Perform Aspect-Based Sentiment Analysis (ABSA) across travel review dimensions."""
        cleaned = validate_text_input(text, field_name="Review text")
        aspect_list = (
            parse_custom_labels(aspects, max_labels=12)
            if aspects is not None
            else list(DEFAULT_ASPECTS)
        )

        t0 = time.perf_counter()
        clauses = split_into_clauses(cleaned)

        # Step 1: Zero-shot multi-label relevance check across all requested aspects
        zs_relevance = self.zero_shot_pipe(
            cleaned,
            candidate_labels=aspect_list,
            multi_label=True,
            hypothesis_template="This review specifically discusses {}.",
        )
        relevance_map = {
            lbl: float(score)
            for lbl, score in zip(zs_relevance["labels"], zs_relevance["scores"])
        }

        aspect_rows: list[dict[str, Any]] = []
        for aspect in aspect_list:
            matched_clauses = [c for c in clauses if self._clause_matches_aspect(c, aspect)]
            zs_score = relevance_map.get(aspect, 0.0)
            is_mentioned = bool(matched_clauses) or (zs_score >= relevance_threshold)

            if not is_mentioned:
                aspect_rows.append(
                    {
                        "aspect": aspect,
                        "mentioned": False,
                        "sentiment": "Not Mentioned",
                        "confidence": 0.0,
                        "polarity": 0.0,
                        "relevance": round(zs_score, 4),
                        "evidence": "—",
                    }
                )
                continue

            # Select best evidence text for this aspect
            if matched_clauses:
                evidence_text = ". ".join(matched_clauses)
                effective_relevance = max(zs_score, 0.85)
            elif len(clauses) == 1:
                evidence_text = clauses[0]
                effective_relevance = zs_score
            else:
                # Pick the clause most semantically entailed by this aspect
                clause_scores = [
                    float(
                        self.zero_shot_pipe(
                            c,
                            candidate_labels=[aspect],
                            hypothesis_template="This comment is about {}.",
                        )["scores"][0]
                    )
                    for c in clauses
                ]
                best_idx = max(range(len(clauses)), key=lambda idx: clause_scores[idx])
                evidence_text = clauses[best_idx]
                effective_relevance = max(zs_score, clause_scores[best_idx])

            # Step 2: Combine clause sentiment classifier + aspect-targeted NLI sentiment
            clause_sent_scores = self._normalize_sentiment_scores(self.sentiment_pipe(evidence_text))
            zs_sent = self.zero_shot_pipe(
                evidence_text,
                candidate_labels=["positive", "neutral", "negative"],
                multi_label=False,
                hypothesis_template=f"The sentiment regarding {aspect.lower()} is {{}}.",
            )
            nli_scores = {
                lbl.capitalize(): float(sc)
                for lbl, sc in zip(zs_sent["labels"], zs_sent["scores"])
            }

            blended = {
                lbl: round(0.50 * clause_sent_scores.get(lbl, 0.0) + 0.50 * nli_scores.get(lbl, 0.0), 4)
                for lbl in ("Positive", "Neutral", "Negative")
            }
            dom_sentiment = max(blended, key=lambda k: blended[k])
            polarity = round(blended["Positive"] - blended["Negative"], 4)

            aspect_rows.append(
                {
                    "aspect": aspect,
                    "mentioned": True,
                    "sentiment": dom_sentiment,
                    "confidence": round(blended[dom_sentiment], 4),
                    "polarity": polarity,
                    "relevance": round(effective_relevance, 4),
                    "evidence": evidence_text,
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "text": cleaned,
            "clauses": clauses,
            "aspects": aspect_rows,
            "mentioned_count": sum(1 for r in aspect_rows if r["mentioned"]),
            "latency_ms": elapsed_ms,
        }

    def detect_topics(
        self,
        text: str,
        candidate_topics: list[str] | str | None = None,
        threshold: float = 0.45,
    ) -> dict[str, Any]:
        """Detect multiple travel topics mentioned in a review using multi-label zero-shot NLI."""
        cleaned = validate_text_input(text, field_name="Review text")
        topics = (
            parse_custom_labels(candidate_topics, max_labels=12)
            if candidate_topics is not None
            else list(TRAVEL_TOPICS)
        )

        t0 = time.perf_counter()
        raw = self.zero_shot_pipe(
            cleaned,
            candidate_labels=topics,
            multi_label=True,
            hypothesis_template="This travel review discusses {}.",
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        all_topics = [
            {
                "topic": lbl,
                "score": round(float(sc), 4),
                "detected": float(sc) >= threshold,
            }
            for lbl, sc in zip(raw["labels"], raw["scores"])
        ]
        detected = [item for item in all_topics if item["detected"]]

        return {
            "text": cleaned,
            "threshold": threshold,
            "detected_topics": detected,
            "all_topics": all_topics,
            "latency_ms": elapsed_ms,
            "model_id": MODEL_REGISTRY["zero_shot"]["model_id"],
        }

    def classify_intent(
        self,
        text: str,
        candidate_intents: list[str] | str | None = None,
    ) -> dict[str, Any]:
        """Classify the primary intent of a user's natural-language travel request."""
        cleaned = validate_text_input(text, field_name="User request")
        intents = (
            parse_custom_labels(candidate_intents, max_labels=12)
            if candidate_intents is not None
            else list(USER_INTENTS.keys())
        )

        t0 = time.perf_counter()
        raw = self.zero_shot_pipe(
            cleaned,
            candidate_labels=intents,
            multi_label=False,
            hypothesis_template="This traveler message is a {} request.",
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        ranking: list[dict[str, Any]] = []
        for lbl, sc in zip(raw["labels"], raw["scores"]):
            meta = USER_INTENTS.get(
                lbl,
                {
                    "code": re.sub(r"[^a-z0-9]+", "_", lbl.lower()).strip("_"),
                    "icon": "🧭",
                    "description": f"Travel assistance request regarding {lbl}.",
                    "action_hint": f"Gather key parameters to fulfill the {lbl} request.",
                },
            )
            ranking.append(
                {
                    "intent": lbl,
                    "code": meta["code"],
                    "icon": meta["icon"],
                    "score": round(float(sc), 4),
                    "description": meta["description"],
                    "action_hint": meta["action_hint"],
                }
            )

        top = ranking[0]
        return {
            "text": cleaned,
            "top_intent": top["intent"],
            "intent_code": top["code"],
            "icon": top["icon"],
            "confidence": top["score"],
            "description": top["description"],
            "action_hint": top["action_hint"],
            "ranking": ranking,
            "latency_ms": elapsed_ms,
            "model_id": MODEL_REGISTRY["zero_shot"]["model_id"],
        }

    def extract_entities(self, text: str, min_score: float = 0.50) -> dict[str, Any]:
        """Extract named entities (LOC, ORG, PER, MISC) plus travel dates, budgets, and party slots."""
        cleaned = validate_text_input(text, field_name="User request")
        t0 = time.perf_counter()
        raw_ner = self.ner_pipe(cleaned)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        ner_entities: list[dict[str, Any]] = []
        for item in raw_ner:
            score = float(item.get("score", 0.0))
            if score < min_score:
                continue
            start = int(item.get("start", 0))
            end = int(item.get("end", 0))
            word = cleaned[start:end].strip() if 0 <= start < end <= len(cleaned) else str(item.get("word", "")).strip()
            if not word:
                continue
            group = str(item.get("entity_group") or item.get("entity") or "MISC").upper()
            ner_entities.append(
                {
                    "entity_group": group,
                    "label_name": ENTITY_STYLES.get(group, ENTITY_STYLES["MISC"])["label"],
                    "word": word,
                    "score": round(score, 4),
                    "start": start,
                    "end": end,
                    "source": "transformer_ner",
                }
            )

        # Merge adjacent transformer spans of the same entity_group separated only by spaces (e.g., "Da" + "Nang")
        merged_ner: list[dict[str, Any]] = []
        for ent in sorted(ner_entities, key=lambda x: x["start"]):
            if (
                merged_ner
                and merged_ner[-1]["entity_group"] == ent["entity_group"]
                and 0 <= ent["start"] - merged_ner[-1]["end"] <= 1
                and cleaned[merged_ner[-1]["end"] : ent["start"]] in ("", " ")
            ):
                prev = merged_ner[-1]
                prev["end"] = ent["end"]
                prev["word"] = cleaned[prev["start"] : prev["end"]]
                prev["score"] = round((prev["score"] + ent["score"]) / 2.0, 4)
            else:
                merged_ner.append(ent)

        # Add non-overlapping structured travel slots (DATE, MONEY, PARTY)
        structured_slots = extract_structured_travel_slots(cleaned)
        occupied = [(e["start"], e["end"]) for e in merged_ner]
        combined = list(merged_ner)
        for slot in structured_slots:
            s_start, s_end = slot["start"], slot["end"]
            overlaps = any(not (s_end <= o_start or s_start >= o_end) for o_start, o_end in occupied)
            if not overlaps:
                group = slot["entity_group"]
                slot["label_name"] = ENTITY_STYLES.get(group, ENTITY_STYLES["MISC"])["label"]
                combined.append(slot)
                occupied.append((s_start, s_end))

        combined.sort(key=lambda e: e["start"])
        route = extract_route_hint(cleaned)

        def _unique_words(grp: str) -> list[str]:
            seen_w: set[str] = set()
            out: list[str] = []
            for e in combined:
                if e["entity_group"] == grp and e["word"].casefold() not in seen_w:
                    seen_w.add(e["word"].casefold())
                    out.append(e["word"])
            return out

        slots_summary = {
            "locations": _unique_words("LOC"),
            "organizations": _unique_words("ORG"),
            "persons": _unique_words("PER"),
            "misc": _unique_words("MISC"),
            "dates_durations": _unique_words("DATE"),
            "budgets": _unique_words("MONEY"),
            "party_size": _unique_words("PARTY"),
            "origin": route["origin"],
            "destination": route["destination"],
        }

        return {
            "text": cleaned,
            "entities": combined,
            "slots": slots_summary,
            "entity_count": len(combined),
            "latency_ms": elapsed_ms,
            "model_id": MODEL_REGISTRY["ner"]["model_id"],
        }

    def analyze_user_request(
        self,
        text: str,
        candidate_intents: list[str] | str | None = None,
    ) -> dict[str, Any]:
        """Run full Intent Classification + Entity/Slot Extraction on a user travel request."""
        intent_res = self.classify_intent(text, candidate_intents=candidate_intents)
        entity_res = self.extract_entities(text)
        slots = entity_res["slots"]

        # Build concise assistant response draft
        details: list[str] = []
        if slots["origin"] and slots["destination"]:
            details.append(f"route **{slots['origin']} → {slots['destination']}**")
        elif slots["locations"]:
            details.append(f"destination(s) **{', '.join(slots['locations'])}**")
        if slots["dates_durations"]:
            details.append(f"schedule **{', '.join(slots['dates_durations'])}**")
        if slots["party_size"]:
            details.append(f"party **{', '.join(slots['party_size'])}**")
        if slots["budgets"]:
            details.append(f"budget **{', '.join(slots['budgets'])}**")
        if slots["organizations"]:
            details.append(f"provider(s) **{', '.join(slots['organizations'])}**")

        extracted_summary = "; ".join(details) if details else "no explicit constraints specified yet"
        assistant_reply = (
            f"{intent_res['icon']} Detected **{intent_res['top_intent']}** "
            f"({intent_res['confidence'] * 100:.1f}% confidence) — {extracted_summary}. "
            f"Next step: {intent_res['action_hint']}"
        )

        return {
            "intent": intent_res,
            "entities": entity_res,
            "assistant_reply": assistant_reply,
        }

    def analyze_full_review(
        self,
        text: str,
        aspects: list[str] | str | None = None,
        candidate_topics: list[str] | str | None = None,
        topic_threshold: float = 0.45,
    ) -> dict[str, Any]:
        """Run end-to-end Review Sentiment + Aspect-Based Sentiment + Topic Detection."""
        overall = self.analyze_sentiment(text)
        absa = self.analyze_aspect_sentiment(text, aspects=aspects)
        topics = self.detect_topics(text, candidate_topics=candidate_topics, threshold=topic_threshold)
        return {
            "overall_sentiment": overall,
            "aspect_sentiment": absa,
            "topics": topics,
        }

    def analyze_batch_reviews(
        self,
        reviews: list[str],
        topic_threshold: float = 0.45,
    ) -> pd.DataFrame:
        """Analyze a list of travel reviews into a structured summary DataFrame."""
        rows: list[dict[str, Any]] = []
        for idx, rev in enumerate(reviews, start=1):
            cleaned = rev.strip()
            if len(cleaned) < 3:
                continue
            sent = self.analyze_sentiment(cleaned)
            top = self.detect_topics(cleaned, threshold=topic_threshold)
            detected_names = [t["topic"] for t in top["detected_topics"]]
            rows.append(
                {
                    "ID": idx,
                    "Review Excerpt": cleaned[:95] + ("..." if len(cleaned) > 95 else ""),
                    "Sentiment": sent["label"],
                    "Confidence (%)": round(sent["confidence"] * 100, 1),
                    "Polarity": sent["polarity"],
                    "Est. Stars": sent["estimated_stars"],
                    "Detected Topics": ", ".join(detected_names) if detected_names else "General",
                }
            )
        return pd.DataFrame(rows)
