"""Interactive Plotly visualizations and inline HTML entity highlighting for MyTravelHelper."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from config import ENTITY_STYLES, SENTIMENT_COLORS


def plot_sentiment_probabilities(sentiment_result: dict[str, Any]) -> go.Figure:
    """Build a horizontal probability bar chart for Positive / Neutral / Negative scores."""
    scores: dict[str, float] = sentiment_result.get("scores", {})
    labels = ["Positive", "Neutral", "Negative"]
    values = [round(scores.get(lbl, 0.0) * 100, 2) for lbl in labels]
    colors = [SENTIMENT_COLORS[lbl] for lbl in labels]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title="Overall Review Sentiment Confidence (%)",
        xaxis=dict(title="Probability (%)", range=[0, 112], gridcolor="#E2E8F0"),
        yaxis=dict(autorange="reversed"),
        height=260,
        margin=dict(l=20, r=45, t=45, b=30),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def plot_aspect_sentiment(aspect_rows: list[dict[str, Any]]) -> go.Figure:
    """Create a diverging polarity bar chart [-1.0, +1.0] for Aspect-Based Sentiment Analysis."""
    mentioned = [row for row in aspect_rows if row.get("mentioned")]
    if not mentioned:
        fig = go.Figure()
        fig.add_annotation(
            text="No specific travel aspects passed the mention threshold.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#64748B"),
        )
        fig.update_layout(height=260, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        return fig

    df = pd.DataFrame(mentioned)
    colors = [SENTIMENT_COLORS.get(lbl, "#64748B") for lbl in df["sentiment"]]

    fig = go.Figure(
        go.Bar(
            x=df["polarity"],
            y=df["aspect"],
            orientation="h",
            marker_color=colors,
            text=[f"{s} ({c * 100:.0f}%)" for s, c in zip(df["sentiment"], df["confidence"])],
            textposition="outside",
            cliponaxis=False,
            customdata=df[["evidence", "relevance"]],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Polarity Index: %{x:.2f}<br>"
                "Aspect Relevance: %{customdata[1]:.2f}<br>"
                "Evidence: %{customdata[0]}<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0.0, line_width=1.5, line_dash="dash", line_color="#475569")
    fig.update_layout(
        title="Aspect-Based Sentiment Polarity (-1 = Negative, +1 = Positive)",
        xaxis=dict(title="Net Sentiment Polarity", range=[-1.28, 1.28], gridcolor="#E2E8F0"),
        yaxis=dict(autorange="reversed"),
        height=max(280, 58 * len(df) + 80),
        margin=dict(l=20, r=60, t=48, b=35),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def plot_topic_scores(topic_result: dict[str, Any]) -> go.Figure:
    """Plot multi-label travel review topic probabilities with detection threshold marker."""
    all_topics = topic_result.get("all_topics", [])
    threshold = float(topic_result.get("threshold", 0.45))

    labels = [item["topic"] for item in all_topics]
    scores = [round(item["score"] * 100, 1) for item in all_topics]
    colors = ["#0EA5E9" if item["detected"] else "#CBD5E1" for item in all_topics]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{s:.1f}%" for s in scores],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_vline(
        x=threshold * 100,
        line_width=2,
        line_dash="dot",
        line_color="#EF4444",
        annotation_text=f"Threshold ({threshold * 100:.0f}%)",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Multi-Label Travel Topic Detection Scores (%)",
        xaxis=dict(title="Zero-Shot Entailment Score (%)", range=[0, 114], gridcolor="#E2E8F0"),
        yaxis=dict(autorange="reversed"),
        height=max(320, 44 * len(labels) + 80),
        margin=dict(l=20, r=50, t=50, b=35),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def plot_topic_radar(topic_result: dict[str, Any]) -> go.Figure:
    """Render a polar radar profile of travel topics mentioned in a review."""
    all_topics = topic_result.get("all_topics", [])
    if not all_topics:
        return go.Figure()

    categories = [item["topic"] for item in all_topics]
    values = [round(item["score"] * 100, 1) for item in all_topics]
    # Close the radar polygon
    categories_closed = categories + [categories[0]]
    values_closed = values + [values[0]]

    fig = go.Figure(
        go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(14, 165, 233, 0.22)",
            line=dict(color="#0284C7", width=2.5),
            name="Topic Relevance",
        )
    )
    fig.update_layout(
        title="Review Topic Footprint (Radar Profile)",
        polar=dict(radialaxis=dict(visible=True, range=[0, 100], ticksuffix="%")),
        height=360,
        margin=dict(l=45, r=45, t=55, b=35),
        paper_bgcolor="#FFFFFF",
    )
    return fig


def plot_intent_distribution(intent_result: dict[str, Any]) -> go.Figure:
    """Plot ranked probabilities across candidate user travel intents."""
    ranking = intent_result.get("ranking", [])
    labels = [f"{item.get('icon', '🧭')} {item['intent']}" for item in ranking]
    scores = [round(item["score"] * 100, 1) for item in ranking]
    colors = ["#6366F1" if idx == 0 else "#C7D2FE" for idx in range(len(ranking))]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{s:.1f}%" for s in scores],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title="User Request Intent Classification Confidence (%)",
        xaxis=dict(title="Probability (%)", range=[0, 114], gridcolor="#E2E8F0"),
        yaxis=dict(autorange="reversed"),
        height=max(310, 42 * len(labels) + 80),
        margin=dict(l=20, r=50, t=48, b=35),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def render_highlighted_entities_html(text: str, entities: list[dict[str, Any]]) -> str:
    """Render safe inline HTML highlighting non-overlapping NER and travel slot spans."""
    if not entities:
        escaped = html.escape(text)
        return (
            '<div style="padding:14px 16px;border-radius:10px;border:1px solid #E2E8F0;'
            'background:#F8FAFC;line-height:1.9;font-size:15px;">'
            f"{escaped}</div>"
        )

    ordered = sorted(entities, key=lambda e: (int(e["start"]), -(int(e["end"]) - int(e["start"]))))
    non_overlapping: list[dict[str, Any]] = []
    cursor = 0
    for ent in ordered:
        start, end = int(ent["start"]), int(ent["end"])
        if start >= cursor and end > start and end <= len(text):
            non_overlapping.append(ent)
            cursor = end

    chunks: list[str] = []
    pos = 0
    for ent in non_overlapping:
        start, end = int(ent["start"]), int(ent["end"])
        if start > pos:
            chunks.append(html.escape(text[pos:start]))

        group = str(ent.get("entity_group", "MISC")).upper()
        style = ENTITY_STYLES.get(group, ENTITY_STYLES["MISC"])
        surface = html.escape(text[start:end])
        badge = html.escape(group)
        chunks.append(
            f'<span style="background:{style["bg"]};color:{style["fg"]};'
            f'border:1px solid {style["border"]};padding:2px 7px;margin:0 2px;'
            f'border-radius:6px;font-weight:600;display:inline-block;line-height:1.45;">'
            f"{surface}"
            f'<span style="font-size:10px;font-weight:700;margin-left:5px;opacity:0.85;'
            f'text-transform:uppercase;letter-spacing:0.4px;">{badge}</span></span>'
        )
        pos = end

    if pos < len(text):
        chunks.append(html.escape(text[pos:]))

    body = "".join(chunks).replace("\n", "<br>")
    return (
        '<div style="padding:16px 18px;border-radius:10px;border:1px solid #CBD5E1;'
        'background:#FFFFFF;line-height:2.05;font-size:15px;color:#0F172A;">'
        f"{body}</div>"
    )
