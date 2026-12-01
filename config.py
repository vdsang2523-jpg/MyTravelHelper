"""Central configuration, Hugging Face model registry, taxonomies, and sample travel datasets."""

from __future__ import annotations

from typing import Any

APP_TITLE = "MyTravelHelper"
APP_SUBTITLE = "Local Hugging Face NLP Travel Assistant — Reviews, Aspects, Topics, Intents & Entities"

# Placeholder / live URL for Streamlit Community Cloud deployment (Advanced Task 4)
STREAMLIT_CLOUD_URL = "https://mytravelhelper-25127487.streamlit.app"

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "sentiment": {
        "key": "sentiment",
        "model_id": "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        "pipeline_task": "text-classification",
        "hub_filter_task": "text-classification",
        "role": "Overall & Clause-Level Travel Review Sentiment Analysis",
        "architecture": "DistilBERT Multilingual Cased (Knowledge-Distilled Student)",
        "parameters": "135M",
        "size_mb": 516.2,
        "languages": "12 languages (EN, FR, DE, ES, IT, PT, JA, ZH, AR, HI, ID, MS) + 104-lang mBERT vocab",
        "license": "Apache-2.0",
        "hub_url": "https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        "reasons_for_choice": (
            "Outputs calibrated 3-class probabilities (positive, neutral, negative) essential for "
            "separating neutral factual travel statements from polarized opinions, supports international "
            "multilingual reviews, and runs ~2x faster on CPU than full BERT/XLM-R models."
        ),
    },
    "zero_shot": {
        "key": "zero_shot",
        "model_id": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "pipeline_task": "zero-shot-classification",
        "hub_filter_task": "zero-shot-classification",
        "role": "Aspect-Based Sentiment (ABSA), Multi-Label Topic Detection & Intent Classification",
        "architecture": "DeBERTa-v3-base fine-tuned on MNLI + FEVER-NLI + ANLI",
        "parameters": "184M",
        "size_mb": 351.8,
        "languages": "English (en)",
        "license": "MIT",
        "hub_url": "https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "reasons_for_choice": (
            "Trained on 885k NLI pairs (MNLI, FEVER, ANLI), delivering top-tier zero-shot reasoning "
            "while shipping compact FP16 safetensors (~352 MB vs. 1.55 GB for bart-large-mnli). "
            "Enables one shared NLI backbone to power ABSA, topic detection, and intent classification on CPU."
        ),
    },
    "ner": {
        "key": "ner",
        "model_id": "dslim/distilbert-NER",
        "pipeline_task": "token-classification",
        "hub_filter_task": "token-classification",
        "role": "Named Entity Recognition (Locations, Hotels/Airlines, Persons, Landmarks)",
        "architecture": "DistilBERT-base-cased fine-tuned on CoNLL-2003 NER",
        "parameters": "65M",
        "size_mb": 248.7,
        "languages": "English (en) + Latin-script proper nouns (e.g., Da Nang, Hanoi, Paris, Tokyo)",
        "license": "Apache-2.0",
        "hub_url": "https://huggingface.co/dslim/distilbert-NER",
        "reasons_for_choice": (
            "Compact 65M-parameter distilled NER model (~249 MB) achieving near-BERT accuracy on "
            "LOC, ORG, PER, and MISC entities with sub-100 ms CPU latency, ideal for real-time "
            "Streamlit interaction and Streamlit Community Cloud memory limits."
        ),
    },
}

# Default hospitality & travel aspects for Aspect-Based Sentiment Analysis (Advanced Task 1)
DEFAULT_ASPECTS: list[str] = [
    "Price",
    "Service",
    "Rooms",
    "Food",
    "Location",
    "Cleanliness",
    "Amenities",
]

ASPECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "price": (
        "price",
        "pricing",
        "cost",
        "value",
        "expensive",
        "overpriced",
        "cheap",
        "affordable",
        "budget",
        "rate",
        "fee",
        "charge",
        "worth",
        "money",
        "$",
        "€",
        "usd",
        "vnd",
    ),
    "service": (
        "service",
        "staff",
        "reception",
        "front desk",
        "concierge",
        "waiter",
        "waitress",
        "host",
        "manager",
        "crew",
        "helpful",
        "friendly",
        "rude",
        "check-in",
        "checkin",
        "hospitality",
        "attentive",
    ),
    "rooms": (
        "room",
        "rooms",
        "suite",
        "bed",
        "mattress",
        "pillow",
        "bathroom",
        "shower",
        "balcony",
        "view",
        "spacious",
        "cramped",
        "air conditioning",
        "ac",
        "soundproof",
        "noisy",
        "accommodation",
    ),
    "food": (
        "food",
        "breakfast",
        "dinner",
        "lunch",
        "buffet",
        "restaurant",
        "meal",
        "dining",
        "coffee",
        "drinks",
        "cocktails",
        "menu",
        "cuisine",
        "delicious",
        "bland",
        "tasty",
        "seafood",
    ),
    "location": (
        "location",
        "located",
        "beach",
        "beachfront",
        "downtown",
        "center",
        "central",
        "walk",
        "walking",
        "distance",
        "airport",
        "metro",
        "station",
        "neighborhood",
        "close to",
        "near",
    ),
    "cleanliness": (
        "clean",
        "cleanliness",
        "spotless",
        "dirty",
        "filthy",
        "tidy",
        "stain",
        "dust",
        "smell",
        "odor",
        "hygiene",
        "housekeeping",
        "fresh",
        "mold",
    ),
    "amenities": (
        "pool",
        "swimming",
        "wifi",
        "wi-fi",
        "internet",
        "gym",
        "fitness",
        "spa",
        "parking",
        "shuttle",
        "elevator",
        "lounge",
        "rooftop",
        "facilities",
        "amenities",
    ),
}

# Travel Review Topic Taxonomy (Advanced Task 3)
TRAVEL_TOPICS: list[str] = [
    "Accommodation & Rooms",
    "Food & Dining",
    "Customer Service & Staff",
    "Price & Value for Money",
    "Location & Surroundings",
    "Cleanliness & Hygiene",
    "Transportation & Flights",
    "Sightseeing & Attractions",
]

# User Travel Request Intent Taxonomy (Advanced Task 2)
USER_INTENTS: dict[str, dict[str, str]] = {
    "Flight Booking": {
        "code": "book_flight",
        "icon": "✈️",
        "description": "Search, compare, or reserve domestic and international airline tickets.",
        "action_hint": "Verify origin, destination, departure/return dates, passenger count, and cabin class.",
    },
    "Hotel Reservation": {
        "code": "book_hotel",
        "icon": "🏨",
        "description": "Find or book hotels, resorts, hostels, or vacation rentals.",
        "action_hint": "Check destination city, check-in/out dates, room count, budget per night, and amenities.",
    },
    "Multi-Day Itinerary Planning": {
        "code": "plan_itinerary",
        "icon": "🗺️",
        "description": "Design a multi-day sightseeing schedule or travel route across destinations.",
        "action_hint": "Organize day-by-day highlights balancing sightseeing pace, transit time, and local dining.",
    },
    "Restaurant Recommendation": {
        "code": "find_restaurant",
        "icon": "🍽️",
        "description": "Discover local cuisine, cafes, street food, or fine dining spots.",
        "action_hint": "Filter dining venues by neighborhood, cuisine specialty, dietary needs, and price range.",
    },
    "Sightseeing & Activities": {
        "code": "discover_attractions",
        "icon": "🏛️",
        "description": "Explore landmarks, museums, beaches, guided tours, or cultural experiences.",
        "action_hint": "Suggest top-rated attractions, opening hours, ticket options, and best visiting times.",
    },
    "Local Transport & Directions": {
        "code": "ground_transport",
        "icon": "🚆",
        "description": "Navigate airport transfers, trains, metro passes, taxis, or car rentals.",
        "action_hint": "Compare transit duration, fare cost, and pickup/drop-off convenience.",
    },
    "Budget & Cost Inquiry": {
        "code": "budget_inquiry",
        "icon": "💳",
        "description": "Estimate total trip expenses, currency exchange, or affordability.",
        "action_hint": "Break down estimated accommodation, flight, meal, and activity costs per traveler.",
    },
    "Booking Modification or Cancellation": {
        "code": "modify_cancel_booking",
        "icon": "🔄",
        "description": "Change travel dates, reschedule reservations, request refunds, or cancel bookings.",
        "action_hint": "Locate booking reference/provider, check fare/cancellation policy, and confirm changes.",
    },
}

ENTITY_STYLES: dict[str, dict[str, str]] = {
    "LOC": {"label": "Location", "bg": "#DBEAFE", "fg": "#1E40AF", "border": "#93C5FD"},
    "ORG": {"label": "Organization", "bg": "#FCE7F3", "fg": "#9D174D", "border": "#F9A8D4"},
    "PER": {"label": "Person", "bg": "#FEF3C7", "fg": "#92400E", "border": "#FCD34D"},
    "MISC": {"label": "Misc / Cultural", "bg": "#E0E7FF", "fg": "#3730A3", "border": "#A5B4FC"},
    "DATE": {"label": "Date / Duration", "bg": "#DCFCE7", "fg": "#166534", "border": "#86EFAC"},
    "MONEY": {"label": "Budget / Price", "bg": "#CCFBF1", "fg": "#115E59", "border": "#5EEAD4"},
    "PARTY": {"label": "Travelers / Rooms", "bg": "#F3E8FF", "fg": "#6B21A8", "border": "#D8B4FE"},
}

SENTIMENT_COLORS: dict[str, str] = {
    "Positive": "#10B981",
    "Neutral": "#F59E0B",
    "Negative": "#EF4444",
    "Not Mentioned": "#94A3B8",
}

SAMPLE_REVIEWS: list[dict[str, str]] = [
    {
        "title": "Mixed Resort Review — Da Nang Beach Hotel (Ideal for ABSA)",
        "destination": "Da Nang, Vietnam",
        "text": (
            "We stayed 4 nights at the oceanfront resort in Da Nang. The rooms were spacious, modern, "
            "and spotless with a breathtaking balcony view of My Khe Beach, and the front desk staff "
            "provided warm, attentive service throughout our stay. However, the breakfast buffet food "
            "was cold and repetitive, and the nightly room price of $280 felt overpriced for the value."
        ),
    },
    {
        "title": "Glowing Boutique Stay — Kyoto Ryokan",
        "destination": "Kyoto, Japan",
        "text": (
            "Absolutely magical stay near Gion in Kyoto! Walking distance to historic temples and metro "
            "stations. Every kaiseki dinner meal was delicious, housekeeping kept the tatami rooms "
            "immaculately clean, and the hosts went above and beyond at a very reasonable rate."
        ),
    },
    {
        "title": "Disappointing Budget Hotel & Airport Transfer — Paris",
        "destination": "Paris, France",
        "text": (
            "Terrible experience from start to finish. Our airport shuttle arrived 50 minutes late, "
            "the reception staff was dismissive during check-in, the bathroom had a damp smell and "
            "broken shower, and the hotel Wi-Fi barely worked. Only positive was being close to the metro."
        ),
    },
    {
        "title": "Multilingual Review — French Bistro & Hotel (Nice)",
        "destination": "Nice, France",
        "text": (
            "L'hôtel à Nice était magnifique avec un personnel très accueillant, une chambre très propre "
            "et un excellent petit-déjeuner face à la mer."
        ),
    },
]

SAMPLE_REQUESTS: list[dict[str, str]] = [
    {
        "title": "Flight Booking Request (Origin → Destination, Dates, Airline, Budget)",
        "text": (
            "Can you find a round-trip flight from Ho Chi Minh City to Tokyo for 2 adults "
            "from October 10 to October 18 under $950 with Vietnam Airlines or ANA?"
        ),
    },
    {
        "title": "Hotel Reservation Request (Location, Duration, Party, Amenities)",
        "text": (
            "Please book a beachfront hotel in Da Nang near My Khe Beach for a family of 4 "
            "for 3 nights starting July 15 under $180 per night with a swimming pool."
        ),
    },
    {
        "title": "Multi-Day Itinerary Planning Request",
        "text": (
            "Help Anna Nguyen and David plan a 5 days cultural and street food itinerary "
            "in Hanoi, Ha Long Bay, and Ninh Binh next month with a budget of $600."
        ),
    },
    {
        "title": "Booking Modification / Cancellation Request",
        "text": (
            "I need to reschedule my Hilton Singapore reservation for 2 guests from May 4 "
            "to May 12 or request a refund if rooms are unavailable."
        ),
    },
]
