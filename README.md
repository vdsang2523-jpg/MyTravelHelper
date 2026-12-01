# MyTravelHelper — Local Hugging Face NLP Travel Assistant

**MyTravelHelper** is a modular Python travel assistant application powered by **free Hugging Face `transformers` models running locally on CPU** (`torch` CPU build) and an interactive **Streamlit** dashboard. No paid API keys, cloud credits, or GPU hardware are required.

## Key Capabilities

### Core Features
- **Local Multi-Model NLP Pipeline**: Runs 3 compact, open-source Hugging Face models locally on CPU via `transformers.pipeline` with `@st.cache_resource` memory caching.
- **Hugging Face Hub Discovery (`huggingface_hub`)**: Programmatically searches, filters, and inspects model cards, licenses, downloads, and weight sizes via `HfApi`.
- **Interactive 5-Tab Streamlit Dashboard**: Real-time text entry, sample travel presets, interactive Plotly charts, inline entity span highlighting, and CSV batch export.

### Advanced Features Implemented
1. **Review Sentiment & Aspect-Based Sentiment Analysis (ABSA)**: Computes overall review polarity (`Positive` / `Neutral` / `Negative`, confidence, and estimated 1–5 star score) alongside clause-aware aspect sentiment for **Price, Service, Rooms, Food, Location, Cleanliness, Amenities**, and custom user-defined aspects.
2. **User Request Intent Classification & Entity Extraction**: Classifies natural-language traveler requests into 8 actionable travel intents (`Flight Booking`, `Hotel Reservation`, `Itinerary Planning`, `Restaurant Recommendation`, etc.) and extracts both Transformer NER spans (`LOC`, `ORG`, `PER`, `MISC`) and structured travel slots (`DATE`, `MONEY`, `PARTY`, `Origin → Destination`).
3. **Multi-Label Travel Topic Detection**: Identifies co-occurring review themes (`Accommodation & Rooms`, `Food & Dining`, `Customer Service & Staff`, `Price & Value`, `Transportation & Flights`, `Sightseeing & Attractions`, etc.) with adjustable entailment thresholds and radar charts.
4. **Streamlit Community Cloud Deployed**: Configured with PyTorch CPU wheel index (`--extra-index-url https://download.pytorch.org/whl/cpu`) and compact safetensors models (~1.1 GB total across all 3 models), deployed live on [Streamlit Community Cloud](https://mytravelapper-oh8ctavmq9ndm2xnbruyx3.streamlit.app/).

## Project Structure

```text
Code/
├── MyTravelHelper_Report.ipynb  # Complete presentation notebook (with executed outputs)
├── app.py                       # 5-tab Streamlit user interface
├── config.py                    # Hugging Face model registry, taxonomies & travel samples
├── validators.py                # Input validation, clause splitter & travel slot regexes
├── model_hub.py                 # huggingface_hub search, metadata & cache verification
├── nlp_engine.py                # TravelNLPEngine wrapping local CPU transformers pipelines
├── charts.py                    # Interactive Plotly charts & HTML entity span highlighter
├── test_mytravelhelper.py       # Automated pytest verification suite
├── requirements.txt             # Dependencies (configured with PyTorch CPU wheel index)
├── .streamlit/config.toml       # Clean UI theme configuration
└── .gitignore                   # Excludes __pycache__ and any local model cache files
```

> **Submission Note**: Downloaded Hugging Face model weights are stored automatically in the user's system cache (`~/.cache/huggingface/hub`) and are **never** stored inside this project folder.

## Quick Start

1. **Install dependencies (including CPU PyTorch)**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Run automated tests**:
   ```bash
   pytest -v
   ```
3. **Launch the Streamlit application**:
   ```bash
   streamlit run app.py
   ```
