import json
import os
import string
from typing import Dict, List, Optional, Tuple

import altair as alt
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

# -----------------------------------------------------------------------------
# Configuration & Constants
# -----------------------------------------------------------------------------
DEFAULT_MODEL_PATH = "next_word_LSTM.pt"
DEFAULT_VOCAB_PATH = "word_index.json"
DEFAULT_DATA_PATH = "qoute_dataset.csv"
DEFAULT_MAX_LEN = 745

# Exact Keras Tokenizer punctuation/filter preprocessing from Next_word_predict.ipynb
PUNCT_TABLE = str.maketrans("", "", string.punctuation)
KERAS_FILTERS = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'
FILTER_TABLE = str.maketrans(KERAS_FILTERS, " " * len(KERAS_FILTERS))

RECORDED_RNN_METRICS = [
    {"epoch": 1, "loss": 6.7096, "acc": 0.0614},
    {"epoch": 2, "loss": 5.9526, "acc": 0.0987},
    {"epoch": 3, "loss": 5.6086, "acc": 0.1134},
    {"epoch": 4, "loss": 5.3180, "acc": 0.1256},
    {"epoch": 5, "loss": 5.0556, "acc": 0.1365},
    {"epoch": 6, "loss": 4.8063, "acc": 0.1494},
    {"epoch": 7, "loss": 4.5740, "acc": 0.1628},
    {"epoch": 8, "loss": 4.3556, "acc": 0.1812},
    {"epoch": 9, "loss": 4.1526, "acc": 0.2015},
    {"epoch": 10, "loss": 3.9662, "acc": 0.2242},
]


# -----------------------------------------------------------------------------
# Model Definitions
# -----------------------------------------------------------------------------
class NextWordRNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(self.embedding(x))
        return self.fc(out[:, -1, :])


class NextWordLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(self.embedding(x))
        return self.fc(out[:, -1, :])


# -----------------------------------------------------------------------------
# Artifact Loading (Cached)
# -----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    return text.lower().translate(PUNCT_TABLE)


def text_to_sequence(text: str, word_index: Dict[str, int], num_words: int) -> List[int]:
    normalized = clean_text(text).translate(FILTER_TABLE)
    return [
        word_index[w]
        for w in normalized.split()
        if w in word_index and word_index[w] < num_words
    ]


@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    keys = list(state_dict.keys())
    vocab_size, embed_dim = state_dict["embedding.weight"].shape

    if any(k.startswith("lstm.") for k in keys):
        hidden_dim = state_dict["lstm.weight_hh_l0"].shape[1]
        model = NextWordLSTM(vocab_size, embed_dim, hidden_dim).to(device)
        arch_name = "NextWordLSTM"
    elif any(k.startswith("rnn.") for k in keys):
        hidden_dim = state_dict["rnn.weight_hh_l0"].shape[1]
        model = NextWordRNN(vocab_size, embed_dim, hidden_dim).to(device)
        arch_name = "NextWordRNN"
    else:
        raise ValueError(f"Unsupported checkpoint keys: {keys}")

    model.load_state_dict(state_dict)
    model.eval()

    meta = {
        "file": os.path.basename(model_path),
        "arch": arch_name,
        "vocab_size": int(vocab_size),
        "embed_dim": int(embed_dim),
        "hidden_dim": int(hidden_dim),
        "params": int(sum(p.numel() for p in model.parameters())),
        "device": str(device).upper(),
        "shapes": {k: tuple(v.shape) for k, v in state_dict.items()},
    }
    return model, device, meta


@st.cache_resource(show_spinner=False)
def load_vocabulary(vocab_path: str, data_path: str) -> Tuple[Dict[str, int], Dict[int, str]]:
    if os.path.exists(vocab_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        word_index = {str(k): int(v) for k, v in raw.items()}
    elif os.path.exists(data_path):
        # Fallback: rebuild if word_index.json is missing
        from collections import Counter

        df = pd.read_csv(data_path)
        counter: Counter = Counter()
        for quote in df["quote"].astype(str):
            normalized = clean_text(quote).translate(FILTER_TABLE)
            counter.update(normalized.split())
        word_index = {w: i + 1 for i, (w, _) in enumerate(counter.most_common())}
    else:
        raise FileNotFoundError(
            f"Neither '{vocab_path}' nor '{data_path}' was found in the project directory."
        )

    index_to_word = {idx: word for word, idx in word_index.items()}
    return word_index, index_to_word


@st.cache_data(show_spinner=False)
def load_sample_quotes(data_path: str) -> Optional[dict]:
    if not os.path.exists(data_path):
        return None
    df = pd.read_csv(data_path)
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "samples": df[["quote", "Author"]].head(5).to_dict(orient="records")
        if "Author" in df.columns
        else [{"quote": q, "Author": ""} for q in df["quote"].head(5).tolist()],
    }


def preprocess_and_pad(
    text: str,
    word_index: Dict[str, int],
    device: torch.device,
    num_words: int,
    max_len: int = DEFAULT_MAX_LEN,
) -> torch.Tensor:
    seq = text_to_sequence(text, word_index, num_words)
    if len(seq) > max_len:
        seq = seq[-max_len:]
    else:
        seq = [0] * (max_len - len(seq)) + seq
    return torch.tensor([seq], dtype=torch.long, device=device)


def predict_next_words(
    model: nn.Module,
    word_index: Dict[str, int],
    index_to_word: Dict[int, str],
    device: torch.device,
    num_words: int,
    text: str,
    top_k: int = 5,
    max_len: int = DEFAULT_MAX_LEN,
) -> List[Tuple[str, float]]:
    x = preprocess_and_pad(text, word_index, device, num_words, max_len)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        probs[0] = 0.0
        top_probs, top_idxs = torch.topk(probs, k=top_k)

    return [
        (index_to_word.get(idx.item(), "<UNK>"), float(prob.item()))
        for idx, prob in zip(top_idxs, top_probs)
    ]


def generate_continuation(
    model: nn.Module,
    word_index: Dict[str, int],
    index_to_word: Dict[int, str],
    device: torch.device,
    num_words: int,
    seed_text: str,
    n_words: int = 10,
    strategy: str = "Greedy",
    temperature: float = 0.8,
    max_len: int = DEFAULT_MAX_LEN,
) -> List[str]:
    output = seed_text.strip()
    generated: List[str] = []

    for _ in range(n_words):
        x = preprocess_and_pad(output, word_index, device, num_words, max_len)
        with torch.no_grad():
            logits = model(x).squeeze(0)
            logits[0] = float("-inf")
            if strategy == "Greedy":
                next_idx = int(torch.argmax(logits).item())
            else:
                scaled = logits / max(temperature, 1e-4)
                probs = torch.softmax(scaled, dim=-1)
                next_idx = int(torch.multinomial(probs, num_samples=1).item())

        word = index_to_word.get(next_idx, "<UNK>")
        generated.append(word)
        output = f"{output} {word}" if output else word

    return generated


# -----------------------------------------------------------------------------
# Premium Custom CSS
# -----------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg: #070B14;
    --surface: rgba(17, 24, 39, 0.72);
    --surface-solid: #111827;
    --border: rgba(148, 163, 184, 0.14);
    --border-accent: rgba(129, 140, 248, 0.35);
    --text: #F8FAFC;
    --muted: #94A3B8;
    --accent-1: #6366F1;
    --accent-2: #8B5CF6;
    --accent-3: #38BDF8;
    --success: #34D399;
}

/* Global canvas */
.stApp {
    background:
        radial-gradient(900px 500px at 15% -10%, rgba(99, 102, 241, 0.18), transparent 60%),
        radial-gradient(800px 450px at 85% 0%, rgba(139, 92, 246, 0.14), transparent 55%),
        radial-gradient(700px 500px at 50% 105%, rgba(56, 189, 248, 0.08), transparent 60%),
        var(--bg);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text);
}

/* Tighten top padding & constrain content width */
.block-container {
    max-width: 1120px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

/* Hide default Streamlit chrome */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent;
}

/* Hero header */
.hero-wrap {
    text-align: center;
    padding: 0.75rem 1rem 1.25rem 1rem;
    margin-bottom: 0.5rem;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.32rem 0.85rem;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.12);
    border: 1px solid rgba(129, 140, 248, 0.28);
    color: #C7D2FE;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.9rem;
}
.hero-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--success);
    box-shadow: 0 0 10px rgba(52, 211, 153, 0.85);
    display: inline-block;
}
.hero-title {
    font-size: clamp(2rem, 4vw, 3.1rem);
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.12;
    margin: 0 0 0.65rem 0;
    background: linear-gradient(135deg, #FFFFFF 20%, #C7D2FE 60%, #A78BFA 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    color: var(--muted);
    font-size: 1.02rem;
    max-width: 650px;
    margin: 0 auto 1.15rem auto;
    line-height: 1.55;
}

/* Status pills */
.status-row {
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin-top: 0.2rem;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.3rem 0.78rem;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid var(--border);
    color: #CBD5E1;
    font-size: 0.78rem;
    font-weight: 500;
}
.status-pill strong {
    color: #F8FAFC;
    font-weight: 600;
}

/* Glass cards */
.glass-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 1.45rem 1.55rem;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
    margin-bottom: 1rem;
}
.pred-hero {
    background:
        linear-gradient(145deg, rgba(99, 102, 241, 0.16), rgba(139, 92, 246, 0.08)),
        var(--surface);
    border: 1px solid var(--border-accent);
    border-radius: 20px;
    padding: 1.8rem 1.5rem;
    text-align: center;
    box-shadow: 0 16px 40px rgba(79, 70, 229, 0.18);
    margin-bottom: 1rem;
}
.pred-label {
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #A5B4FC;
    margin-bottom: 0.5rem;
}
.pred-word {
    font-size: clamp(2.1rem, 4vw, 3rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0.1rem 0 0.65rem 0;
    background: linear-gradient(135deg, #FFFFFF 0%, #C7D2FE 65%, #38BDF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.pred-conf {
    display: inline-block;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    background: rgba(52, 211, 153, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: #6EE7B7;
    font-size: 0.84rem;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
}

/* KPI grid cards */
.kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.kpi-card:hover {
    border-color: var(--border-accent);
    transform: translateY(-2px);
}
.kpi-label {
    color: var(--muted);
    font-size: 0.78rem;
    font-weight: 500;
    margin-bottom: 0.35rem;
}
.kpi-value {
    color: var(--text);
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    font-family: 'Inter', sans-serif;
}
.kpi-sub {
    color: #6EE7B7;
    font-size: 0.78rem;
    font-weight: 600;
    margin-top: 0.25rem;
    font-family: 'JetBrains Mono', monospace;
}

/* Generated text card */
.gen-card {
    background:
        linear-gradient(135deg, rgba(99, 102, 241, 0.12), rgba(15, 23, 42, 0.82)),
        var(--surface);
    border: 1px solid var(--border-accent);
    border-radius: 18px;
    padding: 1.6rem 1.8rem;
    font-size: 1.28rem;
    line-height: 1.7;
    color: #F8FAFC;
    box-shadow: 0 12px 32px rgba(79, 70, 229, 0.16);
    margin-top: 1rem;
}
.gen-seed {
    color: #94A3B8;
    font-weight: 500;
}
.gen-new {
    color: #FFFFFF;
    font-weight: 700;
}

/* Quote card */
.quote-item {
    border-left: 2px solid var(--accent-1);
    padding: 0.45rem 0 0.45rem 0.9rem;
    margin-bottom: 0.75rem;
    color: #CBD5E1;
    font-size: 0.9rem;
    line-height: 1.5;
}
.quote-author {
    color: #818CF8;
    font-size: 0.78rem;
    font-weight: 600;
    margin-top: 0.2rem;
}

/* Inputs */
.stTextInput > div > div > input {
    background: rgba(15, 23, 42, 0.85) !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    border-radius: 12px !important;
    color: #F8FAFC !important;
    padding: 0.72rem 0.95rem !important;
    font-size: 1rem !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
.stTextInput > div > div > input:focus {
    border-color: #818CF8 !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.22) !important;
}

/* Buttons */
.stButton > button {
    border-radius: 10px !important;
    border: 1px solid rgba(148, 163, 184, 0.2) !important;
    background: rgba(30, 41, 59, 0.72) !important;
    color: #E2E8F0 !important;
    font-weight: 500 !important;
    transition: all 0.18s ease !important;
}
.stButton > button:hover {
    border-color: rgba(129, 140, 248, 0.55) !important;
    background: rgba(79, 70, 229, 0.22) !important;
    color: #FFFFFF !important;
    transform: translateY(-1px);
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1, #8B5CF6) !important;
    border: 1px solid rgba(165, 180, 252, 0.35) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 8px 22px rgba(99, 102, 241, 0.32) !important;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #4F46E5, #7C3AED) !important;
    box-shadow: 0 10px 28px rgba(99, 102, 241, 0.45) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.45rem;
    background: rgba(15, 23, 42, 0.65);
    padding: 0.38rem;
    border-radius: 14px;
    border: 1px solid var(--border);
    justify-content: center;
    margin-bottom: 1.25rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 0.5rem 1.2rem;
    color: var(--muted);
    font-weight: 600;
    font-size: 0.9rem;
    border: none !important;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.28), rgba(139, 92, 246, 0.22)) !important;
    color: #FFFFFF !important;
    box-shadow: inset 0 0 0 1px rgba(129, 140, 248, 0.4);
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Section caption helper */
.section-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #818CF8;
    margin-bottom: 0.35rem;
}
.app-footer {
    text-align: center;
    color: #64748B;
    font-size: 0.8rem;
    margin-top: 2.5rem;
    padding-top: 1.25rem;
    border-top: 1px solid rgba(148, 163, 184, 0.1);
}
</style>
"""


# -----------------------------------------------------------------------------
# Main App
# -----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Next-Word Prediction Studio",
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Load model & vocabulary automatically (zero upload prompts!)
    try:
        model, device, meta = load_model(DEFAULT_MODEL_PATH)
        word_index, index_to_word = load_vocabulary(DEFAULT_VOCAB_PATH, DEFAULT_DATA_PATH)
        sample_info = load_sample_quotes(DEFAULT_DATA_PATH)
    except Exception as exc:
        st.error(f"Startup error: {exc}")
        st.stop()

    # Hero header
    st.markdown(
        f"""
        <div class="hero-wrap">
            <div class="hero-badge">
                <span class="hero-dot"></span>
                PyTorch &bull; {meta['arch']} &bull; Ready
            </div>
            <h1 class="hero-title">Next-Word Prediction Studio</h1>
            <p class="hero-sub">
                Type any phrase to predict the most likely next word or generate a continuation
                using a PyTorch sequence model trained on 3,038 curated quotes.
            </p>
            <div class="status-row">
                <span class="status-pill">Model: <strong>{meta['file']}</strong></span>
                <span class="status-pill">Vocabulary: <strong>{len(word_index):,} words</strong></span>
                <span class="status-pill">Parameters: <strong>{meta['params']:,}</strong></span>
                <span class="status-pill">Device: <strong>{meta['device']}</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_predict, tab_generate, tab_insights = st.tabs(
        ["Next-Word Predictor", "Text Generator", "Model & Insights"]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Next-Word Predictor
    # -------------------------------------------------------------------------
    with tab_predict:
        if "prompt_input" not in st.session_state:
            st.session_state.prompt_input = "the world as we have"
        if "pending_prompt" in st.session_state:
            st.session_state.prompt_input = st.session_state.pop("pending_prompt")

        in_col, k_col = st.columns([4, 1], vertical_alignment="bottom")
        with in_col:
            prompt = st.text_input(
                "Enter your phrase",
                key="prompt_input",
                placeholder="Start typing a phrase, e.g. it is our...",
            )
        with k_col:
            top_k = st.slider("Top-K words", min_value=3, max_value=12, value=5)

        st.markdown(
            '<div class="section-eyebrow" style="margin-top:0.2rem;">Quick examples</div>',
            unsafe_allow_html=True,
        )
        examples = [
            "what are you",
            "the world as we have",
            "it is our",
            "there are only two ways",
        ]
        ex_cols = st.columns(len(examples))
        for col, ex in zip(ex_cols, examples):
            if col.button(f'"{ex}"', key=f"ex_{ex}", width="stretch"):
                st.session_state.pending_prompt = ex
                st.rerun()

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

        if not prompt.strip():
            st.markdown(
                '<div class="glass-card" style="text-align:center;color:#94A3B8;">'
                "Type a phrase above to see real-time next-word predictions."
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            preds = predict_next_words(
                model,
                word_index,
                index_to_word,
                device,
                meta["vocab_size"],
                prompt,
                top_k=top_k,
                max_len=DEFAULT_MAX_LEN,
            )
            best_word, best_prob = preds[0]

            left, right = st.columns([1.05, 1.65], gap="large")
            with left:
                st.markdown(
                    f"""
                    <div class="pred-hero">
                        <div class="pred-label">Most Likely Next Word</div>
                        <div class="pred-word">{best_word}</div>
                        <span class="pred-conf">{best_prob * 100:.2f}% confidence</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown(
                    '<div class="section-eyebrow">Click to append &amp; keep writing</div>',
                    unsafe_allow_html=True,
                )
                chip_cols = st.columns(3)
                for idx, (word, _) in enumerate(preds[:6]):
                    if chip_cols[idx % 3].button(
                        f"+ {word}",
                        key=f"chip_{idx}_{word}",
                        width="stretch",
                    ):
                        st.session_state.pending_prompt = f"{prompt.strip()} {word}"
                        st.rerun()

            with right:
                pred_df = pd.DataFrame(
                    [
                        {
                            "Word": w,
                            "Probability": p,
                            "Confidence (%)": round(p * 100, 2),
                        }
                        for w, p in preds
                    ]
                )
                chart = (
                    alt.Chart(pred_df)
                    .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                    .encode(
                        x=alt.X(
                            "Probability:Q",
                            axis=alt.Axis(
                                format="%",
                                title="Predicted Probability",
                                labelColor="#94A3B8",
                                titleColor="#CBD5E1",
                                gridColor="rgba(148,163,184,0.12)",
                            ),
                        ),
                        y=alt.Y(
                            "Word:N",
                            sort="-x",
                            axis=alt.Axis(
                                title=None,
                                labelColor="#F8FAFC",
                                labelFontSize=13,
                                labelFontWeight=600,
                            ),
                        ),
                        color=alt.Color(
                            "Probability:Q",
                            scale=alt.Scale(range=["#4F46E5", "#8B5CF6", "#38BDF8"]),
                            legend=None,
                        ),
                        tooltip=[
                            alt.Tooltip("Word:N", title="Candidate"),
                            alt.Tooltip("Confidence (%):Q", title="Confidence (%)"),
                        ],
                    )
                    .properties(
                        height=max(245, 38 * len(pred_df)),
                        background="transparent",
                    )
                    .configure_view(strokeOpacity=0)
                    .configure(padding={"left": 6, "right": 12, "top": 12, "bottom": 6})
                )
                st.markdown('<div class="section-eyebrow">Top candidates</div>', unsafe_allow_html=True)
                st.altair_chart(chart, width="stretch")

                with st.expander("View exact probabilities table"):
                    st.dataframe(pred_df, width="stretch", hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 2: Text Generator
    # -------------------------------------------------------------------------
    with tab_generate:
        st.markdown(
            '<div class="section-eyebrow">Auto-regressive text continuation</div>',
            unsafe_allow_html=True,
        )
        seed_text = st.text_input(
            "Seed phrase",
            value="are you a",
            placeholder="Starting text to continue...",
        )

        g1, g2, g3 = st.columns([1.2, 1.4, 1.2])
        with g1:
            n_words = st.slider("Words to generate", min_value=1, max_value=30, value=10)
        with g2:
            strategy = st.radio(
                "Decoding strategy",
                options=["Greedy", "Temperature Sampling"],
                horizontal=True,
            )
        with g3:
            temperature = st.slider(
                "Temperature",
                min_value=0.1,
                max_value=2.0,
                value=0.8,
                step=0.1,
                disabled=(strategy == "Greedy"),
                help="Lower = more deterministic, higher = more creative.",
            )

        if st.button("Generate Continuation", type="primary", width="stretch"):
            if not seed_text.strip():
                st.warning("Please enter a seed phrase first.")
            else:
                with st.spinner("Generating next words..."):
                    generated_words = generate_continuation(
                        model,
                        word_index,
                        index_to_word,
                        device,
                        meta["vocab_size"],
                        seed_text=seed_text,
                        n_words=n_words,
                        strategy=strategy,
                        temperature=temperature,
                        max_len=DEFAULT_MAX_LEN,
                    )
                st.markdown(
                    f"""
                    <div class="gen-card">
                        <div class="pred-label" style="margin-bottom:0.65rem;">Generated Output ({strategy})</div>
                        <span class="gen-seed">{seed_text.strip()}</span>
                        <span class="gen-new"> {' '.join(generated_words)}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # -------------------------------------------------------------------------
    # TAB 3: Model & Insights
    # -------------------------------------------------------------------------
    with tab_insights:
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">RNN Final Loss (10 ep)</div>
                <div class="kpi-value">3.9662</div>
                <div class="kpi-sub">↓ from 6.7096</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        k2.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">RNN Final Acc (10 ep)</div>
                <div class="kpi-value">22.42%</div>
                <div class="kpi-sub">↑ from 6.14%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        k3.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">LSTM Final Loss (100 ep)</div>
                <div class="kpi-value">0.2592</div>
                <div class="kpi-sub">↓ from 6.7890</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        k4.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">LSTM Final Acc (100 ep)</div>
                <div class="kpi-value">94.84%</div>
                <div class="kpi-sub">↑ from 5.19%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

        rnn_df = pd.DataFrame(RECORDED_RNN_METRICS)
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown('<div class="section-eyebrow">RNN Training Loss (10 Epochs)</div>', unsafe_allow_html=True)
            loss_chart = (
                alt.Chart(rnn_df)
                .mark_line(point=True, strokeWidth=2.5, color="#818CF8")
                .encode(
                    x=alt.X("epoch:O", title="Epoch", axis=alt.Axis(labelColor="#94A3B8", titleColor="#CBD5E1")),
                    y=alt.Y("loss:Q", title="Cross-Entropy Loss", axis=alt.Axis(labelColor="#94A3B8", titleColor="#CBD5E1", gridColor="rgba(148,163,184,0.12)")),
                    tooltip=["epoch", "loss", "acc"],
                )
                .properties(height=260, background="transparent")
                .configure_view(strokeOpacity=0)
            )
            st.altair_chart(loss_chart, width="stretch")

        with c2:
            st.markdown('<div class="section-eyebrow">RNN Training Accuracy (10 Epochs)</div>', unsafe_allow_html=True)
            acc_chart = (
                alt.Chart(rnn_df)
                .mark_line(point=True, strokeWidth=2.5, color="#34D399")
                .encode(
                    x=alt.X("epoch:O", title="Epoch", axis=alt.Axis(labelColor="#94A3B8", titleColor="#CBD5E1")),
                    y=alt.Y("acc:Q", title="Accuracy", axis=alt.Axis(format="%", labelColor="#94A3B8", titleColor="#CBD5E1", gridColor="rgba(148,163,184,0.12)")),
                    tooltip=["epoch", "loss", "acc"],
                )
                .properties(height=260, background="transparent")
                .configure_view(strokeOpacity=0)
            )
            st.altair_chart(acc_chart, width="stretch")

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        d1, d2 = st.columns([1, 1.15], gap="large")
        with d1:
            st.markdown('<div class="section-eyebrow">Loaded Checkpoint Architecture</div>', unsafe_allow_html=True)
            shapes_df = pd.DataFrame(
                [{"Layer": k, "Tensor Shape": str(v)} for k, v in meta["shapes"].items()]
            )
            st.dataframe(shapes_df, width="stretch", hide_index=True)
            st.caption(
                f"Active checkpoint `{meta['file']}` stores `{meta['arch']}` weights "
                f"({meta['embed_dim']}-dim embedding, {meta['hidden_dim']}-dim hidden state, "
                f"{meta['vocab_size']:,} output classes, max sequence length {DEFAULT_MAX_LEN})."
            )

        with d2:
            st.markdown('<div class="section-eyebrow">Sample Quotes from Corpus</div>', unsafe_allow_html=True)
            if sample_info:
                for item in sample_info["samples"]:
                    author = item.get("Author") or ""
                    st.markdown(
                        f"""
                        <div class="quote-item">
                            {item['quote']}
                            {f'<div class="quote-author">— {author}</div>' if author else ''}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("Using prebuilt `word_index.json` (CSV optional at runtime).")

    st.markdown(
        '<div class="app-footer">Built with PyTorch &amp; Streamlit &bull; '
        'Next-Word Prediction using RNN / LSTM &bull; '
        'Repository: github.com/iamahnaf/Next-word-prediction-using-LSTM</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
