import io
import os
import string
from typing import Dict, List, Optional, Tuple

import altair as alt
import pandas as pd
import streamlit as st

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
    TORCH_IMPORT_ERROR = ""
except ImportError as exc:
    TORCH_AVAILABLE = False
    TORCH_IMPORT_ERROR = str(exc)

try:
    from tensorflow.keras.preprocessing.text import Tokenizer

    TF_AVAILABLE = True
    TF_IMPORT_ERROR = ""
except ImportError as exc:
    TF_AVAILABLE = False
    TF_IMPORT_ERROR = str(exc)


# Default hyperparameters matching Next_word_predict.ipynb and next_word.ipynb
DEFAULT_MODEL_PATH = "next_word_LSTM.pt"
DEFAULT_DATA_CANDIDATES = ["qoute_dataset.csv", "quote_dataset.csv"]
DEFAULT_VOCAB_SIZE = 10000
DEFAULT_EMBED_DIM = 100
DEFAULT_HIDDEN_DIM = 150
DEFAULT_MAX_LEN = 745

PUNCT_TABLE = str.maketrans("", "", string.punctuation)

# Recorded training metrics from Next_word_predict.ipynb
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

RECORDED_LSTM_SUMMARY = {
    "epochs": 100,
    "start_loss": 6.7890,
    "end_loss": 0.2592,
    "start_acc": 0.0519,
    "end_acc": 0.9484,
}


if TORCH_AVAILABLE:

    class NextWordRNN(nn.Module):
        def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
            self.fc = nn.Linear(hidden_dim, vocab_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            embedded = self.embedding(x)
            out, _ = self.rnn(embedded)
            last_out = out[:, -1, :]
            return self.fc(last_out)

    class NextWordLSTM(nn.Module):
        def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
            self.fc = nn.Linear(hidden_dim, vocab_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            embedded = self.embedding(x)
            out, _ = self.lstm(embedded)
            last_out = out[:, -1, :]
            return self.fc(last_out)


def clean_text(text: str) -> str:
    return text.lower().translate(PUNCT_TABLE)


def find_default_dataset() -> Optional[str]:
    for candidate in DEFAULT_DATA_CANDIDATES:
        if os.path.exists(candidate):
            return candidate
    return None


@st.cache_resource(show_spinner="Loading PyTorch model...")
def load_model_from_bytes(model_bytes: bytes, source_name: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    buffer = io.BytesIO(model_bytes)
    state_dict = torch.load(buffer, map_location=device, weights_only=True)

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
        raise ValueError(
            f"Unsupported checkpoint format. Found keys: {keys}. "
            "Expected keys starting with 'rnn.' or 'lstm.'."
        )

    model.load_state_dict(state_dict)
    model.eval()

    param_count = sum(p.numel() for p in model.parameters())
    meta = {
        "source_name": source_name,
        "arch_name": arch_name,
        "vocab_size": int(vocab_size),
        "embed_dim": int(embed_dim),
        "hidden_dim": int(hidden_dim),
        "param_count": int(param_count),
        "device": str(device),
        "shapes": {k: tuple(v.shape) for k, v in state_dict.items()},
    }
    return model, device, meta


@st.cache_resource(show_spinner="Building vocabulary from dataset...")
def build_tokenizer_from_bytes(csv_bytes: bytes, vocab_size: int):
    df = pd.read_csv(io.BytesIO(csv_bytes))
    if "quote" not in df.columns:
        raise ValueError(
            f"Dataset CSV must contain a 'quote' column. Found columns: {list(df.columns)}"
        )

    quotes = df["quote"].astype(str).apply(clean_text)
    tokenizer = Tokenizer(num_words=vocab_size)
    tokenizer.fit_on_texts(quotes)

    word_index: Dict[str, int] = tokenizer.word_index
    index_to_word: Dict[int, str] = {idx: word for word, idx in word_index.items()}

    stats = {
        "num_rows": int(len(df)),
        "columns": list(df.columns),
        "unique_words": int(len(word_index)),
        "sample_quotes": df["quote"].astype(str).head(5).tolist(),
    }
    return tokenizer, word_index, index_to_word, stats


def preprocess_and_pad(
    text: str,
    tokenizer,
    device,
    max_len: int = DEFAULT_MAX_LEN,
):
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])[0]
    if len(seq) > max_len:
        seq = seq[-max_len:]
    else:
        seq = [0] * (max_len - len(seq)) + seq
    return torch.tensor([seq], dtype=torch.long, device=device)


def predict_next_words(
    model,
    tokenizer,
    index_to_word: Dict[int, str],
    device,
    text: str,
    top_k: int = 5,
    max_len: int = DEFAULT_MAX_LEN,
) -> List[Tuple[str, float]]:
    x = preprocess_and_pad(text, tokenizer, device, max_len=max_len)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        # Avoid suggesting padding token 0 if present
        probs[0] = 0.0
        top_probs, top_idxs = torch.topk(probs, k=top_k)

    return [
        (index_to_word.get(idx.item(), "<UNK>"), float(prob.item()))
        for idx, prob in zip(top_idxs, top_probs)
    ]


def generate_text(
    model,
    tokenizer,
    index_to_word: Dict[int, str],
    device,
    seed_text: str,
    n_words: int = 10,
    strategy: str = "Greedy",
    temperature: float = 1.0,
    max_len: int = DEFAULT_MAX_LEN,
) -> Tuple[str, List[str]]:
    output = seed_text.strip()
    generated: List[str] = []

    for _ in range(n_words):
        x = preprocess_and_pad(output, tokenizer, device, max_len=max_len)
        with torch.no_grad():
            logits = model(x).squeeze(0)
            logits[0] = float("-inf")
            if strategy == "Greedy":
                next_idx = int(torch.argmax(logits).item())
            else:
                scaled = logits / max(temperature, 1e-4)
                probs = torch.softmax(scaled, dim=-1)
                next_idx = int(torch.multinomial(probs, num_samples=1).item())

        next_word = index_to_word.get(next_idx, "<UNK>")
        generated.append(next_word)
        output = f"{output} {next_word}" if output else next_word

    return output, generated


def render_model_info_tab(
    model_meta: Optional[dict], data_stats: Optional[dict]
) -> None:
    st.subheader("Architecture & Loaded Artifacts")

    col1, col2 = st.columns(2)
    with col1:
        if model_meta:
            st.markdown("**Loaded Model Checkpoint**")
            st.json(
                {
                    "file": model_meta["source_name"],
                    "architecture": model_meta["arch_name"],
                    "vocab_size": model_meta["vocab_size"],
                    "embed_dim": model_meta["embed_dim"],
                    "hidden_dim": model_meta["hidden_dim"],
                    "total_parameters": f"{model_meta['param_count']:,}",
                    "device": model_meta["device"],
                }
            )
            st.markdown("**State Dict Tensor Shapes**")
            shapes_df = pd.DataFrame(
                [
                    {"Layer / Parameter": k, "Shape": str(v)}
                    for k, v in model_meta["shapes"].items()
                ]
            )
            st.dataframe(shapes_df, width="stretch", hide_index=True)
        else:
            st.info("Model checkpoint not loaded yet.")

    with col2:
        if data_stats:
            st.markdown("**Loaded Dataset & Vocabulary**")
            st.json(
                {
                    "rows": data_stats["num_rows"],
                    "columns": data_stats["columns"],
                    "unique_words": data_stats["unique_words"],
                    "padding_max_len": DEFAULT_MAX_LEN,
                }
            )
            st.markdown("**Sample Quotes**")
            for q in data_stats["sample_quotes"]:
                st.caption(f"• {q}")
        else:
            st.warning(
                "Dataset CSV (`qoute_dataset.csv`) is not loaded yet. "
                "Place it in the project directory or upload it in the sidebar "
                "so the app can rebuild the exact training vocabulary."
            )

    st.divider()
    st.subheader("Recorded Training Results (from `Next_word_predict.ipynb`)")
    st.caption(
        "Note: Both models were trained on the same 85,271 prefix→next-word sequences "
        "with `Adam(lr=1e-3)` and `CrossEntropyLoss`."
    )

    mcol1, mcol2, mcol3, mcol4 = st.columns(4)
    mcol1.metric("RNN Final Loss (Epoch 10)", "3.9662", delta="-2.7434")
    mcol2.metric("RNN Final Acc (Epoch 10)", "22.42%", delta="+16.28%")
    mcol3.metric(
        "LSTM Final Loss (Epoch 100)",
        f"{RECORDED_LSTM_SUMMARY['end_loss']:.4f}",
        delta=f"{RECORDED_LSTM_SUMMARY['end_loss'] - RECORDED_LSTM_SUMMARY['start_loss']:.4f}",
    )
    mcol4.metric(
        "LSTM Final Acc (Epoch 100)",
        f"{RECORDED_LSTM_SUMMARY['end_acc'] * 100:.2f}%",
        delta=f"+{(RECORDED_LSTM_SUMMARY['end_acc'] - RECORDED_LSTM_SUMMARY['start_acc']) * 100:.2f}%",
    )

    rnn_df = pd.DataFrame(RECORDED_RNN_METRICS)
    c1, c2 = st.columns(2)
    with c1:
        loss_chart = (
            alt.Chart(rnn_df)
            .mark_line(point=True)
            .encode(
                x=alt.X("epoch:O", title="Epoch"),
                y=alt.Y("loss:Q", title="Cross-Entropy Loss"),
                tooltip=["epoch", "loss", "acc"],
            )
            .properties(title="NextWordRNN Training Loss (10 Epochs)", height=260)
        )
        st.altair_chart(loss_chart, width="stretch")
    with c2:
        acc_chart = (
            alt.Chart(rnn_df)
            .mark_line(point=True, color="#2e7d32")
            .encode(
                x=alt.X("epoch:O", title="Epoch"),
                y=alt.Y("acc:Q", title="Accuracy", axis=alt.Axis(format="%")),
                tooltip=["epoch", "loss", "acc"],
            )
            .properties(title="NextWordRNN Training Accuracy (10 Epochs)", height=260)
        )
        st.altair_chart(acc_chart, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Next-Word Prediction",
        page_icon="✍️",
        layout="wide",
    )

    st.title("Next-Word Prediction Studio")
    st.caption(
        "Interactive Streamlit interface for the PyTorch quote-corpus next-word predictor "
        "(`NextWordRNN` / `NextWordLSTM`)."
    )

    # Sidebar: Artifact loading & settings
    st.sidebar.header("Settings")

    default_csv = find_default_dataset()
    uploaded_data = None
    if default_csv is None:
        uploaded_data = st.sidebar.file_uploader(
            "Upload `qoute_dataset.csv` (needed for word dictionary)",
            type=["csv"],
            help="The `.pt` file only saved model weights, not the word-to-index vocabulary.",
        )

    max_len = st.sidebar.number_input(
        "Max sequence length",
        min_value=10,
        max_value=2000,
        value=DEFAULT_MAX_LEN,
        step=5,
        help="Training sequences were pre-padded to 745 tokens.",
    )

    with st.sidebar.expander("Advanced: use a different model"):
        uploaded_model = st.file_uploader(
            "Replace model checkpoint (.pt)",
            type=["pt", "pth"],
            help=f"Optional override. By default, `{DEFAULT_MODEL_PATH}` is loaded automatically.",
        )

    # Dependency checks
    missing_deps = []
    if not TORCH_AVAILABLE:
        missing_deps.append(f"`torch` ({TORCH_IMPORT_ERROR})")
    if not TF_AVAILABLE:
        missing_deps.append(f"`tensorflow` ({TF_IMPORT_ERROR})")

    if missing_deps:
        st.error(
            "Missing required dependencies for live inference:\n\n"
            + "\n".join(f"- {d}" for d in missing_deps)
            + "\n\nInstall them with:\n```bash\npip install -r requirements.txt\n```"
        )
        tab_info = st.tabs(["Model & Project Info"])[0]
        with tab_info:
            render_model_info_tab(None, None)
        return

    # Load model checkpoint
    model = None
    device = None
    model_meta = None
    try:
        if uploaded_model is not None:
            model, device, model_meta = load_model_from_bytes(
                uploaded_model.getvalue(), uploaded_model.name
            )
        elif os.path.exists(DEFAULT_MODEL_PATH):
            with open(DEFAULT_MODEL_PATH, "rb") as f:
                model, device, model_meta = load_model_from_bytes(
                    f.read(), DEFAULT_MODEL_PATH
                )
        else:
            st.sidebar.warning(
                f"`{DEFAULT_MODEL_PATH}` not found. Upload a `.pt` checkpoint above."
            )
    except Exception as exc:
        st.sidebar.error(f"Failed to load model: {exc}")

    # Load dataset / rebuild tokenizer
    tokenizer = None
    index_to_word = None
    data_stats = None
    vocab_size = model_meta["vocab_size"] if model_meta else DEFAULT_VOCAB_SIZE

    try:
        if uploaded_data is not None:
            tokenizer, _, index_to_word, data_stats = build_tokenizer_from_bytes(
                uploaded_data.getvalue(), vocab_size
            )
        elif default_csv is not None:
            with open(default_csv, "rb") as f:
                tokenizer, _, index_to_word, data_stats = build_tokenizer_from_bytes(
                    f.read(), vocab_size
                )
        else:
            st.sidebar.warning(
                "`qoute_dataset.csv` not found in the project folder. "
                "Upload it above to enable predictions."
            )
    except Exception as exc:
        st.sidebar.error(f"Failed to build tokenizer: {exc}")

    # Status badges in sidebar
    st.sidebar.divider()
    st.sidebar.subheader("Status")
    if model_meta:
        st.sidebar.success(
            f"Model: **{model_meta['arch_name']}** (`{model_meta['device']}`)"
        )
        if (
            model_meta["source_name"] == DEFAULT_MODEL_PATH
            and model_meta["arch_name"] == "NextWordRNN"
        ):
            st.sidebar.info(
                "Heads up: `next_word_LSTM.pt` actually stores `NextWordRNN` weights "
                "(keys `embedding.*`, `rnn.*`, `fc.*`). Auto-detected correctly."
            )
    else:
        st.sidebar.error("Model: Not loaded")

    if data_stats:
        st.sidebar.success(f"Vocab: **{data_stats['unique_words']:,}** words")
    else:
        st.sidebar.error("Vocab: Missing `qoute_dataset.csv`")

    # Main tabs
    tab_predict, tab_generate, tab_info = st.tabs(
        ["Next-Word Predictor", "Text Generator", "Model & Project Info"]
    )

    ready = model is not None and tokenizer is not None and index_to_word is not None

    # ---- TAB 1: Next-Word Predictor ----
    with tab_predict:
        st.subheader("Predict the Next Word")

        if "prompt_input" not in st.session_state:
            st.session_state.prompt_input = "the world as we have"
        if "pending_prompt" in st.session_state:
            st.session_state.prompt_input = st.session_state.pop("pending_prompt")

        st.write("**Try an example prompt:**")
        examples = [
            "what are you",
            "the world as we have",
            "it is our",
            "there are only two ways",
        ]
        ex_cols = st.columns(len(examples))
        for col, ex in zip(ex_cols, examples):
            if col.button(f'"{ex}"', width="stretch"):
                st.session_state.prompt_input = ex
                st.rerun()

        in_col, k_col = st.columns([4, 1])
        with in_col:
            prompt = st.text_input(
                "Input phrase",
                key="prompt_input",
                placeholder="Type a phrase to predict the next word...",
            )
        with k_col:
            top_k = st.slider("Top-K", min_value=1, max_value=15, value=5)

        if not ready:
            st.warning(
                "Load both a model checkpoint (`.pt`) and `qoute_dataset.csv` in the sidebar "
                "to run live predictions."
            )
        elif not prompt.strip():
            st.info("Enter a phrase above to see next-word predictions.")
        else:
            preds = predict_next_words(
                model,
                tokenizer,
                index_to_word,
                device,
                prompt,
                top_k=top_k,
                max_len=int(max_len),
            )
            best_word, best_prob = preds[0]

            rcol1, rcol2 = st.columns([1, 2])
            with rcol1:
                st.metric("Top Prediction", best_word, f"{best_prob * 100:.2f}% confidence")
                st.markdown("**Click a word to append it:**")
                btn_cols = st.columns(min(len(preds), 3))
                for i, (word, prob) in enumerate(preds[:6]):
                    if btn_cols[i % len(btn_cols)].button(
                        f"+ {word}",
                        key=f"append_{i}_{word}",
                        width="stretch",
                    ):
                        st.session_state.pending_prompt = f"{prompt.strip()} {word}"
                        st.rerun()

            with rcol2:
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
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        x=alt.X(
                            "Probability:Q",
                            axis=alt.Axis(format="%"),
                            title="Probability",
                        ),
                        y=alt.Y("Word:N", sort="-x", title=""),
                        tooltip=["Word", "Confidence (%)"],
                    )
                    .properties(height=max(200, 32 * len(pred_df)))
                )
                st.altair_chart(chart, width="stretch")

            with st.expander("View prediction table"):
                st.dataframe(pred_df, width="stretch", hide_index=True)

    # ---- TAB 2: Text Generator ----
    with tab_generate:
        st.subheader("Generate Multi-Word Text")

        seed_text = st.text_input(
            "Seed text",
            value="are you a",
            placeholder="Starting phrase...",
        )
        gcol1, gcol2, gcol3 = st.columns(3)
        with gcol1:
            n_words = st.slider("Words to generate", min_value=1, max_value=30, value=10)
        with gcol2:
            strategy = st.radio(
                "Decoding strategy",
                options=["Greedy", "Temperature Sampling"],
                horizontal=True,
            )
        with gcol3:
            temperature = st.slider(
                "Temperature",
                min_value=0.1,
                max_value=2.0,
                value=0.8,
                step=0.1,
                disabled=(strategy == "Greedy"),
                help="Lower values are more deterministic; higher values add variety.",
            )

        gen_btn = st.button("Generate", type="primary", disabled=not ready)

        if not ready:
            st.warning(
                "Load both a model checkpoint (`.pt`) and `qoute_dataset.csv` in the sidebar "
                "to generate text."
            )
        elif gen_btn:
            if not seed_text.strip():
                st.info("Please enter a seed phrase first.")
            else:
                with st.spinner("Generating..."):
                    full_text, new_words = generate_text(
                        model,
                        tokenizer,
                        index_to_word,
                        device,
                        seed_text=seed_text,
                        n_words=n_words,
                        strategy=strategy,
                        temperature=temperature,
                        max_len=int(max_len),
                    )
                st.markdown("**Generated Output**")
                st.success(f"**{seed_text.strip()}** {' '.join(new_words)}")
                st.caption(f"Full text: {full_text}")

    # ---- TAB 3: Model & Project Info ----
    with tab_info:
        render_model_info_tab(model_meta, data_stats)


if __name__ == "__main__":
    main()
