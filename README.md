# Next-Word Prediction Using RNN / LSTM

An NLP project that trains PyTorch sequence models (`NextWordRNN` and `NextWordLSTM`) on a quotes dataset to predict the next word and generate short text continuations, bundled with an interactive **Streamlit** web interface.
link - https://next-word-prediction-using-lstm-iamahnaf.streamlit.app/

<img width="1507" height="865" alt="image" src="https://github.com/user-attachments/assets/9576a502-2920-4953-80e8-5b57001a47f8" />



---

## Project Overview

This repository includes:
1. **Training notebook (`Next_word_predict.ipynb`)**: Loads and cleans `qoute_dataset.csv`, tokenizes words with Keras `Tokenizer`, builds prefix-to-next-word training pairs, and trains both a PyTorch `NextWordRNN` (10 epochs) and a PyTorch `NextWordLSTM` (100 epochs).
2. **Inference notebook (`model.ipynb`)**: Loads the saved PyTorch checkpoint (`next_word_LSTM.pt`), rebuilds the vocabulary from `qoute_dataset.csv`, and runs top-K next-word prediction and greedy multi-word text generation.
3. **Trained model weights (`next_word_LSTM.pt`)**: Saved PyTorch `state_dict` (~9.7 MB).
4. **Exported vocabulary (`word_index.json`)**: Prebuilt word-to-index dictionary (8,978 unique words) so the Streamlit app never asks for a dataset or model upload and does **not** require TensorFlow at runtime.
5. **Streamlit UI (`app.py`)**: Styled dark-mode web app with custom CSS, top-K next-word prediction, interactive click-to-append sentence building, greedy/temperature-sampled text generation, and training insights.

> **Important Note on `next_word_LSTM.pt`:**  
> Despite the filename, the currently committed `next_word_LSTM.pt` checkpoint actually stores weights from **`NextWordRNN`** (`embedding.weight`, `rnn.weight_ih_l0`, `rnn.weight_hh_l0`, `rnn.bias_ih_l0`, `rnn.bias_hh_l0`, `fc.weight`, `fc.bias`), with archive prefix `next_word_rnn/`.  
> The Streamlit app (`app.py`) automatically detects whether a loaded `.pt` checkpoint belongs to `NextWordRNN` or `NextWordLSTM` by inspecting its `state_dict` keys.

---

## Repository Structure

```text
next_word_prediction/
├── .streamlit/
│   └── config.toml          # Dark indigo theme matching custom CSS
├── app.py                   # Premium Streamlit web application
├── model.ipynb              # Standalone inference & testing notebook
├── next_word_LSTM.pt        # Saved PyTorch state_dict (~9.7 MB; NextWordRNN weights)
├── Next_word_predict.ipynb  # Data preprocessing & PyTorch RNN/LSTM training notebook
├── qoute_dataset.csv        # Quotes dataset (3,038 quotes)
├── word_index.json          # Prebuilt vocabulary mapping (8,978 words)
├── requirements.txt         # Lightweight deployment dependencies (no TensorFlow required)
└── README.md                # Project documentation
```

---

## Dataset & Preprocessing

From `Next_word_predict.ipynb`:
- **Source file**: `qoute_dataset.csv`
- **Shape**: `3,038` rows × `2` columns (`quote`, `Author`)
- **Text cleaning**:
  - Lowercase all quotes
  - Remove punctuation using `str.maketrans('', '', string.punctuation)`
- **Tokenization**: `tensorflow.keras.preprocessing.text.Tokenizer(num_words=10000)`
  - Vocabulary discovered: **8,978** unique words
- **Sequence generation**:
  - Each quote sequence is expanded into all prefix → next-word pairs (`seq[:i]` → `seq[i]`)
  - Total training samples: **85,271**
  - Maximum input sequence length: **745** (pre-padded with `0`)

---

## Model Architectures

Both PyTorch models in `Next_word_predict.ipynb` share the same dimensions:

| Layer | Configuration |
| :--- | :--- |
| Embedding | `nn.Embedding(10000, 100, padding_idx=0)` |
| Recurrent Layer | `nn.RNN(100, 150, batch_first=True)` or `nn.LSTM(100, 150, batch_first=True)` |
| Output Layer | `nn.Linear(150, 10000)` (takes the last timestep output `out[:, -1, :]`) |

**Training hyperparameters:**
- Optimizer: `Adam(lr=1e-3)`
- Loss: `CrossEntropyLoss`
- Batch size: `256`
- LSTM extras: Gradient clipping (`max_norm=1.0`), `ReduceLROnPlateau(factor=0.5, patience=3)`, saving best training-loss checkpoint as `best_model.pt`

---

## Recorded Training Results

Metrics captured directly from the executed cells in `Next_word_predict.ipynb`:

| Model | Epochs | Initial Loss | Final Loss | Initial Acc | Final Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `NextWordRNN` | 10 | `6.7096` | `3.9662` | `0.0614` (6.14%) | `0.2242` (22.42%) |
| `NextWordLSTM` | 100 | `6.7890` | `0.2592` | `0.0519` (5.19%) | `0.9484` (94.84%) |

> Note: Training accuracy is measured on the full training set without a separate validation split, so the 100-epoch LSTM accuracy (94.84%) reflects memorization/fit on the training corpus rather than held-out generalization.

---

## Sample Inference Output

Output recorded in `next_word.ipynb` using `next_word_LSTM.pt` (`NextWordRNN` weights):

- **Prompt**: `"what are you"`  
  Top 5: `have` (`0.0261`), `dont` (`0.0222`), `like` (`0.0210`), `implying` (`0.0203`), `so` (`0.0193`)
- **Prompt**: `"the world as we have"`  
  Top 5: `to` (`0.1816`), `been` (`0.0564`), `not` (`0.0427`), `ever` (`0.0381`), `no` (`0.0364`)
- **Prompt**: `"it is our"`  
  Top 5: `plain` (`0.0881`), `own` (`0.0617`), `choices` (`0.0611`), `ability` (`0.0248`), `love` (`0.0190`)
- **Generated text** (`seed="are you a"`, `n_words=10`):  
  `are you a good book i want to be a woman should have`

---

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/iamahnaf/Next-word-prediction-using-LSTM.git
   cd Next-word-prediction-using-LSTM
   ```

2. **Create and activate a virtual environment (recommended)**
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Provide the dataset (for live inference)**
   Place `qoute_dataset.csv` in the project root directory (or upload it directly in the Streamlit sidebar).

---

## Running the Streamlit UI

```bash
python -m streamlit run app.py
```

The app loads `next_word_LSTM.pt` and `word_index.json` **automatically**—no file uploads required—and provides three tabs:
- **Next-Word Predictor**: Enter a phrase (or click an example prompt), adjust `Top-K`, view a styled Altair probability bar chart & table, and click `+ <word>` chips to append predicted words interactively.
- **Text Generator**: Enter a seed phrase, choose how many words to generate (1–30), and pick between **Greedy** decoding and **Temperature Sampling**.
- **Model & Insights**: View KPI metrics, recorded RNN training curves, the loaded checkpoint architecture/tensor shapes, and sample quotes from the corpus.

## Deploying to Streamlit Community Cloud

1. Commit and push these files to GitHub: `app.py`, `next_word_LSTM.pt`, `word_index.json`, `requirements.txt`, and `.streamlit/config.toml` (plus `qoute_dataset.csv` if you want sample quotes shown on the Insights tab).
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository (`iamahnaf/Next-word-prediction-using-LSTM`), branch `main`, and set the main file path to `app.py`.
3. Click **Deploy** — because TensorFlow is no longer required at runtime, deployment is fast and lightweight.

---

## Known Limitations & Future Improvements

- **Save vocabulary alongside weights**: Export `word_index` (e.g., as JSON or inside the PyTorch checkpoint dict) so inference does not depend on having `qoute_dataset.csv`.
- **Add validation split**: Split sequences into train/validation sets to evaluate generalization and prevent overfitting.
- **Commit the trained LSTM checkpoint**: Save and replace/add the `NextWordLSTM` weights (`best_model.pt`) alongside `next_word_LSTM.pt` to avoid confusion over the filename.
- **Shorter context window**: Training sequences are pre-padded to 745 tokens, even though most quotes are much shorter; using a sliding window or packed sequences would speed up both training and inference.
- **Decode strategies**: Add top-p (nucleus) sampling or beam search for more coherent multi-word generation.
