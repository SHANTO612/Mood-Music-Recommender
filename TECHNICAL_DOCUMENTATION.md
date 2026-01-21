# 🔧 Technical Documentation

This document provides an in-depth look at the architecture, theoretical concepts, and code structure of the Mood Music Recommender project.

## 🏗️ Architecture

The application follows a linear sequential pipeline pattern, orchestrated by LangChain's Expression Language (LCEL).

```mermaid
graph LR
    A[Input Image] --> B[Optical Character Recognition]
    B --> C[Extracted Text]
    C --> D[Sentiment Analysis]
    D --> E[Mood Classification]
    E --> F[Music Recommendation Engine]
    F --> G[Song Output]
```

### Data Flow
1.  **User Input**: The user uploads an image via the Streamlit UI.
2.  **Preprocessing**: The image is converted into a format suitable for the OCR engine.
3.  **Extraction**: EasyOCR scans the image and returns raw text.
4.  **Analysis**: The text is sent to the Hugging Face Inference API for sentiment classification.
5.  **Recommendation**: The detected mood is used as a search query key for the YouTube Music API.
6.  **Display**: Results are rendered back to the user.

---

## 🧠 Theoretical Concepts

### 1. Optical Character Recognition (OCR) with EasyOCR
*   **What it is**: The process of converting images of typed, handwritten, or printed text into machine-encoded text.
*   **Implementation**: We use **EasyOCR**, a Python module based on PyTorch.
*   **Why EasyOCR?**:
    *   It is open-source and runs locally (no API costs).
    *   It supports 80+ languages.
    *   It uses deep learning (CRAFT algorithm for detection + CRNN/LSTM for recognition) to handle complex backgrounds better than older tools like Tesseract.

### 2. Sentiment Analysis (Transformer Models)
*   **What it is**: Natural Language Processing (NLP) technique to determine the emotional tone behind a body of text.
*   **Primary Engine**: **Hugging Face Inference API**.
    *   **Model**: `cardiffnlp/twitter-roberta-base-sentiment-latest`.
    *   **Theory**: This is a RoBERTa-based model trained on ~124M tweets. It is a "Transformer" architecture that understands context, sarcasm, and slang better than simple keyword matching.
    *   **Direct API**: We use `requests` to hit the API directly to avoid streaming issues common with some wrapper libraries.
*   **Fallback Engine**: **TextBlob**.
    *   **Theory**: A lexicon-based approach. It assigns polarity scores (-1.0 to +1.0) based on a dictionary of adjectives. If the API fails, we use this rule-based system to ensure the app never crashes.

### 3. Music Recommendation (YTMusicAPI)
*   **Implementation**: `ytmusicapi` mimics the internal API calls of the YouTube Music web client.
*   **Strategy**: We perform a search query using the format `"{mood} song"`. This leverages YouTube's massive recommendation algorithm to find tracks that are tagged or frequently associated with that specific emotion.

### 4. Orchestration (LangChain LCEL)
*   **Concept**: Instead of writing "spaghetti code" where function A calls function B, we use a **Chain**.
*   **LCEL (LangChain Expression Language)**: A declarative way to compose chains.
    *   `RunnablePassthrough.assign`: This allows us to pass data down the chain while adding new keys to the dictionary at each step.
    *   **Benefit**: The entire process is a single object (`chain`). We invoke it once with the input, and it automatically handles the flow of data from one step to the next.

---

## 💻 Code Structure & Details

### `utils.py` (The Backend)
This file contains the pure business logic. It is decoupled from the UI, meaning it could theoretically be used by a CLI or a REST API.

*   **`extract_text_from_image(image)`**:
    *   Converts PIL image to NumPy array.
    *   Initializes `easyocr.Reader` (configured for CPU to suppress warnings).
    *   Returns joined text string.
*   **`analyze_sentiment(text)`**:
    *   Tries Hugging Face API first. Maps "positive/neutral/negative" labels to specific moods (Happy, Optimistic, Sad, Melancholic).
    *   Catches exceptions and falls back to TextBlob polarity check.
*   **`get_music_recommendation(mood)`**:
    *   Searches YouTube Music for a song matching the mood.
    *   Returns a dictionary with Track, Artist, Album Art, and Link.
*   **`create_recommendation_chain()`**:
    *   Constructs the LCEL chain.

### `app.py` (The Frontend)
Built with Streamlit, this file handles the Presentation Layer.

*   **State Management**: Uses Streamlit's reactive model (reruns script on interaction).
*   **Components**:
    *   `st.file_uploader`: Handles image input.
    *   `st.image`: Displays the uploaded file.
    *   `st.spinner`: Provides visual feedback during the long-running chain execution.
    *   `chain.invoke()`: The single point of contact with the backend.

### Configuration (`.env`)
Security best practice. We store the `HUGGINGFACEHUB_API_TOKEN` here so it is never hardcoded in the source code.

---

## 🔍 Error Handling Strategy

The system is designed to be **Fault Tolerant**:
1.  **OCR**: If no text is found, it returns an empty string which stops the chain gracefully.
2.  **API Failure**: If the Hugging Face API is down or the token is invalid, the `try-except` block catches the error and immediately switches to the local TextBlob engine.
3.  **Music Search**: If no song is found, it returns a safe "No music found" message instead of crashing.
