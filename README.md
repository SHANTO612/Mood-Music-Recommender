# 🎵 Mood Music Recommender

A smart application that recommends music based on the mood detected from the text in your uploaded images.

## 🚀 Overview

This project uses a combination of **Optical Character Recognition (OCR)**, **Sentiment Analysis**, and **Music Recommendation APIs** to create a unique user experience. Upload an image containing text (like a quote, a poem, or a book page), and the app will:

1.  **Read** the text from the image.
2.  **Analyze** the emotional tone (mood) of that text.
3.  **Recommend** a song that perfectly matches that mood.

## ✨ Features

*   **Image-to-Text Conversion**: Uses **EasyOCR** to accurately extract text from images locally (no external API required for OCR).
*   **Advanced Sentiment Analysis**:
    *   **Primary**: Uses state-of-the-art **Hugging Face Transformers** (`RoBERTa` model) for deep semantic understanding.
    *   **Fallback**: Includes **TextBlob** for offline redundancy if internet connectivity fails.
*   **Music Integration**: Fetches real song recommendations using **YTMusicAPI** (Free, no login required).
*   **Modern Pipeline**: Built with **LangChain (LCEL)** to orchestrate the data flow seamlessly.
*   **User Interface**: Clean and responsive web UI built with **Streamlit**.

## �️ Installation & Setup

### Prerequisites
*   Python 3.8 or higher.
*   A Hugging Face Account (for the API token).

### 1. Clone the Repository
```bash
git clone <repository-url>
cd "movie suggestion based on sentiment"
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
1.  Create a file named `.env` in the root directory.
2.  Add your Hugging Face API Token (Get it [here](https://huggingface.co/settings/tokens)):

```env
HUGGINGFACEHUB_API_TOKEN=hf_your_token_here_...
```

### 4. Run the Application
```bash
python -m streamlit run app.py
```
The app will open in your browser at `http://localhost:8501`.

## 📂 Project Structure

*   **`app.py`**: The main entry point. Handles the UI rendering and user interaction.
*   **`utils.py`**: The "brain" of the application. Contains all logic for OCR, Sentiment Analysis, and Music fetching, orchestrated by LangChain.
*   **`requirements.txt`**: List of all Python libraries used.
*   **`TECHNICAL_DOCUMENTATION.md`**: Deep dive into the theory and code implementation.

## ⚠️ Troubleshooting

*   **"Neither CUDA nor MPS are available"**: This is a warning from EasyOCR/PyTorch indicating you are running on a CPU. It is normal and safe to ignore.
*   **OCR Errors**: Ensure the image is clear and contains readable English text.
*   **API Errors**: If the Hugging Face API is down, the system will automatically switch to the offline fallback mode (TextBlob).

## 📄 License
MIT License
