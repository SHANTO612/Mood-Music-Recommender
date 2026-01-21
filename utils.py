import os
import easyocr
import numpy as np
import requests
from PIL import Image
from ytmusicapi import YTMusic
from dotenv import load_dotenv
from textblob import TextBlob
from langchain_core.runnables import RunnablePassthrough

# Load environment variables
load_dotenv()

# Initialize EasyOCR Reader (loads model into memory)
# We can wrap this in a singleton or cached function if needed, but for now global is okay or handle in app
# For better performance in Streamlit, caching should be done in app.py or here via a cached getter
# But utils shouldn't depend on streamlit.
# We will create a helper to get reader that can be cached by the caller if needed.

def extract_text_from_image(image):
    """
    Extracts text from a PIL Image object using EasyOCR.
    """
    try:
        # Convert PIL Image to numpy array (EasyOCR expects numpy array or file path)
        image_np = np.array(image)
        
        # Initialize reader for English. 
        # Note: This might download the model on first run (~10MB+).
        # We instantiate it here every time. In production, this should be cached.
        # Explicitly set gpu=False to avoid warnings on CPU-only machines
        reader = easyocr.Reader(['en'], gpu=False) 
        
        result = reader.readtext(image_np, detail=0)
        return " ".join(result)
    except Exception as e:
        return f"Error in OCR: {e}"

def analyze_sentiment(text):
    """
    Analyzes the sentiment of the text using a Hugging Face model (API) or TextBlob (fallback).
    Returns the mood/emotion.
    """
    try:
        # Check if token is available
        api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
        
        # Try Hugging Face first if token exists
        if api_token:
            try:
                # Using a dedicated Sentiment Analysis model via direct API call (no streaming issues)
                # Model: cardiffnlp/twitter-roberta-base-sentiment-latest (3 labels: positive, neutral, negative)
                API_URL = "https://router.huggingface.co/hf-inference/models/cardiffnlp/twitter-roberta-base-sentiment-latest"
                headers = {"Authorization": f"Bearer {api_token}"}
                
                payload = {"inputs": text}
                response = requests.post(API_URL, headers=headers, json=payload)
                
                # Check for successful response
                if response.status_code == 200:
                    output = response.json()
                    if isinstance(output, list) and len(output) > 0:
                        # Parse the list of lists of dicts
                        scores = output[0]
                        sorted_scores = sorted(scores, key=lambda x: x['score'], reverse=True)
                        top_label = sorted_scores[0]['label']
                        top_score = sorted_scores[0]['score']
                        
                        # Map to mood
                        if top_label == "positive":
                            return "Happy" if top_score > 0.8 else "Optimistic"
                        elif top_label == "negative":
                            return "Sad" if top_score > 0.8 else "Melancholic"
                        else:
                            return "Neutral"
                    else:
                        print(f"DEBUG - Hugging Face API unexpected format: {output}")
                else:
                    print(f"DEBUG - Hugging Face API Status {response.status_code}: {response.text}")
                    
            except Exception as hf_error:
                print(f"DEBUG - Hugging Face API Error: {str(hf_error)}")
                print("Falling back to TextBlob...")
        
        # Fallback to TextBlob (Offline)
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        
        if polarity > 0.5:
            return "Happy"
        elif polarity > 0:
            return "Optimistic"
        elif polarity == 0:
            return "Neutral"
        elif polarity > -0.5:
            return "Melancholic"
        else:
            return "Sad"
            
    except Exception as e:
        # Print detailed error to terminal for debugging
        print(f"DEBUG - Sentiment Analysis Error: {str(e)}")
        return f"Error in Sentiment Analysis: {str(e)}"

def get_music_recommendation(mood):
    """
    Fetches a song recommendation from YouTube Music based on the mood.
    Uses ytmusicapi which is free and does not require authentication for search.
    """
    try:
        yt = YTMusic()
        # Search for songs matching the mood
        search_results = yt.search(query=f"{mood} song", filter='songs', limit=1)
        
        if search_results:
            track = search_results[0]
            track_name = track.get('title', 'Unknown Title')
            
            # Artist info is a list of dicts
            artists = track.get('artists', [])
            artist_name = artists[0]['name'] if artists else "Unknown Artist"
            
            video_id = track.get('videoId')
            track_url = f"https://music.youtube.com/watch?v={video_id}" if video_id else None
            
            # Thumbnails are a list of dicts
            thumbnails = track.get('thumbnails', [])
            album_image = thumbnails[-1]['url'] if thumbnails else None # Use the largest available
            
            return {
                "track": track_name,
                "artist": artist_name,
                "url": track_url,
                "image": album_image,
                "source": "YouTube Music"
            }
        else:
            return "No music found for this mood."
            
    except Exception as e:
        return f"Error in Music Recommendation: {e}"

def create_recommendation_chain():
    """
    Creates a Sequential Chain (using LCEL) that processes:
    Image -> Text -> Mood -> Recommendation
    Returns a dictionary with all intermediate results.
    """
    return (
        RunnablePassthrough() # Passes input ({"image": img})
        | RunnablePassthrough.assign(
            text=lambda x: extract_text_from_image(x["image"])
        )
        | RunnablePassthrough.assign(
            mood=lambda x: analyze_sentiment(x["text"])
        )
        | RunnablePassthrough.assign(
            recommendation=lambda x: get_music_recommendation(x["mood"])
        )
    )
