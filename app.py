import streamlit as st
from PIL import Image
import utils

# Set page configuration
st.set_page_config(page_title="Mood Music Recommender", layout="centered")

st.title("🎵 Mood Music Recommender")
st.write("Upload a document/image, and we'll recommend a song based on its mood!")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    if st.button('Analyze & Recommend'):
        try:
            with st.spinner('Running analysis chain (OCR -> Sentiment -> Music)...'):
                # Initialize and run the sequential chain
                chain = utils.create_recommendation_chain()
                result = chain.invoke({"image": image})
            
            # Extract results from the chain output
            extracted_text = result.get('text')
            mood = result.get('mood')
            recommendation = result.get('recommendation')
            
            # Step 1: Display Text
            if extracted_text and "Error" not in extracted_text:
                st.subheader("Extracted Text:")
                st.write(extracted_text)
            else:
                st.error(f"Could not extract text: {extracted_text}")
                st.stop()
                
            # Step 2: Display Mood
            if mood and "Error" not in mood:
                st.subheader("Detected Mood:")
                st.info(mood)
            else:
                st.error(f"Could not analyze sentiment: {mood}")
                st.stop()
                
            # Step 3: Display Recommendation
            if isinstance(recommendation, dict):
                st.subheader("Recommended Song:")
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    if recommendation['image']:
                        st.image(recommendation['image'], width=150)
                
                with col2:
                    st.markdown(f"**Track:** {recommendation['track']}")
                    st.markdown(f"**Artist:** {recommendation['artist']}")
                    source = recommendation.get('source', 'Music Source')
                    st.markdown(f"[Listen on {source}]({recommendation['url']})")
            else:
                st.error(recommendation)
                
        except Exception as e:
            st.error(f"An error occurred during processing: {str(e)}")


