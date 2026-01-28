import streamlit as st
import requests
import os

# Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

def main():
    st.set_page_config(page_title="Twitter Sentiment Analysis", page_icon="🐦")
    
    st.title("🐦 Twitter Sentiment Analysis")
    st.write("Enter text below to analyze its sentiment using a fine-tuned BERT model.")
    
    text_input = st.text_area("Review/Tweet Text", placeholder="Enter text here...", height=150)
    
    if st.button("Analyze Sentiment"):
        if not text_input.strip():
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing..."):
                try:
                    response = requests.post(
                        f"{API_URL}/predict",
                        json={"text": text_input}
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        sentiment = result["sentiment"]
                        confidence = result["confidence"]
                        
                        st.subheader(f"Sentiment: {sentiment.capitalize()}")
                        st.progress(confidence)
                        st.write(f"Confidence: {confidence:.2%}")
                        
                        if sentiment == "positive":
                            st.success("The sentiment is positive! 😊")
                        else:
                            st.error("The sentiment is negative. 😞")
                    else:
                        st.error(f"Error: {response.status_code} - {response.text}")
                except Exception as e:
                    st.error(f"Failed to connect to the API: {e}")

    st.sidebar.header("About")
    st.sidebar.info(
        "This application uses a fine-tuned BERT model to predict the sentiment of text. "
        "The backend is powered by FastAPI and the frontend is built with Streamlit."
    )

if __name__ == "__main__":
    main()
