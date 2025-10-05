import streamlit as st
import os
from google import genai
from google.genai import types

# --- Configuration ---
st.set_page_config(page_title="Product Recommender", layout="wide")
st.title("Product Recommender")

# --- API Key Handling ---
# Attempt to get API key from environment variable first
api_key = os.environ.get("GEMINI_API_KEY")

# If not found in environment, prompt user to enter it
if not api_key:
    api_key = st.text_input("Enter your Gemini API Key:", type="password")

# Stop if no API key is provided
if not api_key:
    st.warning("Please enter your Gemini API Key to continue.")
    st.stop()

# --- Initialize Gemini Client ---
try:
    # Create a client instance
    client = genai.Client(api_key=api_key)
    model_name = "gemini-2.5-flash"
    st.success("Gemini API initialized successfully.")
except Exception as e:
    st.error(f"Error initializing Gemini API: {e}")
    st.stop()

# --- User Input ---
st.header("Enter your request")
user_query = st.text_input(
    "What are you looking for? (e.g., 'best product under 10k in perfumes')",
    "Whats the best product under 10k in perfumes" # Default value from scrapper.py
)
product_url = st.text_input(
    "Enter the URL of the website to search:",
    "https://perfumehut.com.pk/" # Default value from scrapper.py
)

# --- Generate Content Button ---
if st.button("Find Product"):
    if not user_query or not product_url:
        st.warning("Please provide both a query and a URL.")
    else:
        with st.spinner("Searching for products..."):
            try:
                # Prepare content for Gemini API
                contents = [
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(text=f"{user_query} here is the url {product_url}"),
                        ],
                    ),
                ]
                
                # Define tools, including URL context
                tools = [
                    types.Tool(url_context=types.UrlContext()),
                ]
                
                # Configuration for content generation
                generate_content_config = types.GenerateContentConfig(
                    thinking_config = types.ThinkingConfig(
                        thinking_budget=-1, # Use default thinking budget
                    ),
                    tools=tools,
                )

                # Generate content stream
                response_text = ""
                for chunk in client.models.generate_content_stream(
                    model=model_name,
                    contents=contents,
                    config=generate_content_config,
                ):
                    response_text += chunk.text
                
                # Display the complete response after generation
                st.subheader("Product Recommendations:")
                st.markdown(response_text) # Use markdown for better formatting

                st.success("Search complete!")

            except Exception as e:
                st.error(f"An error occurred during product search: {e}")
