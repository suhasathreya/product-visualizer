import streamlit as st
import os
import json
import time
from google import genai
from dotenv import load_dotenv  # <--- NEW LINE 1: Import the library

# <--- NEW LINE 2: Load the .env file immediately
load_dotenv() 

# Import the ProductVisualizerAgent class from the separate file
try:
    from product_visualizer_agent import ProductVisualizerAgent
except ImportError:
    st.error("Error: Could not find 'product_visualizer_agent.py'. Ensure both files are saved correctly.")
    ProductVisualizerAgent = None


# --- 1. API KEY SETUP & INITIALIZATION ---
def initialize_clients():
    """Initializes the Gemini client."""
    try:
        # Now this will work because load_dotenv() put the key into os.environ
        gemini_key = os.environ.get("GEMINI_API_KEY") 
        
        if not gemini_key:
            st.error("🚨 API Key is missing. Please set GEMINI_API_KEY in your .env file.")
            st.code("GEMINI_API_KEY=AIzaSy...", language="bash") # Helper to show format
            return None

        gemini_client = genai.Client(api_key=gemini_key)
        return gemini_client
    except Exception as e:
        st.error(f"Error initializing client: {e}")
        return None

# --- 2. ORCHESTRATOR FUNCTION (Using the Agent) ---

def run_full_workflow(agent: ProductVisualizerAgent, raw_text: str):
    """
    Orchestrates the entire agentic workflow in the Streamlit environment.
    """
    st.header("Results")
    # This placeholder is used to update the status spinner throughout the process
    status_placeholder = st.empty() 

    # Helper function to pass Streamlit status updates to the Agent methods
    def update_agent_status(label, state):
        status_placeholder.status(label=label, state=state, expanded=True)
        time.sleep(0.2) 

    try:
        # 1. Q2 Analysis (Text-to-JSON)
        update_agent_status("Starting **Step 1/3: Text Analysis**...", state="running")
        analyzed_json = agent.run_q2_llm_analysis(raw_text, update_agent_status)
        
        # Display Extracted Data
        st.subheader("Q2 Analysis JSON Output")
        st.json(analyzed_json)
        
        # 2. Q3 Prompt Generation (JSON-to-Prompt)
        with status_placeholder.status("🛠️ **Step 2/3: Generating Image Prompt** from JSON...", expanded=True) as status:
            final_prompt = agent.generate_image_prompt(analyzed_json)
            status.update(label="✅ Step 2/3: Prompt Generation Complete", state="complete")
        
        st.subheader("Refined Image Generation Prompt (Q3)")
        st.code(final_prompt, language='text')

        # 3. Q3 Image Generation (Prompt-to-Image)
        st.subheader("Generated Product Image (Q3)")
        
        update_agent_status("Starting **Step 3/3: Image Generation**...", state="running")
        image = agent.generate_gemini_image(final_prompt, update_agent_status)
        
        if image:
            # Display the final image
            st.image(image, caption="Gemini/Imagen 3 Result", use_column_width=True)
            st.success("🎉 Workflow Complete! Your product image is ready.")
            st.info("Remember to analyze this image against your expectations for your report!")

    except Exception as e:
        st.error(f"Workflow failed: {e}")
        st.stop()


# --- 3. STREAMLIT UI LAYOUT ---

def app_main():
    st.set_page_config(layout="wide", page_title="AI Product Visualizer Agent")

    st.title("Final Project: AI Product Visualizer Agent (Q1-Q4)")
    st.markdown("This app demonstrates the agentic workflow using Gemini models for both structured data extraction (Q2) and image generation (Q3).")

    # Check if client can be initialized
    gemini_client = initialize_clients()
    if not gemini_client or ProductVisualizerAgent is None:
        return
    
    # Input area (Simulating Q1 Data Collection)
    st.subheader("Step 1: Product Context Input")
    st.markdown("Paste your entire product context below (Name, Description, Reviews). The Agent will figure out the rest.")
    
    # Example data to guide the user (based on your JSON example structure)
    example_text = """Product: Pure White Noise-Cancelling Headphones
    
Description: These headphones feature an over-ear, rounded design and are made of smooth, matte plastic. They offer superior noise cancellation.

Reviews: The pure white color is gorgeous, but the earpads are a soft leatherette. They are super lightweight and feel robust. The buttons are discreet, and the case is a compact, rectangular zip-up type."""
    
    raw_text = st.text_area("Product Text Dump", example_text, height=300)

    # Agent Run Button
    if st.button("🚀 Run Agentic Workflow (Q2 & Q3)"):
        if not raw_text:
            st.warning("Please provide the product text to start the workflow.")
            return

        # Initialize the Agent and run the full workflow
        agent = ProductVisualizerAgent(gemini_client)
        run_full_workflow(agent, raw_text)

if __name__ == '__main__':
    app_main()