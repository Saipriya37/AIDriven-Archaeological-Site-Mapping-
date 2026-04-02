import streamlit as st
import google.generativeai as genai
from PIL import Image

# 1. Page Configuration
st.set_page_config(page_title="Archaeologist Buddy", page_icon="🤖", layout="wide")

st.title("🤖 Archaeologist AI Assistant")
st.markdown("Ask questions about historical sites, erosion risks, or upload images for analysis.")

# -----------------------------------------------------------------------------
# API KEY HANDLING
# -----------------------------------------------------------------------------
if "GEMINI_API_KEY" in st.secrets:
    api_key = st.secrets["GEMINI_API_KEY"]
else:
    api_key = st.text_input("Enter your NEW Gemini API Key", type="password", help="Get a fresh key from aistudio.google.com")

# -----------------------------------------------------------------------------
# SMART MODEL SELECTOR (This fixes the 404 Error)
# -----------------------------------------------------------------------------
def get_working_model():
    """Attempts to find a model that works on your system."""
    try:
        # List all models available to your API key
        available_models = []
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                available_models.append(m.name)
        
        # Priority list: Try these in order
        preferred_order = ['models/gemini-1.5-flash', 'models/gemini-pro', 'models/gemini-1.0-pro']
        
        for model_name in preferred_order:
            if model_name in available_models:
                return genai.GenerativeModel(model_name)
        
        # If none of the preferred ones are found, grab the first one that works
        if available_models:
            first_model = available_models[0]
            # st.warning(f"Using fallback model: {first_model}") # debug
            return genai.GenerativeModel(first_model)
            
        return None
    except Exception as e:
        return None

# -----------------------------------------------------------------------------
# CHATBOT LOGIC
# -----------------------------------------------------------------------------
if api_key:
    # Configure with the new key
    genai.configure(api_key=api_key)

    # Initialize Chat History
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {"role": "assistant", "content": "Hello! I am your research assistant. Upload an image or ask me any question."}
        ]

    # --- LAYOUT: Two columns ---
    col1, col2 = st.columns([1, 2])

    # LEFT COLUMN: Image Uploader
    with col1:
        st.subheader("📷 Visual Analysis")
        uploaded_file = st.file_uploader("Upload an image (optional)", type=["jpg", "jpeg", "png"])
        
        image_data = None
        if uploaded_file:
            # FIXED: 'use_column_width' ensures no TypeError
            st.image(uploaded_file, caption="Image ready for analysis", width=300)
            try:
                image_data = Image.open(uploaded_file)
            except Exception as e:
                st.error("Error reading image.")

    # RIGHT COLUMN: Chat Interface
    with col2:
        st.subheader("💬 Discussion")
        
        # Chat Container
        chat_container = st.container()
        with chat_container:
            for msg in st.session_state.chat_history:
                st.chat_message(msg["role"]).write(msg["content"])

        # Chat Input
        if prompt := st.chat_input("Ask a question..."):
            # 1. Add User Message
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with chat_container:
                st.chat_message("user").write(prompt)

            # 2. Prepare Prompt
            full_prompt = f"""
            You are an expert Archaeological AI Assistant for 'HeritageLens'.
            
            TASKS:
            - Identify architectural styles (e.g., Dravidian, Kakatiya).
            - Assess condition (cracks, vegetation, erosion).
            - Explain project features like Geo-Mapping.
            
            USER QUESTION: {prompt}
            """

            # 3. Generate Response using the Smart Selector
            try:
                model = get_working_model()
                
                if not model:
                    st.error("❌ Could not find a working Gemini model. Please check your API Key.")
                else:
                    with st.spinner("Consulting the archives..."):
                        if image_data:
                            # Note: For older libraries, we might need a specific vision call
                            # But let's try the standard generate_content first
                            response = model.generate_content([full_prompt, image_data])
                            reply_text = response.text + "\n\n*(Visual Analysis)*"
                        else:
                            response = model.generate_content(full_prompt)
                            reply_text = response.text

                    # 4. Add AI Message
                    st.session_state.chat_history.append({"role": "assistant", "content": reply_text})
                    with chat_container:
                        st.chat_message("assistant").write(reply_text)

            except Exception as e:
                st.error(f"AI Error: {str(e)}")
                st.info("Tip: Create a NEW API Key in a NEW project at aistudio.google.com")

else:
    st.warning("Please enter your Gemini API Key to activate the chatbot.")