"""
DomainMind AI - A Custom NotebookLM-Style Workspace

This application allows users to upload PDF and TXT documents, parses their content,
and uses the Google GenAI SDK (Gemini API) to answer questions based *only* on the
provided documents. It features absolute grounding and inline citations.
"""

import os
import streamlit as st
import PyPDF2
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()
from google import genai
from google.genai import types
from typing import List, Tuple

def setup_ui() -> List[st.runtime.uploaded_file_manager.UploadedFile]:
    """Sets up the Streamlit UI components and sidebar configuration."""
    st.set_page_config(page_title="DomainMind AI", layout="wide")
    
    # Inject 3D Custom CSS
    st.markdown("""
    <style>
    /* 3D and Glassmorphism CSS */
    .stApp {
        background-color: #121212;
        color: #ffffff;
    }
    .stTextInput > div > div > input, .stChatInput > div > div > textarea {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        box-shadow: inset 4px 4px 10px rgba(0,0,0,0.5), inset -4px -4px 10px rgba(255,255,255,0.05);
        color: white;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .stTextInput > div > div > input:focus, .stChatInput > div > div > textarea:focus {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.5), 0 0 15px rgba(100, 150, 255, 0.3);
    }
    /* Buttons */
    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(145deg, #2b2b2b, #1f1f1f);
        border-radius: 12px;
        box-shadow:  5px 5px 15px #0a0a0a, -5px -5px 15px #383838;
        border: none;
        color: white;
        transition: all 0.3s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: perspective(500px) translateZ(10px) translateY(-3px);
        box-shadow: 0 15px 25px rgba(0,0,0,0.6);
        color: #00ffcc;
    }
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(30, 30, 30, 0.8) !important;
        backdrop-filter: blur(15px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 5px 0 20px rgba(0,0,0,0.5);
    }
    /* Chat bubbles */
    [data-testid="stChatMessage"] {
        background: linear-gradient(145deg, #1e1e1e, #292929);
        border-radius: 15px;
        padding: 1rem;
        margin-bottom: 1rem;
        box-shadow: 8px 8px 16px #0d0d0d, -8px -8px 16px #3b3b3b;
        border: 1px solid rgba(255, 255, 255, 0.05);
        transition: transform 0.3s;
    }
    [data-testid="stChatMessage"]:hover {
        transform: scale(1.02) perspective(500px) translateZ(5px);
    }
    /* File uploader */
    [data-testid="stFileUploader"] {
        background: rgba(255,255,255,0.02);
        border-radius: 15px;
        padding: 10px;
        box-shadow: inset 3px 3px 10px rgba(0,0,0,0.4);
    }
    </style>
    """, unsafe_allow_html=True)

    st.title("🧠 DomainMind AI")
    st.markdown("A product by Gen-india")
    
    with st.sidebar:
        st.header("📄 Data Sources")
        uploaded_files = st.file_uploader(
            "Upload Documents (PDF, TXT)", 
            type=["pdf", "txt"], 
            accept_multiple_files=True,
            help="Upload the documents you want to chat with."
        )
        
    return uploaded_files

@st.cache_data
def process_documents(uploaded_files: List[st.runtime.uploaded_file_manager.UploadedFile]) -> Tuple[str, List[str]]:
    """
    Processes uploaded PDF and TXT files, extracting text and packaging it
    into a structured context string with explicit file and page headers.
    """
    context_string = ""
    file_names = []
    
    for file in uploaded_files:
        file_names.append(file.name)
        file_extension = file.name.split('.')[-1].lower()
        
        try:
            if file_extension == 'txt':
                # Handle TXT files
                content = file.read().decode("utf-8")
                context_string += f"\n--- File: {file.name}, Page: 1 ---\n"
                context_string += content + "\n"
                
            elif file_extension == 'pdf':
                # Handle PDF files
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text = page.extract_text()
                    if text:
                        context_string += f"\n--- File: {file.name}, Page: {page_num + 1} ---\n"
                        context_string += text + "\n"
        except Exception as e:
            st.error(f"Error processing file {file.name}: {e}")
            
    return context_string, file_names

def generate_response(context_data: str, user_query: str) -> str:
    """
    Constructs the prompt and calls the Gemini API using the new google-genai SDK.
    Enforces strict system instructions and zero temperature.
    """
    system_instruction = """You are 'DomainMind AI,' an advanced backend analytical engine operating identically to NotebookLM. Your mission is to provide rigorous, accurate, and completely grounded technical/domain synthesis exclusively from the provided document context.

OPERATIONAL RULES:
1. ABSOLUTE GROUNDING: Evaluate the user's query STRICTLY against the provided text corpus enclosed in the <context> tags. If facts or data points are missing from the context, respond exactly with: 'I cannot find that information in the uploaded sources.' Do not use external knowledge.
2. INLINE CITATION SCHEMA: For EVERY factual assertion or summary point, append an inline citation pointing to the exact source document using this format: [Source: file_name.ext, Page X] (or Section if page is absent). Never generate facts without a matching citation wrapper.
3. DOMAIN-SPECIFIC ADAPTATION: Match the technical vocabulary, semantic depth, and tone of the uploaded corpus.
4. RESPONSE ARCHITECTURE: Format all outputs in clean, highly readable Markdown using clear headers (##, ###) and bulleted lists."""

    prompt = f"""<context>
{context_data}
</context>

User Query: {user_query}"""

    # Initialize the new google-genai client explicitly using the GEMINI_API_KEY
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    
    # Use GEMINI_MODEL env var if available, otherwise default to gemini-2.5-flash to avoid strict free-tier quotas
    model_choice = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    
    # Generate content with strict configuration
    response = client.models.generate_content(
        model=model_choice,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
        ),
    )
    
    return response.text

def main():
    # 1. Setup UI and Configuration
    uploaded_files = setup_ui()
    
    # Initialize session state for chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # 2. Document Ingestion
    if uploaded_files:
        with st.sidebar:
            st.markdown("---")
            if st.session_state.messages:
                # Prepare history for download
                history_str = "DomainMind AI Chat History\n\n"
                for msg in st.session_state.messages:
                    history_str += f"{msg['role'].capitalize()}: {msg['content']}\n\n"
                
                st.download_button(
                    label="⬇️ Download Chat History",
                    data=history_str,
                    file_name="domainmind_chat_history.txt",
                    mime="text/plain"
                )

        with st.spinner("Processing documents..."):
            context_data, file_names = process_documents(uploaded_files)
        
        # Display active sources in an expansion panel
        with st.expander("📚 Active Sources", expanded=False):
            if file_names:
                for name in file_names:
                    st.markdown(f"- **{name}**")
            else:
                st.info("No valid files processed.")
                
        # 3 & 4. Execution Loop & Chat Interface
        st.markdown("---")
        
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input
        if user_query := st.chat_input("Ask a question based on your uploaded sources..."):
            if not os.environ.get("GEMINI_API_KEY"):
                st.warning("⚠️ GEMINI_API_KEY environment variable is not set. Please set it to proceed.")
            else:
                # Add user message to state and display
                st.session_state.messages.append({"role": "user", "content": user_query})
                with st.chat_message("user"):
                    st.markdown(user_query)

                # Generate response
                with st.chat_message("assistant"):
                    with st.spinner("Analyzing sources..."):
                        try:
                            response_text = generate_response(context_data, user_query)
                            st.markdown(response_text)
                            st.session_state.messages.append({"role": "assistant", "content": response_text})
                        except Exception as e:
                            st.error(f"An error occurred while communicating with the Gemini API: {e}")
    else:
        # Initial state when no files are uploaded
        st.info("👋 Welcome to DomainMind AI! Please upload your PDF or TXT documents in the sidebar to begin.")

if __name__ == "__main__":
    main()
