import streamlit as st
import pandas as pd
import json
import os
import tempfile
from datetime import datetime
import PyPDF2
import docx
import openpyxl
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import google.generativeai as genai
from langchain.llms.base import LLM
import io
import base64
from typing import Any, List, Mapping, Optional

# Configure Streamlit
st.set_page_config(
    page_title="Client Remediation Analytics RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #4285f4 0%, #34a853 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    
    .chat-message {
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 10px;
    }
    
    .user-message {
        background: #e3f2fd;
        margin-left: 20%;
    }
    
    .bot-message {
        background: #f5f5f5;
        margin-right: 20%;
    }
    
    .document-item {
        background: white;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #4285f4;
        border-radius: 4px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .status-ready { color: #34a853; }
    .status-processing { color: #fbbc04; }
    .status-error { color: #ea4335; }
    
    .upload-area {
        border: 2px dashed #ccc;
        padding: 2rem;
        text-align: center;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Custom Gemini LLM wrapper for LangChain
class GeminiLLM(LLM):
    def __init__(self, api_key: str, model_name: str = "gemini-pro"):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
    
    @property
    def _llm_type(self) -> str:
        return "gemini"
    
    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        return {"model": "gemini-pro"}

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'documents' not in st.session_state:
    st.session_state.documents = []
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'qa_chain' not in st.session_state:
    st.session_state.qa_chain = None

# Utility functions
class DocumentProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
    
    def extract_text_from_pdf(self, file_content):
        """Extract text from PDF file"""
        try:
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            st.error(f"Error processing PDF: {str(e)}")
            return ""
    
    def extract_text_from_docx(self, file_content):
        """Extract text from DOCX file"""
        try:
            doc = docx.Document(io.BytesIO(file_content))
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            st.error(f"Error processing DOCX: {str(e)}")
            return ""
    
    def extract_text_from_excel(self, file_content):
        """Extract text from Excel file"""
        try:
            workbook = openpyxl.load_workbook(io.BytesIO(file_content))
            text = ""
            for sheet_name in workbook.sheetnames:
                sheet = workbook[sheet_name]
                text += f"Sheet: {sheet_name}\n"
                for row in sheet.iter_rows(values_only=True):
                    row_text = " | ".join([str(cell) if cell is not None else "" for cell in row])
                    if row_text.strip():
                        text += row_text + "\n"
            return text
        except Exception as e:
            st.error(f"Error processing Excel: {str(e)}")
            return ""
    
    def extract_text_from_json(self, file_content):
        """Extract text from JSON file"""
        try:
            data = json.loads(file_content.decode('utf-8'))
            return json.dumps(data, indent=2)
        except Exception as e:
            st.error(f"Error processing JSON: {str(e)}")
            return ""
    
    def extract_text_from_txt(self, file_content):
        """Extract text from TXT file"""
        try:
            return file_content.decode('utf-8')
        except Exception as e:
            st.error(f"Error processing TXT: {str(e)}")
            return ""
    
    def process_document(self, uploaded_file):
        """Process uploaded document and extract text"""
        file_extension = uploaded_file.name.split('.')[-1].lower()
        file_content = uploaded_file.read()
        
        text = ""
        if file_extension == 'pdf':
            text = self.extract_text_from_pdf(file_content)
        elif file_extension == 'docx':
            text = self.extract_text_from_docx(file_content)
        elif file_extension in ['xlsx', 'xls']:
            text = self.extract_text_from_excel(file_content)
        elif file_extension == 'json':
            text = self.extract_text_from_json(file_content)
        elif file_extension == 'txt':
            text = self.extract_text_from_txt(file_content)
        else:
            st.error(f"Unsupported file type: {file_extension}")
            return None
        
        if text:
            # Create Document object
            document = Document(
                page_content=text,
                metadata={
                    "source": uploaded_file.name,
                    "file_type": file_extension,
                    "upload_time": datetime.now().isoformat()
                }
            )
            
            # Split into chunks
            chunks = self.text_splitter.split_documents([document])
            return chunks
        
        return None

@st.cache_resource
def load_embeddings():
    """Load HuggingFace embeddings (free alternative to OpenAI)"""
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        return embeddings
    except Exception as e:
        st.error(f"Error loading embeddings: {str(e)}")
        return None

def create_vector_store(documents):
    """Create FAISS vector store from documents using HuggingFace embeddings"""
    if not documents:
        return None
    
    try:
        embeddings = load_embeddings()
        if embeddings is None:
            return None
        
        with st.spinner("Creating vector embeddings..."):
            vector_store = FAISS.from_documents(documents, embeddings)
        return vector_store
    except Exception as e:
        st.error(f"Error creating vector store: {str(e)}")
        return None

def create_qa_chain(vector_store, api_key):
    """Create QA chain with Gemini LLM"""
    if not vector_store:
        return None
    
    try:
        # Custom prompt for remediation analytics
        prompt_template = """You are an expert assistant for Client Remediation Analytics. 
        Use the following pieces of context to answer the question about remediation issues, compliance violations, 
        resolution procedures, and analytics insights.

        Context:
        {context}

        Question: {question}

        Instructions:
        1. Provide accurate, detailed answers based on the context
        2. If the information isn't available in the context, say so clearly
        3. Include specific data points, percentages, and metrics when available
        4. Focus on actionable insights for remediation teams
        5. Cite specific documents or sections when referencing information

        Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template, 
            input_variables=["context", "question"]
        )
        
        # Initialize Gemini LLM
        llm = GeminiLLM(api_key=api_key)
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
        
        return qa_chain
    except Exception as e:
        st.error(f"Error creating QA chain: {str(e)}")
        return None

# Main Application
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🤖 Client Remediation Analytics RAG Chatbot</h1>
        <p>Powered by Google Gemini & HuggingFace Embeddings</p>
        <small>Intelligent Document Analysis & Query System</small>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar for API key and settings
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Google API Key input
        api_key = st.text_input(
            "Google Gemini API Key",
            type="password",
            help="Enter your Google AI Studio API key to enable the chatbot"
        )
        
        if api_key:
            st.success("✅ Gemini API Key configured")
        else:
            st.warning("⚠️ Please enter your Google Gemini API key to use the chatbot")
            st.info("💡 Get your free API key at: https://makersuite.google.com/app/apikey")
        
        st.divider()
        
        # Settings
        st.header("📊 System Metrics")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Documents", len(st.session_state.documents))
        with col2:
            total_chunks = sum(doc.get('chunks', 0) for doc in st.session_state.documents)
            st.metric("Chunks", total_chunks)
        
        # Document processing settings
        st.header("🔧 Processing Settings")
        chunk_size = st.slider("Chunk Size", 500, 2000, 1000)
        chunk_overlap = st.slider("Chunk Overlap", 50, 500, 200)
        
        st.divider()
        st.info("🆓 This version uses FREE HuggingFace embeddings and your Gemini subscription!")
    
    # Main content area
    col1, col2 = st.columns([1, 2])
    
    # Left column - Document Management
    with col1:
        st.header("📁 Document Management")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Upload Documents",
            type=['pdf', 'docx', 'txt', 'json', 'xlsx'],
            accept_multiple_files=True,
            help="Upload PDF, DOCX, TXT, JSON, or XLSX files"
        )
        
        if uploaded_files:
            processor = DocumentProcessor()
            
            for uploaded_file in uploaded_files:
                # Check if file already processed
                if not any(doc['name'] == uploaded_file.name for doc in st.session_state.documents):
                    with st.spinner(f"Processing {uploaded_file.name}..."):
                        chunks = processor.process_document(uploaded_file)
                        
                        if chunks:
                            # Add to session state
                            doc_info = {
                                'name': uploaded_file.name,
                                'type': uploaded_file.name.split('.')[-1].upper(),
                                'size': f"{uploaded_file.size / 1024:.1f} KB",
                                'status': 'Ready',
                                'upload_time': datetime.now().strftime("%Y-%m-%d %H:%M"),
                                'chunks': len(chunks),
                                'content': chunks
                            }
                            st.session_state.documents.append(doc_info)
                            
                            # Update vector store (only create if we have API key)
                            all_chunks = []
                            for doc in st.session_state.documents:
                                all_chunks.extend(doc['content'])
                            
                            # Create vector store with free embeddings
                            st.session_state.vector_store = create_vector_store(all_chunks)
                            
                            # Create QA chain only if API key is provided
                            if api_key and st.session_state.vector_store:
                                st.session_state.qa_chain = create_qa_chain(st.session_state.vector_store, api_key)
                            
                            st.success(f"✅ {uploaded_file.name} processed successfully!")
        
        # Display uploaded documents
        if st.session_state.documents:
            st.subheader("📋 Uploaded Documents")
            for doc in st.session_state.documents:
                with st.expander(f"{doc['name']} ({doc['chunks']} chunks)"):
                    st.write(f"**Type:** {doc['type']}")
                    st.write(f"**Size:** {doc['size']}")
                    st.write(f"**Status:** {doc['status']}")
                    st.write(f"**Uploaded:** {doc['upload_time']}")
                    
                    if st.button(f"Remove {doc['name']}", key=f"remove_{doc['name']}"):
                        st.session_state.documents = [d for d in st.session_state.documents if d['name'] != doc['name']]
                        st.experimental_rerun()
    
    # Right column - Chat Interface
    with col2:
        st.header("💬 Chat Interface")
        
        if not api_key:
            st.info("👈 Please enter your Google Gemini API key in the sidebar to start chatting")
            st.markdown("**How to get your Gemini API key:**")
            st.markdown("1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)")
            st.markdown("2. Sign in with your Google account")
            st.markdown("3. Click 'Create API key'")
            st.markdown("4. Copy and paste it in the sidebar")
        elif not st.session_state.documents:
            st.info("👈 Please upload documents to start chatting")
        else:
            # Chat interface
            chat_container = st.container()
            
            # Display chat history
            with chat_container:
                for message in st.session_state.messages:
                    if message["role"] == "user":
                        st.markdown(f"""
                        <div class="chat-message user-message">
                            <strong>You:</strong> {message["content"]}
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="chat-message bot-message">
                            <strong>Gemini Assistant:</strong> {message["content"]}
                        </div>
                        """, unsafe_allow_html=True)
            
            # Chat input
            user_question = st.text_area(
                "Ask a question about your documents:",
                height=100,
                placeholder="e.g., What are the most common remediation issues in Q4?"
            )
            
            col_send, col_clear = st.columns([1, 1])
            
            with col_send:
                send_button = st.button("🚀 Send to Gemini", type="primary")
            
            with col_clear:
                clear_button = st.button("🗑️ Clear Chat")
            
            if clear_button:
                st.session_state.messages = []
                st.experimental_rerun()
            
            if (send_button or user_question) and user_question and st.session_state.qa_chain:
                # Add user message to history
                st.session_state.messages.append({"role": "user", "content": user_question})
                
                # Generate response
                with st.spinner("🤔 Gemini is thinking..."):
                    try:
                        result = st.session_state.qa_chain({"query": user_question})
                        
                        # Format response with enhanced source attribution
                        response = result["result"]
                        sources = result.get("source_documents", [])
                        
                        if sources:
                            response += "\n\n**📄 Sources:**\n"
                            for i, source in enumerate(sources, 1):
                                source_name = source.metadata.get("source", "Unknown")
                                file_type = source.metadata.get("file_type", "").upper()
                                response += f"{i}. **{source_name}** ({file_type})\n"
                        
                        # Add assistant response to history
                        st.session_state.messages.append({"role": "assistant", "content": response})
                        
                        st.experimental_rerun()
                        
                    except Exception as e:
                        st.error(f"❌ Error generating response: {str(e)}")
                        st.info("💡 Try rephrasing your question or check your API key")
    
    # Footer with instructions
    st.divider()
    with st.expander("📖 How to Use This Gemini-Powered Chatbot"):
        st.markdown("""
        ### Getting Started:
        1. **Get your Gemini API Key** from [Google AI Studio](https://makersuite.google.com/app/apikey) (FREE!)
        2. **Enter the API key** in the sidebar
        3. **Upload Documents** using the file uploader (supports PDF, DOCX, TXT, JSON, XLSX)
        4. **Start Chatting** - Ask questions about your uploaded documents
        
        ### Features:
        - **Free Embeddings**: Uses HuggingFace sentence transformers (no cost)
        - **Gemini Integration**: Powered by Google's latest AI model
        - **Multi-format Support**: PDF, Word, Excel, JSON, and Text files
        - **Source Attribution**: Responses include document references
        - **Real-time Processing**: Documents are processed immediately
        
        ### Example Questions:
        - "What are the main issues mentioned in the remediation report?"
        - "Summarize the compliance violations from the uploaded spreadsheet"
        - "What recommendations are provided for resolving security issues?"
        - "Show me the resolution timeline for data privacy violations"
        
        ### Why Gemini?
        - **Cost-effective**: Often cheaper than GPT-4
        - **High quality**: Excellent reasoning and comprehension
        - **Fast responses**: Quick generation times
        - **Large context**: Can handle longer documents
        """)

if __name__ == "__main__":
    main()