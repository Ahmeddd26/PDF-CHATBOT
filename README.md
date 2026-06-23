# PDF Chatbot

An intelligent PDF document chatbot built with Streamlit, ChromaDB, and Groq AI.

## Features

- Upload and process PDF documents
- Extract text from PDFs with header awareness
- Store documents in a vector database using ChromaDB
- Query documents using AI-powered responses via Groq API
- Overlapping text chunks for better context preservation

## Setup

### Prerequisites
- Python 3.8+
- Groq API key

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd PDF-CHATBOT
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file with your API keys:
```
GROQ_API_KEY=your_groq_api_key_here
```

### Running the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Usage

1. Upload a PDF document
2. Ask questions about the document content
3. The AI will retrieve relevant sections and provide answers

## Technologies Used

- **Streamlit**: Web application framework
- **ChromaDB**: Vector database for document embeddings
- **PyPDF**: PDF text extraction
- **Groq API**: Large language model inference

## License

MIT License
