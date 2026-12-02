## Lab 05 – RAG Pipeline

 Overview
In this practical, I developed a University AI Assistant using Retrieval-Augmented Generation (RAG). The application allows users to upload university PDF documents and ask questions based on their contents.

 Technologies Used
- Python
- LangChain
- Ollama (Llama 3.2 3B)
- Qwen3 Embedding 0.6B
- ChromaDB
- Streamlit

 Implementation
 
I created a document ingestion process to load PDF files, split their content into smaller chunks and convert them into embeddings. These embeddings are stored in ChromaDB for retrieval.

The RAG pipeline retrieves relevant document sections when a question is asked. I also implemented a CrossEncoder reranker to improve the relevance of the retrieved content before passing it to the language model.

A Streamlit interface was developed to allow users to upload multiple PDFs and interact with the assistant.

## Experiments and Testing
I tested the application using different university documents and questions. The experiments included:

- Asking questions based on uploaded documents.
- Retrieving module codes and credit values.
- Testing questions that require information from multiple documents.
- Asking questions where the answer is not available in the documents.
- Testing whether the assistant avoids providing unsupported information.
- Testing retrieval of content from lecture notes.

The application was able to retrieve relevant information and provide answers with source references. It also demonstrated that it could identify when the available documents did not contain enough information to answer a question.

 Challenges and Learning Outcomes
During this practical, I gained experience working with LangChain, vector databases, embeddings and local language models. I also learned how PDF documents are processed and used in a RAG pipeline.

One challenge was understanding how document retrieval and answer generation work together. Testing with different documents helped me understand the importance of retrieving relevant context to produce reliable answers. (Attempts are shown in the screenshots)

## How to Run the Application

1. Install Python 3.12 and Ollama.
2. Create and activate the virtual environment.
3. Install the required libraries:

   `pip install -r requirements.txt`

4. Download the required Ollama models:

   `ollama pull llama3.2:3b`

   `ollama pull qwen3-embedding:0.6b`

5. Start the application:

   `streamlit run app.py`

6. Open the local URL provided by Streamlit and upload PDF documents to start asking questions.
