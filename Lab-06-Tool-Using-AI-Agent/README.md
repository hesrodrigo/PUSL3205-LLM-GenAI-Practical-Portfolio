# Lab 06 – Tool Using AI Agent

## Overview

This practical focuses on developing an AI agent that can use external tools to perform different tasks. The agent combines a Large Language Model (LLM), tool calling, SQLite-based memory and a Retrieval-Augmented Generation (RAG) pipeline.

The main objective was to create an intelligent university assistant capable of performing calculations, remembering user information and retrieving relevant information from university documents.

## Technologies and Libraries Used

- Python
- Ollama
- Llama 3.2 (3B)
- LangChain
- SQLite
- ChromaDB
- PyAutoGUI
- PyGetWindow

## Implementation

### 1. Basic AI Agent

Created an AI agent using the Llama 3.2 model through Ollama. The agent receives user queries and uses available tools to perform specific tasks.

### 2. Calculator Tool

Implemented a calculator tool that allows the agent to perform mathematical operations, including addition, subtraction, multiplication, division, exponentiation and modulus.

### 3. Memory Management

Implemented a memory system using SQLite to store useful personal information shared by the user. The agent can save information and retrieve previously stored details when required.

### 4. Multiple Tool Integration

Integrated multiple tools into a single AI agent. These include:

- Calculator
- Date and time
- Notepad
- File search
- File creation
- System information

The agent selects the appropriate tool based on the user's request.

### 5. RAG Integration

Connected the AI agent to the previously developed Lab 05 RAG pipeline.

The university knowledge search tool retrieves relevant information from indexed university documents using the existing ChromaDB vector database. The retrieved information is used to generate answers with supporting document references and page numbers.

## Testing and Results

The implemented tools were tested using different user queries.

- **Calculator:** Successfully calculated 125 × 8 and returned 1000.
- **Memory:** Successfully extracted and stored user information using SQLite.
- **University RAG Search:** Retrieved information about university modules from indexed documents and displayed the corresponding sources and page numbers.
- **Multiple Tool Agent:** Tested calculator, date and time, Notepad, file search, file creation and system information functionalities.

The RAG agent was also tested with questions involving university modules. It was able to identify conflicting information between retrieved sources and acknowledge when specific information was unavailable.

## Conclusion

Through this practical, I gained experience in developing AI agents that interact with external tools. I learned how to implement tool calling, manage persistent memory using SQLite and integrate an existing RAG pipeline with an AI agent.

Overall, this practical demonstrated how different tools and AI technologies can be combined to develop a more capable university AI assistant.
