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



   # Lab Sheet 05 -- University Knowledge Assistant with Advanced RAG

## 1. Introduction

This practical extends a basic Retrieval-Augmented Generation (RAG)
application into a more advanced university knowledge assistant. The
application allows users to upload university PDF documents, ask
questions about their contents, and receive answers supported by
retrieved document sources.

The work covers the development of the application, testing its
responses with different documents and questions, and comparing several
retrieval strategies through a separate evaluation process.

## 2. Project Structure

  -----------------------------------------------------------------------
  File or folder                      Purpose
  ----------------------------------- -----------------------------------
  `app.py`                            Streamlit interface for uploading
                                      documents and asking questions

  `ingest.py`                         Extracts PDF text, creates chunks
                                      and stores embeddings

  `rag_pipeline.py`                   Retrieves relevant content and
                                      generates answers

  `group_activity_RAG.py`             Implements vector search, BM25,
                                      rank fusion and reranking

  `eval/`                             Contains the evaluation questions,
                                      evaluation script and generated
                                      results

  `data/`                             Stores the PDF documents used by
                                      the application

  `chroma_db/`                        Stores the vector database

  `requirements.txt`                  Lists the Python dependencies

  `rag_env/`                          Python virtual environment
  -----------------------------------------------------------------------

## 3. Running the Application

The application was run using the project's Python virtual environment.

``` powershell
# Activate the virtual environment
.\rag_env\Scripts\Activate.ps1

# Install the additional BM25 dependency if required
pip install rank-bm25

# Start the Streamlit application
streamlit run app.py
```

After starting the application, it can be accessed through the local URL
displayed in the terminal, normally `http://localhost:8501`.

### Application startup

![Streamlit application
started](screenshots/01_streamlit_application_started.webp)

## 4. Basic RAG Application

The first part of the practical involved using the university knowledge
assistant to work with PDF documents. Users can upload documents through
the interface and process them before submitting questions.

The application displays uploaded documents in the sidebar and provides
an area for entering questions. Answers are generated using the content
retrieved from the indexed documents.

### 4.1 Testing document-based questions

A question was submitted after uploading the relevant university
document. The assistant returned an answer based on the retrieved
information.

![Successful document
query](screenshots/02_rag_successful_document_query.webp)

### 4.2 Testing questions with insufficient information

The assistant was also tested with a question for which the uploaded
documents did not contain sufficient information. This helped check
whether the system could recognise when the retrieved context did not
support an answer.

![Insufficient information
test](screenshots/03_rag_insufficient_information_test.webp)

### 4.3 Retrieving information about the Computing programme

A further test focused on retrieving details about the first-year
modules in the Computing programme.

![First-year module
retrieval](screenshots/04_rag_first_year_module_retrieval.webp)

### 4.4 Testing with additional documents and questions

Additional questions and documents were used to observe how the
assistant handled different queries and changes to the uploaded
knowledge base.

![Additional question
testing](screenshots/05_more_question_testing_with_new_files.webp)

### 4.5 Checking unsupported answers

The assistant was tested with questions that were not directly supported
by the uploaded documents. These tests were useful for observing how it
responded when relevant evidence was unavailable.

![Hallucination control
test](screenshots/06_hallucination_control_test.webp)

### 4.6 Questions involving multiple documents

The application was also tested with a question requiring information
from more than one uploaded document.

![Multi-document question
test](screenshots/07_multi_document_question_test.webp)

### 4.7 Retrieving lecture content

A question about the content of Lecture 2 was used to check whether the
assistant could retrieve relevant information from the lecture material.

![Lecture 2 retrieval
test](screenshots/08_Lecture2_Content_Retrieval_Test.webp)

## 5. Advanced RAG Architecture

The advanced retrieval activity explored different ways of finding
relevant document chunks before generating an answer. Instead of
depending only on dense vector similarity, the system also incorporates
keyword-based retrieval and reranking.

The retrieval methods evaluated were:

-   **Vector retrieval:** uses dense embeddings to find semantically
    related content.
-   **Vector retrieval with reranking:** applies a cross-encoder to
    reorder the retrieved chunks according to their relevance to the
    question.
-   **BM25:** uses lexical matching to identify documents containing
    relevant terms.
-   **Hybrid retrieval:** combines vector retrieval and BM25 using
    Reciprocal Rank Fusion (RRF).
-   **Hybrid retrieval with reranking:** applies a reranking stage after
    combining the retrieval results.

### 5.1 Architecture overview

The diagram below illustrates the hybrid retrieval and reranking flow,
from the user's question to the generated answer and source citation.

![Advanced RAG architecture](screenshots/11_architecture.webp)

## 6. Evaluation of Retrieval Methods

A separate evaluation script was used to compare the retrieval methods
using the same set of 25 questions. The questions and their expected
evidence were stored in `eval/questions.json`.

The evaluation was run with:

``` powershell
python eval/evaluate.py
```

The generated evaluation results were saved in `eval/results.json`, with
a CSV version also available in the evaluation folder.

### 6.1 Evaluation metrics

-   **Recall@5:** checks whether the expected relevant page appears
    among the top five retrieved results.
-   **Mean Reciprocal Rank (MRR):** measures how highly the first
    relevant result is ranked.
-   **Answer correctness:** measures whether the generated answer
    matches the expected answer keywords.
-   **Retrieval time:** records the time taken to retrieve relevant
    content.
-   **Generation time:** records the time taken to generate the
    response.
-   **Total time:** records the overall response time.

### 6.2 Individual retrieval results

The following screenshots show the terminal output produced when each
retrieval mode was evaluated.

**Vector retrieval**

![Vector retrieval evaluation](screenshots/12_Vector_mode_eval.webp)

**Vector retrieval with reranking**

![Vector reranking evaluation](screenshots/13_Vector_rerank_eval.webp)

**BM25 retrieval**

![BM25 evaluation](screenshots/14_bm25_eval.webp)

**Hybrid retrieval**

![Hybrid retrieval evaluation](screenshots/15_hybrid_mode_eval.webp)

**Hybrid retrieval with reranking**

![Hybrid reranking evaluation](screenshots/16_hybrid_rerank_eval.webp)

### 6.3 Comparison of evaluation results

The results obtained from my evaluation run are summarised below.

  ----------------------------------------------------------------------------------------
  Retrieval      Recall@5         MRR   Correctness   Retrieval   Generation    Total (ms)
  method                                                   (ms)         (ms) 
  ----------- ----------- ----------- ------------- ----------- ------------ -------------
  Vector            0.880       0.716           64%      1582.2      19110.0       20692.5

  Vector +      **1.000**   **0.849**           72%      3188.9      15022.3       18211.4
  reranking                                                                  

  BM25              0.920       0.819       **80%**   **634.2**      12405.8   **13040.5**

  Hybrid            0.880       0.774           68%      1313.5      11120.1       12433.7

  Hybrid +          0.940       0.845           72%      3040.1      10252.9       13293.2
  reranking                                                                  
  ----------------------------------------------------------------------------------------

![Evaluation summary](screenshots/17_eval.webp)

### 6.4 Discussion of results

The evaluation shows that the retrieval methods performed differently
depending on the metric being considered.

-   Vector retrieval with reranking achieved the highest Recall@5 of
    **1.000**, meaning that the expected relevant page was found within
    the top five results for all 25 questions.
-   The same method also achieved the highest MRR of **0.849**,
    indicating strong ranking performance.
-   BM25 achieved the highest answer correctness at **80%** and had the
    lowest retrieval time.
-   Hybrid retrieval alone did not achieve the highest score for any of
    the main quality metrics in this run.
-   Reranking improved the ranking performance of vector retrieval,
    although it added retrieval processing time.
-   Hybrid retrieval with reranking achieved a Recall@5 of **0.940** and
    an MRR of **0.845**, showing that it also performed well in
    retrieving and ranking relevant information.

These results indicate that no single method was best across every
metric. The most suitable approach depends on whether retrieval
coverage, answer correctness or response time is the main priority.

## 7. Additional Application Tests

The application was further tested using different questions and
document combinations. These tests helped examine how it handled
questions about programme information, lecture content, document
comparisons and information that was not available in the uploaded
files.

### Baseline retrieval test

![Baseline retrieval test](screenshots/09_baseline_retrieval_test.webp)

### Additional application test

![Additional application test](screenshots/10_test.webp)

## 8. Overall Observations

-   Dense vector search was useful for finding content based on semantic
    similarity.
-   BM25 was effective when questions contained important terms that
    also appeared in the documents.
-   Combining vector and lexical retrieval provided another way to
    gather relevant chunks.
-   Reranking improved the ordering of retrieved results, particularly
    for vector retrieval in this evaluation.
-   The best result depended on the metric: vector retrieval with
    reranking led in Recall@5 and MRR, while BM25 led in answer
    correctness and response speed.
-   The tests also demonstrated the importance of checking whether an
    answer is supported by the retrieved documents.

## 9. Learning Outcomes

By completing this practical, I gained experience in:

-   Developing a document-based question-answering application using
    Streamlit.
-   Processing PDF documents and preparing text for retrieval.
-   Understanding how embeddings and vector databases support semantic
    search.
-   Comparing dense vector retrieval with BM25 keyword retrieval.
-   Understanding how Reciprocal Rank Fusion combines ranked retrieval
    results.
-   Applying reranking to improve the relevance order of retrieved
    chunks.
-   Evaluating retrieval systems using Recall@5, MRR, answer correctness
    and latency.
-   Testing how a RAG application responds to supported and unsupported
    questions.

## 10. Conclusion

This lab demonstrated how retrieval strategies can influence the quality
and speed of a Retrieval-Augmented Generation system. Through the
application tests and the evaluation of 25 questions, I was able to
compare vector retrieval, BM25, hybrid retrieval and reranking.

The results showed that vector retrieval with reranking provided the
strongest retrieval coverage and ranking performance in my evaluation,
whereas BM25 achieved the highest answer correctness and the fastest
overall response time. This highlighted the trade-off between retrieval
quality and computational cost, and showed why evaluating different
retrieval approaches is important when developing a practical RAG
application.


6. Start the application:

   `streamlit run app.py`

7. Open the local URL provided by Streamlit and upload PDF documents to start asking questions.
