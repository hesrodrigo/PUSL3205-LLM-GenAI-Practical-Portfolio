"Hybrid retrieval: BM25 + vector search, RRF fusion, cross-encode rerank"

import hashlib
import re
import threading
import time
from ingest import get_vectorstore
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2"
rrf_k=60

MODES=("vector", "vector_rerank", "bm25", "hybrid", "hybrid_rerank",)
token_pattern= re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

stop_words={
    "a", "about", "after", "again", "all", "also", "am", "an",
        "and", "any", "are", "as", "at", "be", "because", "been",
        "before", "being", "between", "both", "but", "by", "can",
        "could", "did", "do", "does", "doing", "during", "each",
        "few", "for", "from", "further", "had", "has", "have",
        "having", "he", "her", "here", "hers", "him", "his", "how",
        "i", "if", "in", "into", "is", "it", "its", "just", "me",
        "more", "most", "my", "no", "nor", "not", "of", "on", "once",
        "only", "or", "other", "our", "out", "over", "own", "same",
        "she", "should", "so", "some", "such", "than", "that", "the",
        "their", "them", "then", "there", "these", "they", "this",
        "those", "through", "to", "too", "under", "until", "up",
        "very", "was", "we", "were", "what", "when", "where", "which",
        "while", "who", "whom", "why", "will", "with", "would", "you",
        "your",

}

def chunk_identity(chunk):
    return (
        chunk.metadata.get("filename", ""),
        chunk.metadata.get("page", 0),
        chunk.text.strip()
    )

def tokenize(txt):
    return[token for token in token_pattern.findall(txt.lower())
           if token not in stop_words]

def chunk_key(txt):
    return hashlib.sha1(txt.strip().encode("utf-8")).hexdigest()

class Chunk:
    "Retrive independant chunks"

    def __init__(self, text, metadata, chunk_id=None):
        self.text=text
        self.metadata= metadata
        self.id=chunk_id or chunk_key(text)

    def to_doc(self):
        return Document(page_content=self.text, metadata=dict(self.metadata))

    @property
    def page(self):
        return (self.metadata.get("page") or 0)+1




class BM25Index:
    "In memory BM25 over every chunk stored in chroma"

    def __init__(self, chunks):
        self.chunks=chunks
        corpus=[tokenize(chunk.text) for chunk in chunks]
        self.bm25= BM25Okapi(corpus) if corpus else None

    def search(self, query,k):
        if self.bm25 is None or not self.chunks:
            return[]

        tokens=tokenize(query)
        if not tokens:
            return []

        scores= self.bm25.get_scores(tokens)
        ranked=sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
        results=[]
        for i in ranked[:k]:
            score=float(scores[i])
            if score <=0:
                continue
            results.append((self.chunks[i], score))

        return results

bm25_cache = {"count": None, "index": None}
bm25_lock = threading.Lock()

reranker =None
reranker_lock=threading.Lock()

def get_reranker():
    global reranker
    if reranker is None:
        with reranker_lock:
            if reranker is None:
                reranker = CrossEncoder(reranker_model)
    return reranker


def load_chunks(vectorstore):
    data=vectorstore.get(include=["documents", "metadatas"])

    ids=data.get("ids") or []
    docs=data.get("documents") or []
    meta= data.get("metadatas") or []

    chunks=[]
    for chunk_id, text, metadata in zip(ids, docs, meta):
        if text: 
            chunks.append(Chunk(text, metadata, chunk_id=chunk_id))

    return chunks


def get_bm25_index():
    "build BM25 once; rebuild auto after new ingestion"

    vectorstore= get_vectorstore()
    count= vectorstore._collection.count()

    with bm25_lock:
        if (bm25_cache["index"] is not None and bm25_cache["count"]== count):
            return bm25_cache["index"]

        chunks=load_chunks(vectorstore)
        index=BM25Index(chunks)
        bm25_cache["index"] = index
        bm25_cache["count"]= count
        return index


def vec_search(que, k):
    vectorstore= get_vectorstore()
    docs= vectorstore.similarity_search(que, k=k)
    return[Chunk(doc.page_content, doc.metadata) for doc in docs]


def bm25_search(que, k):
    index=get_bm25_index()
    return[chunk for chunk , _ in index.search(que, k)]

def reciprocal_rank_fusion(ranked_list, k=rrf_k):
    "merge ranked list with reciprocal rank fusion"
    fused={}
    for ranked in ranked_list:
        for rank, chunk in enumerate(ranked, start=1):
            key=chunk_identity(chunk)

            if key not in fused:
                fused[key] = {"chunk": chunk, "score": 0.0}
            fused[key]["score"] +=1.0/(k+rank)

    merged=sorted(fused.values(), key=lambda item: item ["score"], reverse=True)

    return[item["chunk"] for item in merged]


def rerank(que, chunks, top_n):
    if not chunks:
        return[]

    pairs=[(que, chunk.text) for chunk in chunks]
    scores= get_reranker().predict(pairs)

    ranked=sorted(zip(chunks, scores), key=lambda item: float(item[1]), reverse=True)

    return[chunk for chunk,_ in ranked[:top_n]]


def retrieve(que, mode="hybrid_rerank", top_n=5, k_vect=20, k_bm25=20, fuse_k=20):
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}. Choose from {MODES}")

    timing={}
    started=time.perf_counter()

    if mode in ("vector", "vector_rerank"):
        t0=time.perf_counter()
        vec_chunks=vec_search(que, k_vect)
        timing["vector_ms"] = (time.perf_counter()-t0)*1000

        if mode== "vector":
            chunks= vec_chunks[:top_n]
        else:
            t0=time.perf_counter()
            chunks= rerank(que, vec_chunks, top_n)
            timing["rerank_ms"]=(time.perf_counter()-t0) *1000

    elif mode=="bm25":
        t0=time.perf_counter()
        chunks= bm25_search(que, k_bm25) [:top_n]
        timing["bm25_ms"]=(time.perf_counter()-t0) *1000

    else:
        t0=time.perf_counter()
        vec_chunks= vec_search(que, k_vect)
        timing["vector_ms"]=(time.perf_counter()-t0) *1000

        t0=time.perf_counter()
        bm25_chunks= bm25_search(que, k_bm25) 
        timing["bm25_ms"]=(time.perf_counter()-t0) *1000

        t0=time.perf_counter()
        fused= reciprocal_rank_fusion([vec_chunks, bm25_chunks])
        timing["fusion_ms"]= (time.perf_counter()-t0) * 1000

        if mode == "hybrid":
            chunks=fused[:top_n]
        else:
            t0=time.perf_counter()
            chunks= rerank(que, fused[:fuse_k], top_n)
            timing["rerank_ms"]=(time.perf_counter()-t0)*1000

    timing["total_ms"] = (time.perf_counter()- started) * 1000
    return  chunks, timing


