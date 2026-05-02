from langchain.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from rank_bm25 import BM25Okapi
from langchain.docstore.document import Document
import numpy as np

class HybridRAG:
    def __init__(self, docs):
        self.docs = docs
        self.texts = [doc.page_content for doc in docs]

        # ✅ OpenAI Embeddings
        self.embeddings = OpenAIEmbeddings()
        self.vectorstore = FAISS.from_documents(docs, self.embeddings)

        # BM25
        tokenized = [text.split() for text in self.texts]
        self.bm25 = BM25Okapi(tokenized)

    def reciprocal_rank_fusion(self, rankings, k=60):
        """
        rankings: list of ranked doc index lists
        """
        scores = {}

        for rank_list in rankings:
            for rank, doc_id in enumerate(rank_list):
                scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)

        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def retrieve(self, query, top_k=3):
        # Dense search
        dense_results = self.vectorstore.similarity_search_with_score(query, k=top_k)
        dense_indices = [self.docs.index(doc) for doc, _ in dense_results]

        # Sparse search
        tokenized_query = query.split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        sparse_indices = list(np.argsort(bm25_scores)[::-1][:top_k])

        # ✅ RRF fusion
        fused = self.reciprocal_rank_fusion([dense_indices, sparse_indices])

        # Select top docs
        top_docs = [self.docs[idx] for idx, _ in fused[:top_k]]

        return top_docs