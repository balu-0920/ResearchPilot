"""ResearchPilot's retrieval engine: independent dense and BM25 retrievers, fusion, optional reranking, query transformation.

    query -> transform -> [dense retriever | BM25 retriever] -> fusion (RRF / linear) -> dedupe -> optional cross-encoder -> top-K

`rag.retrieval.retrieve_chunks` is the single entry point every part of the app uses (LangChain retriever, graph, agent tools).
"""
