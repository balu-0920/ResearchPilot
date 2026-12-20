# Dense Retrieval with Embeddings

## How dense retrieval works
Dense retrieval maps the question and every chunk to vectors with an embedding model, and returns the chunks whose vectors lie closest to the question vector. Closeness is measured with cosine similarity, which compares the direction of two vectors and ignores their length.

## Strengths
Because the embedding model places related meanings near each other, a question phrased differently from the document can still find it. A question about "ways to cut costs" can match a passage about "reducing spending" even though no word is shared.

## Weaknesses
Dense models compress a passage into a fixed number of numbers, so rare identifiers, product codes and exact numbers are often blurred away. A question for one specific error code may return passages about errors in general instead of the passage that names that code.

## The BGE small model
The BGE small English model produces 384 numbers per text and is small enough to run on a CPU. For short questions it expects an instruction in front of the query, while documents are embedded without it. Using the instruction for queries only keeps both sides consistent with how the model was trained.

## Approximate nearest neighbour search
Comparing the question with every vector becomes slow for large collections, so indexes such as HNSW build a graph of neighbours and search it greedily. The result is approximate: it may miss a true neighbour in exchange for much lower latency.
