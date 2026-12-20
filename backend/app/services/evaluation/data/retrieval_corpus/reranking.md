# Reranking with Cross-Encoders

## Two kinds of models
An embedding model, also called a bi-encoder, encodes the question and the passage separately and compares the vectors. A cross-encoder reads the question and the passage together in one pass and outputs a single relevance score.

## Accuracy versus cost
Reading the pair jointly lets the model notice details such as negation and qualifiers, so a cross-encoder is usually more accurate. The price is speed: nothing can be precomputed, and every candidate needs a full model pass for each new question.

## Where it fits
Because of that cost, a cross-encoder is applied only to a short list of candidates, typically twenty to fifty, produced by a cheaper first stage. The final top results are then chosen by the reranker score.

## Operational advice
Load the model once when the service starts, score candidates in batches, and set a timeout. If the reranker is unavailable or too slow, fall back to the order produced by the first stage instead of failing the request.
