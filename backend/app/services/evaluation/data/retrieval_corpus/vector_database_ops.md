# Operating the Vector Index

## Index definition
The vector index is defined on the embedding field with numDimensions 384 and cosine similarity, and the project identifier is declared as a filter field so that a search can be limited to one project. If the embedding model is changed to one with a different number of dimensions, the index must be recreated.

## Search parameters
A vector query sets numCandidates, the number of neighbours examined inside the index, and limit, the number of results returned. A larger numCandidates improves recall at the cost of latency; a common choice is ten to twenty times the limit.

## Index readiness
A new index takes a short time to become queryable. Until then searches return an error, and the application reports that search is temporarily unavailable instead of returning empty answers.

## Isolation
Every query carries a filter on the project identifier, so one project can never see the chunks of another.

## Re-embedding
After a model change, stored chunks can be re-embedded from their saved text with the re-embedding command, which updates vectors in place without uploading documents again.
