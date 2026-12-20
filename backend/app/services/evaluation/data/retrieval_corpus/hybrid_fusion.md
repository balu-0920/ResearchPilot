# Combining Rankings: Hybrid Search and Fusion

## Why combine
Dense retrieval finds meaning and keyword search finds exact strings, so each one fails where the other succeeds. Running both and merging their results covers both kinds of question.

## Reciprocal rank fusion
Reciprocal rank fusion, written RRF, merges ranked lists using only the position of each chunk. A chunk at rank r in a list receives 1 divided by the sum of a constant k and r. The scores from every list are added, and chunks are sorted by the total. The constant k is usually 60, which keeps the first few ranks from dominating.

## Why ranks instead of scores
A cosine similarity lies between 0 and 1, while a BM25 score can be any positive number, so the two cannot be added directly. Ranks are comparable across retrievers, which is why RRF needs no tuning of score scales.

## Linear fusion
The alternative is to rescale each score list to the range 0 to 1 and take a weighted sum. It can work well when the weights are tuned on labelled data, but it is sensitive to outlier scores.

## Weights
Each list can be given a weight in RRF. Giving the keyword list a weight of 2 makes exact-term matches count twice as much as dense matches.
