# Keyword Search with BM25

## The idea
BM25 is a ranking function that scores a chunk by the query words it contains. Words that are rare across the collection count for more than common ones, and a word repeated many times helps only up to a point.

## Parameters k1 and b
The parameter k1 controls term frequency saturation: with a small k1, repeating a word adds almost nothing after the first occurrence. The parameter b controls length normalisation: at b equal to 1 long chunks are penalised fully, at 0 length is ignored. Common defaults are k1 of 1.5 and b of 0.75.

## Where keyword search wins
Exact strings are its strength. A product code, an error identifier, a function name or a person's surname is matched literally, so the one chunk that contains it is found even when the embedding model knows nothing about it.

## Where keyword search loses
It cannot connect different words with the same meaning. A question about "cheap options" will not match a passage that only says "low cost", because no word overlaps.

## Practical notes
Text is lower-cased and split into words before indexing, and very common words such as "the" are removed because they carry no ranking signal.
