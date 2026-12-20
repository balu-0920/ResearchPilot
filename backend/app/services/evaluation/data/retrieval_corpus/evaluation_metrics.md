# Measuring Retrieval Quality

## Precision and recall at K
Precision at K is the fraction of the top K results that are relevant. Recall at K is the fraction of all relevant items that appear in the top K. Raising K tends to raise recall and lower precision.

## Mean reciprocal rank
The reciprocal rank of a query is 1 divided by the position of the first relevant result, and the mean over all queries is the mean reciprocal rank, or MRR. It rewards putting one good answer near the top.

## Average precision
Mean average precision, or MAP, averages the precision at each position where a relevant result appears, so it rewards ranking all relevant results early.

## Discounted gain
nDCG, the normalised discounted cumulative gain, gives each relevant result a gain that is discounted by the logarithm of its position and divides by the best achievable value. It handles graded relevance as well as yes or no labels.

## Hit rate
Hit rate at K is the share of queries for which at least one relevant result is in the top K.

## Caution
Small test sets give noisy numbers; a difference of a few percent between two configurations may not be real.
