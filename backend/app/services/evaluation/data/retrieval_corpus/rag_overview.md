# Retrieval Augmented Generation Overview

## What it is
Retrieval augmented generation, usually shortened to RAG, answers a question by first looking up passages from a document collection and then asking a language model to write the answer from those passages. The model does not have to remember the facts; it reads them at question time.

## Why teams use it
Grounding answers in retrieved text reduces hallucination, because every statement can be traced to a passage. It also keeps knowledge fresh: updating the documents updates the answers, with no retraining of the model.

## The basic pipeline
A typical pipeline has five stages: documents are split into chunks, each chunk is turned into an embedding vector, the vectors are stored in an index, the user question is embedded and matched against the index, and the best passages are placed into the prompt of the model together with the question.

## Typical failure modes
Answers go wrong when the right passage is never retrieved, when a retrieved passage is ignored by the model, or when the model states something the passages do not support. Measuring retrieval separately from generation makes these cases easier to tell apart.
