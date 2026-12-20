# Chunking Documents

## Why chunk
Models and indexes work on passages, not whole files. A chunk should be small enough to be about one thing and large enough to make sense alone.

## Size
Chunks of a few hundred characters up to about a thousand are a common starting range. Very small chunks lose context, and very large chunks mix several topics into one vector so that none of them is represented well.

## Overlap
Neighbouring pieces can share a little text at their boundaries so that a sentence cut in two is still complete in one of them. Too much sharing wastes space and produces near-identical results.

## Structure-aware splitting
Splitting at headings keeps each chunk inside one section, and the heading trail can be stored with the chunk to show where it came from. Short sections can be merged so that a heading does not become a tiny fragment.

## Metadata
Every chunk should keep its file name, page number and section, because citations are built from this information and not from the model.
