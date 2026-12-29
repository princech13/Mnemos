# Embeddings and vector search

An embedding turns a piece of text into a list of numbers called a vector, so that texts with
similar meaning end up close together. The sentence-transformers model all-MiniLM-L6-v2 produces
vectors with 384 dimensions.

## Similarity

Cosine similarity measures the angle between two vectors. When vectors are normalized to length 1,
cosine similarity and inner product give the same ranking, and squared L2 distance equals
2 minus 2 times the cosine similarity. A score of 1.0 means the vectors point the same way.

## Indexes

Searching every vector gives exact results but is slow at scale, so vector databases use
approximate nearest neighbour (ANN) indexes. IVF_FLAT groups vectors into clusters and only
searches the nprobe closest clusters, so raising nprobe improves recall but costs time.
HNSW builds a layered graph of neighbours and is usually faster at query time but uses more
memory. Every ANN index trades a little recall for a lot of speed.

## Metadata filters

A metadata filter restricts the search to vectors whose attributes match, such as a team name,
a date range or a single document. Filtering before the vector search keeps results from
leaking across tenants and avoids ranking chunks the user should never see.

## pgvector

pgvector adds a vector column type and similarity operators to Postgres. It lets a team keep
embeddings next to relational data and use ordinary SQL transactions, which is convenient
until the collection grows beyond what a single database server handles comfortably.
