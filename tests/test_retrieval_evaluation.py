from app.retrieval.evaluation import(recall_at_k,f1_at_k,mean_reciprocal_rank,dcg_at_k,ndcg_at_k) 


# Precision@K — relevance of retrieved chunks.
# Recall@K — coverage of relevant chunks.
# F1@K — balance between precision and recall.
#MRR@K	How early the first relevant result appears
#NDCG@K -Normalized Discounted Cumulative Gain evaluates the quality of the entire ranking, not just the first relevant result.
retrieved_chunks = [
    {"chunk_id": "chunk_1"},
    {"chunk_id": "chunk_2"},
    {"chunk_id": "chunk_3"},
    {"chunk_id": "chunk_4"},
    {"chunk_id": "chunk_5"}
]

relevant_chunk_ids = {
    "chunk_1",
    "chunk_3",
    "chunk_5",
    "chunk_6",
    "chunk_7"
}

score = recall_at_k(
    retrieved_chunks=retrieved_chunks,
    relevant_chunk_ids=relevant_chunk_ids,
    k=5
)

print("Recall@5:", score)
print("Percentage:", score * 100)



precision = 0.6
recall = 0.6

score = f1_at_k(
    precision=precision,
    recall=recall
)

print("F1@5:", score)
print("Percentage:", score * 100)



retrieved_results = [
    # Query 1: First relevant result at rank 1
    [
        {"chunk_id": "A"},
        {"chunk_id": "B"},
        {"chunk_id": "C"}
    ],

    # Query 2: First relevant result at rank 2
    [
        {"chunk_id": "D"},
        {"chunk_id": "E"},
        {"chunk_id": "F"}
    ],

    # Query 3: First relevant result at rank 3
    [
        {"chunk_id": "G"},
        {"chunk_id": "H"},
        {"chunk_id": "I"}
    ]
]

relevant_chunk_ids = [
    {"A"},
    {"E"},
    {"I"}
]

score = mean_reciprocal_rank(
    retrieved_results=retrieved_results,
    relevant_chunk_ids=relevant_chunk_ids,
    k=5
)

print("MRR@5:", score)




relevance_scores = [3, 2, 0, 1, 0]

score = dcg_at_k(
    relevance_scores=relevance_scores,
    k=5
)

print("DCG@5:", score)




relevance_scores = [3, 2, 0, 1, 0]

score = ndcg_at_k(
    relevance_scores=relevance_scores,
    k=5
)

print("NDCG@5:", score)