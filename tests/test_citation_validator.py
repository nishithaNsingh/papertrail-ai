from app.generation.citation_validator import evaluate_answer_grounding,validate_and_clean_answer
from app.generation.answer_generator import load_llm_client
from app.generation.citation_validator import (
    extract_claims_with_citations,
    map_claims_to_evidence
)

client = load_llm_client()

answer = """
Reinforcement learning trains agents using rewards [Page 1].
Reinforcement learning does not use rewards [Page 1].
Reinforcement learning was invented in 1985 [Page 1].
"""

retrieved_chunks = [
    {
        "text": (
            "Reinforcement learning trains agents by allowing "
            "them to interact with an environment and receive rewards."
        ),
        "page_number": 1,
        "chunk_index": 0
    }
]

result = evaluate_answer_grounding(
    client=client,
    answer=answer,
    retrieved_chunks=retrieved_chunks
)

print("\nGROUNDING REPORT")
print(result["coverage"])

print("\nCLAIM VERIFICATIONS")

for item in result["claim_verifications"]:
    print("\nClaim:", item["claim"])
    print("Status:", item["verification"]["status"])
    print("Reason:", item["verification"]["reason"])



retrieved_chunks = [
    {
        "text": "Reinforcement learning trains agents using rewards.",
        "page_number": 1,
        "chunk_index": 0
    },
    {
        "text": "Deep learning uses neural networks.",
        "page_number": 2,
        "chunk_index": 0
    }
]

answer = (
    "Reinforcement learning trains agents using rewards "
    "[Page 99]."
)

result = validate_and_clean_answer(
    answer=answer,
    retrieved_chunks=retrieved_chunks
)

print("\nINVALID CITATION TEST")
print(result)




answer = "Quantum computing uses qubits to process information."

retrieved_chunks = [
    {
        "text": "Reinforcement learning trains agents using rewards.",
        "page_number": 1,
        "chunk_index": 0
    }
]

result = evaluate_answer_grounding(
    client=load_llm_client(),
    answer=answer,
    retrieved_chunks=retrieved_chunks
)

print("\nNO CITATION / IRRELEVANT EVIDENCE TEST")
print(result["coverage"])
print(result["claim_verifications"])

answer = """
Reinforcement learning uses rewards to train agents [Page 1].
Deep learning uses neural networks [Page 2].
"""

retrieved_chunks = [
    {
        "text": "Reinforcement learning trains agents using rewards.",
        "page_number": 1,
        "chunk_index": 0
    },
    {
        "text": "Deep learning uses neural networks.",
        "page_number": 2,
        "chunk_index": 0
    },
    {
        "text": "Machine learning is a subset of AI.",
        "page_number": 3,
        "chunk_index": 0
    }
]

claims = extract_claims_with_citations(answer)

result = map_claims_to_evidence(
    claims=claims,
    retrieved_chunks=retrieved_chunks
)

for item in result:
    print("\nClaim:", item["claim"])
    print("Cited pages:", item["cited_pages"])
    print("Evidence pages:", [
        chunk["page_number"]
        for chunk in item["evidence"]
    ])