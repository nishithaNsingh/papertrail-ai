from unittest.mock import patch

from app.generation.answer_generator import generate_answer_with_retry


retrieved_chunks = [
    {
        "text": "Reinforcement learning trains agents using rewards.",
        "page_number": 1,
        "chunk_index": 0
    }
]

# TEST 1: First answer already has valid citations

with patch(
    "app.generation.answer_generator.generate_answer",
    return_value="RL trains agents using rewards [Page 1]."
), patch(
    "app.generation.answer_generator.generate_answer_with_citations"
) as retry_mock:

    result = generate_answer_with_retry(
        client=None,
        query="Explain reinforcement learning.",
        context="[Page 1] RL trains agents using rewards.",
        retrieved_chunks=retrieved_chunks
    )

    print("\nTEST 1: VALID CITATION")
    print(result)
    print("Retry called:", retry_mock.called)


# TEST 2: First answer has no citations

with patch(
    "app.generation.answer_generator.generate_answer",
    return_value="RL trains agents using rewards."
), patch(
    "app.generation.answer_generator.generate_answer_with_citations",
    return_value="RL trains agents using rewards [Page 1]."
) as retry_mock:

    result = generate_answer_with_retry(
        client=None,
        query="Explain reinforcement learning.",
        context="[Page 1] RL trains agents using rewards.",
        retrieved_chunks=retrieved_chunks
    )

    print("\nTEST 2: MISSING CITATION")
    print(result)
    print("Retry called:", retry_mock.called)
from app.generation.answer_generator import (
    load_llm_client,
    generate_answer_from_chunks
)

client = load_llm_client()

result = generate_answer_from_chunks(
    client=client,
    query="Explain reinforcement learning.",
    retrieved_chunks=retrieved_chunks
)

print("\nACTUAL INTEGRATION TEST")
print("ANSWER:", result["answer"])
print("CITATION:", result["citation_validation"])
print("RETRY:", result["retry_attempted"])
print("GROUNDING:", result["grounding_report"]["coverage"])
    