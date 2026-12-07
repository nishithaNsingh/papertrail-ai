import os
from dotenv import load_dotenv
from openai import OpenAI
from app.generation.citation_validator import (
    validate_and_clean_answer,
    evaluate_answer_grounding
)

def load_llm_client():
    """
    Initialize the NVIDIA NIM client.
    """

    load_dotenv()

    api_key = os.getenv("NVIDIA_API_KEY")

    if not api_key:
        raise ValueError("NVIDIA_API_KEY not found in environment")

    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key
    )

    return client

def generate_answer(
    client,
    query: str,
    context: str
) -> str:
    """
    Generate an answer using NVIDIA Nemotron.
    """

    response = client.chat.completions.create(
        model="nvidia/nemotron-3.5-bolt-e4b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are PaperTrail AI, a research paper assistant. "
                    "Answer questions using only the provided context. "
                    "Do not invent facts. "
                    "If the answer is not available in the context, "
                    "clearly say that the paper does not provide enough information. "
                )
            },
            {
                "role": "user",
                "content": f"""
                Research Paper Context:

                {context}

                Question:
                {query}
                """
            }
        ],
        temperature=0.2,
        max_tokens=800
    )

    return response.choices[0].message.content

def build_context(retrieved_chunks: list[dict]) -> str:
    """
    Build context from retrieved chunks with page references.
    """

    context_parts = []

    for chunk in retrieved_chunks:
        page_number = chunk["page_number"]
        text = chunk["text"]

        context_parts.append(
            f"[Page {page_number}]\n{text}"
        )

    return "\n\n".join(context_parts)


def generate_answer_from_chunks(
    client,
    query: str,
    retrieved_chunks: list[dict]
) -> dict:

    context = build_context(retrieved_chunks)

    # Step 1: Generate answer with citation retry
    generation_result = generate_answer_with_retry(
        client=client,
        query=query,
        context=context,
        retrieved_chunks=retrieved_chunks
    )

    # Step 2: Get validated answer
    citation_result = generation_result["citation_validation"]
    final_answer = citation_result["answer"]

    # Step 3: Evaluate claim-level grounding
    grounding_result = evaluate_answer_grounding(
        client=client,
        answer=final_answer,
        retrieved_chunks=retrieved_chunks
    )

    # Step 4: Return complete result
    return {
        "answer": final_answer,
        "citation_validation": citation_result,
        "retry_attempted": generation_result["retry_attempted"],
        "grounding_report": grounding_result
    }
def generate_answer_with_citations(
    client,
    query: str,
    context: str
) -> str:

    response = client.chat.completions.create(
        model="nvidia/nemotron-3.5-bolt-e4b",
        messages=[
            {
                "role": "system",
                "content": """
                You are PaperTrail AI, a research paper assistant.

                Answer using only the provided research paper context.

                Every factual claim must have a page citation
                in this exact format: [Page N].

                Use only page numbers explicitly provided in the context.
                Never invent page numbers.

                If the context does not contain the answer,
                clearly say that the paper does not provide enough information.

                Do not omit citations from factual claims.
                """
            },
            {
                "role": "user",
                "content": f"""
                Research Paper Context:

                {context}

                Question:
                {query}
                """
            }
        ],
        temperature=0,
        max_tokens=800
    )

    return response.choices[0].message.content

def generate_answer_with_retry(
    client,
    query: str,
    context: str,
    retrieved_chunks: list[dict]
) -> dict:

    # First attempt: normal generation
    answer = generate_answer(
        client=client,
        query=query,
        context=context
    )

    validation = validate_and_clean_answer(
        answer=answer,
        retrieved_chunks=retrieved_chunks
    )

    # Return immediately if citations are valid
    if validation["is_valid"]:
        return {
            "answer": answer,
            "citation_validation": validation,
            "retry_attempted": False
        }

    # Second attempt: enforce citations
    retry_answer = generate_answer_with_citations(
        client=client,
        query=query,
        context=context
    )

    retry_validation = validate_and_clean_answer(
        answer=retry_answer,
        retrieved_chunks=retrieved_chunks
    )

    return {
        "answer": retry_answer,
        "citation_validation": retry_validation,
        "retry_attempted": True
    }


