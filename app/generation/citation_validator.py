import re
import json

def extract_citations(answer: str) -> list[int]:
    """
    Extract page numbers cited in an answer.
    """

    matches = re.findall(
        r"\[Page\s+(\d+)\]",
        answer,
        re.IGNORECASE
    )

    return sorted(set(int(page) for page in matches))

def validate_citations(
    answer: str,
    retrieved_chunks: list[dict]
) -> dict:
    """
    Validate whether cited pages exist in retrieved chunks.
    """

    cited_pages = extract_citations(answer)

    available_pages = sorted({
        chunk["page_number"]
        for chunk in retrieved_chunks
    })

    invalid_citations = [
        page for page in cited_pages
        if page not in available_pages
    ]

    return {
        "is_valid": len(invalid_citations) == 0,
        "cited_pages": cited_pages,
        "available_pages": available_pages,
        "invalid_citations": invalid_citations
    }

def remove_invalid_citations(
    answer: str,
    invalid_citations: list[int]
) -> str:
    """
    Remove citations that reference unavailable pages.
    """

    for page in invalid_citations:
        answer = re.sub(
            rf"\s*\[Page\s+{page}\]\s*",
            " ",
            answer,
            flags=re.IGNORECASE
        )

    answer = re.sub(r"\s+([.,!?;:])", r"\1", answer)
    answer = re.sub(r"\s+", " ", answer)

    return answer.strip()

def validate_and_clean_answer(
    answer: str,
    retrieved_chunks: list[dict]
) -> dict:

    validation = validate_citations(
        answer,
        retrieved_chunks
    )

    cleaned_answer = remove_invalid_citations(
        answer,
        validation["invalid_citations"]
    )

    has_citations = bool(validation["cited_pages"])

    return {
        "answer": cleaned_answer,
        "is_valid": validation["is_valid"] and has_citations,
        "has_citations": has_citations,
        "cited_pages": validation["cited_pages"],
        "invalid_citations": validation["invalid_citations"]
    }
def extract_claims(answer: str) -> list[str]:
    """
    Extract individual claims from a generated answer.
    """

    sentences = re.split(
        r"(?<=[.!?])\s+",
        answer.strip()
    )

    claims = []

    for sentence in sentences:
        sentence = re.sub(
            r"\s*\[Page\s+\d+\]\s*",
            " ",
            sentence,
            flags=re.IGNORECASE
            ).strip()
        sentence = re.sub(r"\s+([.,!?;:])", r"\1", sentence)

        if sentence:
            claims.append(sentence)

    return claims

def extract_claims_with_citations(answer: str) -> list[dict]:
    sentences = re.split(
        r"(?<=[.!?])\s+",
        answer.strip()
    )

    claims = []

    for sentence in sentences:
        cited_pages = [
            int(page)
            for page in re.findall(
                r"\[Page\s+(\d+)\]",
                sentence,
                re.IGNORECASE
            )
        ]

        claim_text = re.sub(
            r"\s*\[Page\s+\d+\]\s*",
            " ",
            sentence,
            flags=re.IGNORECASE
        )

        claim_text = re.sub(
            r"\s+([.,!?;:])",
            r"\1",
            claim_text
        ).strip()

        if claim_text:
            claims.append({
                "claim": claim_text,
                "cited_pages": sorted(set(cited_pages))
            })

    return claims

def map_claims_to_evidence(
    claims: list[dict],
    retrieved_chunks: list[dict]
) -> list[dict]:

    mapped_claims = []

    for claim in claims:
        cited_pages = claim["cited_pages"]

        if cited_pages:
            evidence = [
                chunk
                for chunk in retrieved_chunks
                if chunk["page_number"] in cited_pages
            ]
        else:
            evidence = retrieved_chunks

        mapped_claims.append({
            **claim,
            "evidence": evidence
        })

    return mapped_claims
def verify_claim_support(
    client,
    claim: str,
    evidence: list[dict]
) -> dict:

    if not evidence:
        return {
            "claim": claim,
            "status": "insufficient",
            "reason": "No evidence available."
        }

    evidence_text = "\n\n".join(
        f"[Page {item['page_number']}] {item['text']}"
        for item in evidence
    )

    response = client.chat.completions.create(
        model="nvidia/nemotron-3.5-bolt-e4b",
        messages=[
            {
                "role": "system",
                "content": """
                You are an evidence verification system.

                Your task is to determine whether the provided evidence
                supports the given claim.

                Classify the claim into exactly one status:

                supported:
                The evidence directly supports the claim.

                contradicted:
                The evidence directly conflicts with the claim.

                insufficient:
                The evidence does not provide enough information
                to determine whether the claim is true.

                Do not use outside knowledge.
                Do not assume missing information.
                Treat the evidence as the only source of truth.

                Return only valid JSON in this format:

                {
                    "status": "supported",
                    "reason": "Short explanation based on the evidence."
                }
                """
            },
            {
                "role": "user",
                "content": f"""
                Claim:
                {claim}

                Evidence:
                {evidence_text}
                """
            }
        ],
        temperature=0,
        max_tokens=200
    )

    result = json.loads(
        response.choices[0].message.content
    )

    return {
        "claim": claim,
        "status": result["status"],
        "reason": result["reason"]
    }

def verify_all_claims(
    client,
    mapped_claims: list[dict]
) -> list[dict]:

    verification_results = []

    for item in mapped_claims:
        result = verify_claim_support(
            client=client,
            claim=item["claim"],
            evidence=item["evidence"]
        )

        verification_results.append({
            **item,
            "verification": {
                "status": result["status"],
                "reason": result["reason"]
            }
        })

    return verification_results

def calculate_citation_coverage(
    verification_results: list[dict]
) -> dict:

    total_claims = len(verification_results)

    supported = sum(
        1 for item in verification_results
        if item["verification"]["status"] == "supported"
    )

    contradicted = sum(
        1 for item in verification_results
        if item["verification"]["status"] == "contradicted"
    )

    insufficient = sum(
        1 for item in verification_results
        if item["verification"]["status"] == "insufficient"
    )

    coverage = (
        (supported / total_claims) * 100
        if total_claims > 0
        else 0
    )

    return {
        "total_claims": total_claims,
        "supported": supported,
        "contradicted": contradicted,
        "insufficient": insufficient,
        "support_coverage": round(coverage, 2)
    }

def evaluate_answer_grounding(
    client,
    answer: str,
    retrieved_chunks: list[dict]
) -> dict:

    # Step 1: Extract claims and their citations
    claims = extract_claims_with_citations(answer)

    # Step 2: Map claims to retrieved evidence
    mapped_claims = map_claims_to_evidence(
        claims,
        retrieved_chunks
    )

    # Step 3: Verify every claim against its evidence
    verification_results = verify_all_claims(
        client,
        mapped_claims
    )

    # Step 4: Calculate support coverage
    coverage = calculate_citation_coverage(
        verification_results
    )

    return {
        "answer": answer,
        "claim_verifications": verification_results,
        "coverage": coverage
    }