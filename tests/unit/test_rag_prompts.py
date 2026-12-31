from prompts.rag_prompts import (
    RAG_SYSTEM_PROMPT,
    rag_prompt,
)


def test_rag_prompt_contains_question_and_context():
    formatted = rag_prompt.invoke(
        {
            "question": "What are Apple's major risks?",
            "context_text": (
                "[E1]\n"
                "Apple faces supply-chain disruptions."
            ),
        }
    )

    prompt_text = str(formatted)

    assert "What are Apple's major risks?" in prompt_text
    assert "Apple faces supply-chain disruptions." in prompt_text


def test_system_prompt_enforces_evidence_grounding():
    assert "ONLY the SEC filing" in RAG_SYSTEM_PROMPT
    assert "Never invent" in RAG_SYSTEM_PROMPT
    assert "Do not fabricate citations" in RAG_SYSTEM_PROMPT


def test_prompt_requires_evidence_citations():
    assert "[E1]" in RAG_SYSTEM_PROMPT
    assert "Every material factual claim" in RAG_SYSTEM_PROMPT


def test_prompt_handles_insufficient_evidence():
    assert "Insufficient evidence" in RAG_SYSTEM_PROMPT