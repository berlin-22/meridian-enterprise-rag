
from meridian_enterprise_rag.generation.answer_generator import AnswerGenerator
from meridian_enterprise_rag.guardrails.access_control import UserPrincipal


def main():
    generator = AnswerGenerator()

    if not generator.api_key:
        print("ERROR: Groq API key is not configured.")
        return

    principal = UserPrincipal(
        user_id="live-test-user",
        role="SUPPORT_AGENT",
    )

    question = "What procedures are documented for customer support?"

    print("=" * 65)
    print("MERIDIAN — LIVE GROQ GENERATION TEST")
    print("=" * 65)
    print("Model:", generator.model)
    print("Question:", question)

    result = generator.answer_question(
        question=question,
        principal=principal,
        top_k=5,
    )

    print("\n--- GENERATION RESULT ---")
    print("Status:", result.evidence_status)
    print("Authorized chunks:", result.authorized_chunk_count)

    print("\n--- GENERATED ANSWER ---")
    print(result.answer)

    print("\n--- CITATIONS ---")
    print(result.formatted_citations)

    if result.evidence_status != "GROUNDED":
        print("\nLIVE GENERATION FAILED OR WAS UNAVAILABLE.")
        return

    print("\nLIVE GROQ GENERATION COMPLETED.")
    print("Manually verify that every factual claim is supported")
    print("by the cited evidence.")


if __name__ == "__main__":
    main()
