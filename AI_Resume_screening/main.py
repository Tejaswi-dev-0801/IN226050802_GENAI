"""
AI Resume Screening System
Main entry point - orchestrates the full pipeline for all candidates
"""

import os
from dotenv import load_dotenv
from chains.screening_chain import build_screening_chain
from data.resumes import RESUMES
from data.job_description import JOB_DESCRIPTION

load_dotenv()

# LangSmith tracing configuration
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "ai-resume-screening"


def run_screening_pipeline(candidate_name: str, resume_text: str, job_description: str) -> dict:
    """
    Run the full screening pipeline for a single candidate.

    Args:
        candidate_name: Name/label for the candidate
        resume_text: Raw resume content
        job_description: Job description to match against

    Returns:
        Dictionary containing extracted skills, match analysis, score, and explanation
    """
    print(f"\n{'=' * 60}")
    print(f"Processing candidate: {candidate_name}")
    print(f"{'=' * 60}")

    chain = build_screening_chain()

    result = chain.invoke({
        "resume": resume_text,
        "job_description": job_description,
        "candidate_name": candidate_name
    })

    print(f"\nCandidate     : {candidate_name}")
    print(f"Score         : {result.get('score', 'N/A')}")
    print(f"\nSkills Found  :\n{result.get('skills', 'N/A')}")
    print(f"\nMatch Analysis:\n{result.get('match', 'N/A')}")
    print(f"\nExplanation   :\n{result.get('explanation', 'N/A')}")

    return result


def main():
    """
    Entry point - iterates over all candidate resumes and runs the screening pipeline.
    """
    print("AI Resume Screening System")
    print("Powered by LangChain + ChatGroq (LLaMA 3.1)")
    print(f"{'=' * 60}\n")

    all_results = {}

    for candidate_label, resume_text in RESUMES.items():
        result = run_screening_pipeline(
            candidate_name=candidate_label,
            resume_text=resume_text,
            job_description=JOB_DESCRIPTION
        )
        all_results[candidate_label] = result

    # Summary table
    print(f"\n\n{'=' * 60}")
    print("SCREENING SUMMARY")
    print(f"{'=' * 60}")
    print(f"{'Candidate':<25} {'Score':>10}")
    print(f"{'-' * 36}")
    for label, result in all_results.items():
        score = result.get("score", "N/A")
        print(f"{label:<25} {str(score):>10}")

    print(f"\nAll runs traced to LangSmith project: ai-resume-screening")


if __name__ == "__main__":
    main()
