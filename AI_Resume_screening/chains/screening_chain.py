"""
Screening chain - assembles the full 4-step pipeline using LCEL.
Steps: Skill Extraction -> Matching -> Scoring -> Explanation
"""

import os
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from prompts.extraction_prompt import skill_extraction_prompt
from prompts.matching_prompt import matching_prompt
from prompts.scoring_prompt import scoring_prompt
from prompts.explanation_prompt import explanation_prompt


def get_llm() -> ChatGroq:
    """
    Initialise and return the ChatGroq LLM instance.
    Model: llama-3.1-8b-instant
    """
    return ChatGroq(
        model="llama-3.1-8b-instant",
        timeout=30
    )


def build_screening_chain():
    """
    Build the full screening pipeline using LCEL (LangChain Expression Language).

    Pipeline:
        1. Skill Extraction  - extract skills, experience, tools from resume
        2. Matching          - compare extracted profile against job description
        3. Scoring           - assign a 0-100 fit score
        4. Explanation       - generate human-readable reasoning

    Returns:
        A callable LCEL chain that accepts a dict with keys:
            - resume
            - job_description
            - candidate_name
        And returns a dict with keys:
            - skills, match, score, explanation
    """
    llm = get_llm()
    parser = StrOutputParser()

    # Step 1: Skill Extraction chain
    extraction_chain = skill_extraction_prompt | llm | parser

    # Step 2: Matching chain (needs skills_extracted + job_description)
    matching_chain = matching_prompt | llm | parser

    # Step 3: Scoring chain (needs match_analysis)
    scoring_chain = scoring_prompt | llm | parser

    # Step 4: Explanation chain
    explanation_chain = explanation_prompt | llm | parser

    def full_pipeline(inputs: dict) -> dict:
        """
        Execute all four pipeline steps sequentially, passing outputs forward.

        Args:
            inputs: dict with keys - resume, job_description, candidate_name

        Returns:
            dict with keys - skills, match, score, explanation
        """
        resume = inputs["resume"]
        job_description = inputs["job_description"]
        candidate_name = inputs["candidate_name"]

        # Step 1: Extract skills, experience, tools
        skills_extracted = extraction_chain.invoke({"resume": resume})

        # Step 2: Match against job description
        match_analysis = matching_chain.invoke({
            "skills_extracted": skills_extracted,
            "job_description": job_description
        })

        # Step 3: Score the candidate
        raw_score = scoring_chain.invoke({"match_analysis": match_analysis})

        # Parse and clamp score to valid range
        score = _parse_score(raw_score)

        # Step 4: Generate explanation
        explanation = explanation_chain.invoke({
            "candidate_name": candidate_name,
            "score": score,
            "skills_extracted": skills_extracted,
            "match_analysis": match_analysis
        })

        return {
            "skills": skills_extracted,
            "match": match_analysis,
            "score": score,
            "explanation": explanation
        }

    return RunnableLambda(full_pipeline)


def _parse_score(raw_score: str) -> int:
    """
    Parse the raw LLM score output into a valid integer between 0 and 100.
    Handles edge cases where the model returns extra text.

    Args:
        raw_score: Raw string output from the scoring chain

    Returns:
        Integer score clamped between 0 and 100
    """
    # Extract only digit characters from the response
    digits = "".join(filter(str.isdigit, raw_score.strip()))

    if not digits:
        # Fallback: if no digit found, default to 0
        return 0

    score = int(digits[:3])  # Take at most 3 digits to avoid overflow
    return max(0, min(100, score))
