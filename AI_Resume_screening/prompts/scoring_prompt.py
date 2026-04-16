"""
Prompt template for Step 3: Scoring
Assigns a numeric fit score (0-100) based on match analysis.
"""

from langchain.prompts import PromptTemplate

SCORING_TEMPLATE = """You are a hiring evaluator. Based on the match analysis below, assign a numeric fit score.

Scoring criteria:
- 80-100: Strong candidate - meets most or all requirements
- 50-79 : Average candidate - meets some requirements, has gaps
- 0-49  : Weak candidate - significant skill or experience gaps

Rules:
- Output ONLY a single integer between 0 and 100.
- Do NOT include any explanation, text, or punctuation.
- Base the score solely on the match analysis provided.

Match Analysis:
{match_analysis}

Score (integer only):"""

scoring_prompt = PromptTemplate(
    input_variables=["match_analysis"],
    template=SCORING_TEMPLATE
)
