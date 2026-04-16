"""
Prompt template for Step 4: Explanation
Provides human-readable reasoning for the assigned score.
"""

from langchain.prompts import PromptTemplate

EXPLANATION_TEMPLATE = """You are a recruiter writing a screening summary for a hiring manager.

Based on the information below, write a clear, factual explanation of why this candidate received the given score.

Rules:
- Mention specific matched and missing skills by name.
- Do NOT fabricate skills or experience not present in the profile.
- Keep the explanation between 3 and 5 sentences.
- Be professional and neutral in tone.

Candidate Name  : {candidate_name}
Score Assigned  : {score}
Skills Extracted: {skills_extracted}
Match Analysis  : {match_analysis}

Explanation:"""

explanation_prompt = PromptTemplate(
    input_variables=["candidate_name", "score", "skills_extracted", "match_analysis"],
    template=EXPLANATION_TEMPLATE
)
