"""
Prompt template for Step 2: Matching Logic
Compares extracted resume data against job description requirements.
"""

from langchain.prompts import PromptTemplate

MATCHING_TEMPLATE = """You are a technical recruiter. Compare the candidate's extracted profile against the job description.

Rules:
- Only reference skills and experience already extracted in the profile below.
- Do NOT assume or add any skills not listed.
- Be objective and specific.

Candidate Profile:
{skills_extracted}

Job Description:
{job_description}

Respond in the following format exactly:

MATCHED_SKILLS: <comma-separated skills present in both profile and job description>
MISSING_SKILLS: <comma-separated skills required by JD but absent from profile>
EXPERIENCE_MATCH: <Yes / Partial / No - with one line reason>
OVERALL_FIT: <Strong / Moderate / Weak - with one line reason>
"""

matching_prompt = PromptTemplate(
    input_variables=["skills_extracted", "job_description"],
    template=MATCHING_TEMPLATE
)
