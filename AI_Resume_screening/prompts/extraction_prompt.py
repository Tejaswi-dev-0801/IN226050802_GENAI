"""
Prompt template for Step 1: Skill Extraction
Extracts skills, experience, and tools from a resume.
"""

from langchain.prompts import PromptTemplate

SKILL_EXTRACTION_TEMPLATE = """You are a precise resume parser. Your task is to extract structured information from the resume below.

Rules:
- Extract ONLY information explicitly stated in the resume.
- Do NOT infer, assume, or add skills not present in the text.
- Do NOT hallucinate experience or qualifications.
- If a field has no data, write "None mentioned".

Resume:
{resume}

Respond in the following format exactly:

SKILLS: <comma-separated list of technical and soft skills found>
EXPERIENCE: <years of experience and domains mentioned, or "None mentioned">
TOOLS: <comma-separated list of tools, frameworks, libraries, platforms found>
"""

skill_extraction_prompt = PromptTemplate(
    input_variables=["resume"],
    template=SKILL_EXTRACTION_TEMPLATE
)
