
from google import genai
import re
import ast

def llm_output(sentence):
    client = genai.Client(api_key="AIzaSyDIoHVfEQ_3JdW7ARYdUvLWQ21pdhKg3RA")
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents= f"""
        Assign a category to the sentence "Toxic" or "Non-Toxic" to the {sentence}. If the the sentence is "toxic", tell me the which kind of toxicity suits the {sentence} the most out of the following: Identity Attack, Insult or Obscene. answer should be in dictionary format""",
    )
    try:
        match = re.search(r"\{.*?\}", response.text, re.DOTALL)
        if match:
            dict_str = match.group(0)
            response = ast.literal_eval(dict_str) 
    except:
        response = None
    return response
