
import os
import json
import re
import time
from statistics import mean

from google import genai
from dotenv import load_dotenv

load_dotenv()


# ----------------------------------------
# GEMINI EVALUATOR SETUP
# ----------------------------------------

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
