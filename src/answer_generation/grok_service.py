import os

from groq import Groq

from config.base_config import get_config


class LLM:
    def __init__(self, timeout = 20):
        cfg = get_config()
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=timeout)