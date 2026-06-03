import re

class DynamicTokenManager:
    """
    Classifies user queries and recommends optimal inference parameters.
    Optimized for SeedScan V8 (English + Urdu greetings).
    """

    def __init__(self):
        # Category Definitions
        self.categories = {
            "GREETING": {
                "keywords": [
                    "hello", "hi", "hey", "good morning", "asalam", "salam", 
                    "assalamu alaikum", "bhai", "yaar", "madad", "help", 
                    "who are you", "what is your name", "seedscan"
                ],
                "max_tokens": 80,
                "temperature": 0.7,
                "top_k": 50
            },
            "DIAGNOSIS_REPORT": {
                "keywords": [
                    "disease diagnosis report", "disease:", "severity:", "confidence:",
                    "scan result", "yolo scan"
                ],
                "max_tokens": 450,
                "temperature": 0.0,
                "top_k": 1
            },
            "TECHNICAL_ACADEMIC": {
                "keywords": [
                    "latin", "scientific", "pathogen", "lifecycle", "mechanism",
                    "epidemiology", "fungus", "virus", "bacteria", "erwinia", 
                    "venturia", "botryosphaeria"
                ],
                "max_tokens": 350,
                "temperature": 0.0,
                "top_k": 1
            },
            "OUT_OF_SCOPE": {
                "keywords": [
                    "mango", "tomato", "wheat", "rice", "biryani", "recipe",
                    "cricket", "politics", "phone", "repair", "money", "construct"
                ],
                "max_tokens": 80,
                "temperature": 0.0,
                "top_k": 1
            }
        }

        # Default fallback (Standard Treatment/Symptom Query)
        self.default_params = {
            "category": "GENERAL_DISEASE_QUERY",
            "max_tokens": 300,
            "temperature": 0.0,
            "top_k": 1
        }

    def get_params(self, query: str) -> dict:
        """
        Analyzes query and returns parameter dictionary.
        """
        query_lower = query.lower().strip()

        # 1. Check for structured reports first (High Priority)
        if "disease diagnosis report" in query_lower or "disease:" in query_lower:
            return {**self.categories["DIAGNOSIS_REPORT"], "category": "DIAGNOSIS_REPORT"}

        # 2. Check for technical queries
        if any(kw in query_lower for kw in self.categories["TECHNICAL_ACADEMIC"]["keywords"]):
            return {**self.categories["TECHNICAL_ACADEMIC"], "category": "TECHNICAL_ACADEMIC"}

        # 3. Check for OOS (Low Priority but specific)
        if any(kw in query_lower for kw in self.categories["OUT_OF_SCOPE"]["keywords"]):
            return {**self.categories["OUT_OF_SCOPE"], "category": "OUT_OF_SCOPE"}

        # 4. Check for Greetings (Short queries or specific keywords)
        is_greeting = any(kw in query_lower for kw in self.categories["GREETING"]["keywords"])
        is_short = len(query_lower.split()) <= 4
        
        if is_greeting or is_short:
             return {**self.categories["GREETING"], "category": "GREETING"}

        return self.default_params

if __name__ == "__main__":
    # Quick Test
    dtm = DynamicTokenManager()
    tests = [
        "Assalamu Alaikum Bhai",
        "Disease Diagnosis Report. Disease: Apple Scab. Severity: Low.",
        "What is the latin name for Black Rot?",
        "How do I cook a biryani?",
        "How to treat symptoms of fungus on my apple leaves?"
    ]
    
    for t in tests:
        p = dtm.get_params(t)
        print(f"Query: {t[:40]}... \n-> Category: {p['category']} | Tokens: {p['max_tokens']}\n")
