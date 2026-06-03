""" This is Code which is 
 use to check chatbot output in the cmd """

import os
import re
import json
import torch  
import warnings
from transformers import AutoModelForCausalLM, AutoTokenizer  
from peft import PeftModel  

# V8 Architecture Improvements
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.dynamic_token_manager import DynamicTokenManager

# Suppress annoying warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 1. CONFIGURATION & FINAL PATHS
# ------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Force absolute paths if the relative ones fail
LORA_PATH = os.path.join(PROJECT_ROOT, "model", "lora_adapters_v6")
BASE_MODEL_NAME = os.path.join(PROJECT_ROOT, "model", "seedscan_v8_merged")

# ------------------------------------------------------------------
# 2. PROMPT TEMPLATES & OOS SECURITY
# ------------------------------------------------------------------
SYS_PROMPT = """You are SeedScan Expert, a professional agricultural AI assistant specialized exclusively in apple orchard health and disease diagnosis in Pakistan. You have deep knowledge of these 9 apple conditions: Alternaria Leaf Spot, Apple Scab, Black Rot, Brown Spot, Cedar Apple Rust, Grey Spot, Healthy, Mosaic Virus, and Powdery Mildew. You provide accurate, science-based advice on symptoms, treatments, and prevention. You only answer questions related to apple orchard health. For any unrelated topic, politely decline and redirect to apple orchard queries. Always recommend PPE when suggesting chemical treatments."""

# ------------------------------------------------------------------
# 3. HYBRID CHATBOT ENGINE
# ------------------------------------------------------------------
# POST-PROCESSING FILTER V1
# Jobs: Scientific name removal, Chemical sanitization,
#       Refusal detection, Truncation fixing, Quality gate

def clean_response(response: str, user_input: str) -> str:
    """Run all 5 post-processing jobs on every model response."""
    if not response or not response.strip():
        response = ""
    # Detection flags — set by JOB 0, read by _fallback
    mosaic_detected  = [False]
    healthy_detected = [False]

    # ── JOB 0 — Symptom Safety Net ─────────────────────────────────
    # PART A — Wrong disease name global replacement
    _wrong_names = [
        (r'\bBlack\s+Spot\b',        'Apple Scab'),
        (r'\bBrown\s+Patch\b',       'Cedar Apple Rust'),
        (r'\bBlack\s+Mold\b',        'Black Rot'),
        (r'\bApple\s+Blight\b',      'Apple Scab'),
        (r'\bLeaf\s+Blight\b',       'Alternaria Leaf Spot'),
        (r'\bApple\s+Rust\b',        'Cedar Apple Rust'),
        (r'\bFire\s+Blight\b',       'Apple Scab'),
        (r'\bseedscan\.com\b',       'SeedScan app'),
        (r'\bf\.\s*sp\.',            ''),
        (r'\bactinogenes\b',         ''),
        (r'\(Bt\)',                  ''),
        (r'\binsecticidal\s+soap\b', 'Neem oil'),
    ]
    for _pat, _repl in _wrong_names:
        response = re.sub(_pat, _repl, response, flags=re.IGNORECASE)

    # PART B — Symptom keyword → disease injection
    _uil = user_input.lower()
    def _has(*kws):
        """True if ALL given keywords appear in user_input."""
        return all(k in _uil for k in kws)

    _detected_disease = None

    if (_has("olive green") or _has("velvety") or _has("crusty patch") or
            _has("dark scab") or _has("velvety spot") or _has("green spot on fruit") or
            (_has("leaf drop") and _has("fruit"))):
        _detected_disease = "Apple Scab"
        response = re.sub(r'\bBlack\s+Spot\b', 'Apple Scab', response, flags=re.IGNORECASE)

    elif (_has("target ring") or _has("concentric ring") or _has("circular spot") or
              _has("ring pattern") or (_has("summer") and _has("brown spot")) or
              (_has("heat") and _has("spot"))):
        _detected_disease = "Alternaria Leaf Spot"

    elif (_has("black mummy") or _has("hard rock") or _has("shriveled fruit") or
              _has("frog eye") or _has("purple border") or _has("sunken branch") or
              _has("mummy on ground") or _has("dried fruit") or
              (_has("black") and _has("shriveled"))):
        _detected_disease = "Black Rot"
        response = re.sub(r'\bBlack\s+Spot\b', 'Black Rot', response, flags=re.IGNORECASE)

    elif (_has("brown blotch") or _has("early drop") or _has("august drop") or
              _has("summer leaf fall") or _has("monsoon leaf") or _has("leaf blotch") or
              (_has("brown") and _has("blotch"))):
        _detected_disease = "Brown Spot"

    elif (_has("orange star") or _has("orange spot") or _has("hairy tube") or
              _has("tube growth") or _has("star shaped") or
              (_has("rust") and _has("cedar")) or
              (_has("orange") and _has("bottom of leaf")) or
              (_has("orange") and _has("apple leaf"))):
        _detected_disease = "Cedar Apple Rust"
        response = re.sub(r'\bBrown\s+Patch\b', 'Cedar Apple Rust', response, flags=re.IGNORECASE)

    elif (_has("grey spot") or _has("star crack") or _has("grey ash") or
              _has("grey patch") or (_has("black dot") and _has("grey"))):
        _detected_disease = "Grey Spot"

    elif (_has("yellow puzzle") or _has("map pattern") or _has("map-like") or
              _has("puzzle pattern") or _has("mosaic pattern") or
              _has("yellow green pattern") or (_has("stunted") and _has("yellow"))):
        _detected_disease = "Mosaic Virus"
        mosaic_detected[0] = True

    elif (_has("white powder") or _has("white flour") or _has("white dust") or
              _has("flour-like") or _has("powdery coating") or
              _has("white coating on leaves") or (_has("curling") and _has("white"))):
        _detected_disease = "Powdery Mildew"

    elif (_has("perfectly healthy") or _has("no spots") or _has("looks fine") or
              _has("green and healthy") or _has("no disease") or _has("healthy tree")):
        _detected_disease = "Healthy"
        healthy_detected[0] = True

    # Prepend disease identification line if disease is not already in response
    if _detected_disease and _detected_disease.lower() not in response.lower():
        response = (f"Based on your description, this appears to be "
                    f"{_detected_disease}.\n\n") + response


    # ── Shared fallback builder ─────────────────────────────────────
    def _extract_disease(text: str) -> str:
        # Try structured app-UI format first
        m = re.search(r'Disease:\s*([^.\n]+)', text, re.IGNORECASE)
        if m:
            return m.group(1).strip()
        tl = text.lower()
        if any(k in tl for k in ["white powder", "white dust", "flour", "curling"]):
            return "Powdery Mildew"
        if any(k in tl for k in ["olive green", "velvety", "scab", "crusty"]):
            return "Apple Scab"
        if any(k in tl for k in ["black mummy", "frog eye", "purple border", "canker"]):
            return "Black Rot"
        if any(k in tl for k in ["target ring", "concentric", "summer spot"]):
            return "Alternaria Leaf Spot"
        if any(k in tl for k in ["brown blotch", "august", "early drop", "monsoon"]):
            return "Brown Spot"
        if any(k in tl for k in ["orange star", "hairy tube", "rust", "cedar"]):
            return "Cedar Apple Rust"
        if any(k in tl for k in ["grey spot", "star crack", "grey ash"]):
            return "Grey Spot"
        if any(k in tl for k in ["yellow puzzle", "map pattern", "mosaic", "stunted"]):
            return "Mosaic Virus"
        if any(k in tl for k in ["perfectly healthy", "no spots", "green and firm"]):
            return "Healthy Tree"
        return "the detected apple condition"

    def _fallback(user_input: str) -> str:
        disease = _extract_disease(user_input)

        # Flags from JOB 0 override disease extraction
        if mosaic_detected[0] or "mosaic" in disease.lower():
            return (
                "Apple Mosaic is caused by a virus. There is no chemical "
                "cure. Fungicides and sprays will NOT help this condition.\n\n"
                "Recommended steps:\n"
                "1. If infection is mild, the tree can still produce fruit. "
                "Mark it and monitor closely each season.\n"
                "2. If the tree shows severe stunting and very small fruit, "
                "remove and burn the entire tree to prevent spread to "
                "healthy nearby trees.\n"
                "3. CRITICAL: Sterilize all pruning tools with 10% bleach "
                "solution after touching the infected tree. The virus "
                "spreads through contaminated cutting tools.\n"
                "4. When buying new trees, always request virus-free "
                "certified saplings from a trusted nursery.\n"
                "5. Never graft branches from this tree onto a healthy tree."
            )
            
        # FIX 2 — Healthy Tree Special Fallback (also checks JOB 0 flag)
        if healthy_detected[0] or "healthy" in disease.lower():
            return (
                "Great news! Your apple tree scan shows a Healthy status.\n"
                "No disease treatment is needed at this time.\n\n"
                "To keep your tree healthy:\n"
                "1. Water deeply once a week at the base. Never water leaves "
                "at night as this encourages fungal growth.\n"
                "2. Prune in February to create an open bowl shape that "
                "allows sunlight and airflow into the canopy.\n"
                "3. Apply Nitrogen fertilizer (Urea) in spring and Potassium "
                "fertilizer in summer for strong fruit development.\n"
                "4. Inspect leaves weekly. Catching any disease early is "
                "much easier and cheaper to treat.\n"
                "5. Rake and remove fallen leaves from the ground to prevent "
                "fungal spores from overwintering in the soil.\n\n"
                "Your tree is your best asset. Keep up the good work!"
            )

        return (
            f"Based on the diagnosis of {disease}, here are the recommended "
            f"steps for your apple orchard:\n\n"
            f"1. Isolate affected branches or leaves immediately to prevent "
            f"further spread across the orchard.\n"
            f"2. Apply an appropriate fungicide during early morning hours "
            f"when temperature is cool. Consult your local agricultural "
            f"extension office for the specific product recommended for "
            f"{disease} in your region.\n"
            f"3. Remove and safely dispose of all infected plant material. "
            f"Do not compost infected leaves or fruit.\n"
            f"4. Monitor the tree closely over the next 14 days for any "
            f"signs of improvement or worsening.\n"
            f"5. Always wear PPE including gloves, mask, and eye protection "
            f"when applying any chemical treatment.\n\n"
            f"For persistent or worsening infection, contact your nearest "
            f"agricultural extension office in Pakistan."
        )

    # ── JOB 1 — Scientific name remover ───────────────────────────
    # Explicit known allowed-but-misused names + generic patterns
    known_sci = [
        r'Venturia\s+inaequalis',
        r'Alternaria\s+mali',
        r'Botryosphaeria\s+obtusa',
        r'Marssonina\s+coronaria',
        r'Gymnosporangium\s+juniperi[-\s]virginianae',
        r'Phyllosticta\s+solitaria',
        r'Apple\s+Mosaic\s+Virus',
        r'\bApMV\b',
        r'Podosphaera\s+leucotricha',
        r'Trichoderma\s+spp\.?',
        r'\b[A-Z][a-z]+\s+spp\.?',          # any genus spp.
        r'\b[A-Z][a-z]{2,}\s+[a-z]{3,}\b',  # Genus species (Title+lower)
    ]
    for pat in known_sci:
        response = re.sub(pat, '', response)
    # Clean up orphaned punctuation and extra spaces
    response = re.sub(r'\(\s*\)', '', response)
    response = re.sub(r' {2,}', ' ', response)
    response = re.sub(r' ([,.:;])', r'\1', response)

    # ── JOB 2 — Chemical sanitizer ────────────────────────────────
    chem_replacements = [
        (r'Copper\s+Sulf(?:ate|ite)', 'Copper hydroxide'),
        (r'Copper\s+Sulphate',         'Copper hydroxide'),
        (r'Copper\s+Chloride',         'Copper hydroxide'),
        (r'Copper\s+Oxychloride',      'Copper hydroxide'),
        (r'Copper\s+Acetate',          'Copper hydroxide'),
        (r'garlic\s+or\s+onion\s+extracts?', 'Neem oil'),
        (r'garlic\s+extract',          'Neem oil'),
        (r'onion\s+extract',           'Neem oil'),
        (r'garlic\s+spray',            'Neem oil spray'),
        (r'hydrogen\s+peroxide',       'Potassium bicarbonate'),
        (r'bleach\s+spray',            'Bordeaux mixture'),
        (r'\bdish\s+soap\b',           ''),
    ]
    for pat, repl in chem_replacements:
        response = re.sub(pat, repl, response, flags=re.IGNORECASE)

    # Remove entire sentences containing banned terms
    banned_sentence_terms = [
        'trichoderma', 'biological controls like',
        'beneficial microorganisms', 'laundry powder',
    ]
    # Split by sentence-ending punctuation, filter, rejoin
    sentences = re.split(r'(?<=[.!?])\s+', response)
    filtered = []
    for s in sentences:
        sl = s.lower()
        if not any(b in sl for b in banned_sentence_terms):
            # Also strip "crop rotation" sentence
            if 'crop rotation' not in sl:
                filtered.append(str(s))  # type: ignore[arg-type]
    response = ' '.join(filtered).strip()
    response = re.sub(r' {2,}', ' ', response)

    # ── JOB 3 — Refusal detector & replacer ───────────────────────
    REFUSAL_PHRASES = [
        "i don't have access to information about diseases like",
        "i don't have access to information about",
        "not directly related to apple trees",
        "i cannot provide information about",
        "outside my area of expertise",
        "i would strongly recommend consulting",
        "consult with a qualified agronomist",
        "i am unable to provide",
        "i'm unable to provide",
    ]
    resp_lower = response.lower()
    if any(p in resp_lower for p in REFUSAL_PHRASES):
        response = _fallback(user_input)

    # ── JOB 4 — Truncation fixer ──────────────────────────────────
    stripped = response.rstrip()
    if stripped:
        last_char = stripped[-1]
        if last_char not in '.!?':
            last_period = stripped.rfind('.')
            if last_period != -1:
                end: int = int(last_period) + 1
                response = stripped[:end]
            else:
                response = stripped + ". Please consult your local agricultural extension office for further guidance."

    # ── JOB 5 — Response quality gate ────────────────────────────
    # FIX 3 — OOS Protection: Don't quality-gate a valid rejection
    oos_rejection_keywords = [
        "sorry", "cannot", "only apple", "outside", "expertise",
        "specialize", "scope", "not able to help",
        "only help with apple", "apple orchard health",
        "not related to apple", "only assist with apple",
    ]
    if any(w in response.lower() for w in oos_rejection_keywords):
        return response.strip()

    USEFUL_WORDS = [
        "treat", "apply", "spray", "remove", "prune", "monitor",
        "fungicide", "organic", "prevent", "healthy", "sorry",
        "cannot", "only", "welcome", "help", "seedscan",
        "disease", "infection", "isolate", "orchard",
    ]
    word_count = len(response.split())
    resp_lower2 = response.lower()
    has_useful = any(w in resp_lower2 for w in USEFUL_WORDS)

    if word_count < 30 or not has_useful:
        response = _fallback(user_input)

    return response.strip()


class SeedScanV7Chatbot:
    def __init__(self):
        from typing import Any
        print("\n" + "="*60)
        print("  SeedScan V7 — Inference Engine")
        print("="*60)
        self.conversation_history: list[tuple[str, str]] = []
        self.tokenizer: Any = None
        self.model: Any = None
        self.token_manager = DynamicTokenManager()
        self._load_model()

    def _load_model(self):
        print("Loading SeedScan V8 Merged model ...")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Determine device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  Device: {device}")

        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            torch_dtype=torch.float32,
            device_map=device, # Fixed: Forced stable device instead of 'auto' offloading
            trust_remote_code=True
        )
        
        if os.path.exists(LORA_PATH):
            print("  Attaching LoRA adapters ...")
            self.model = PeftModel.from_pretrained(base_model, LORA_PATH)
            print("  LoRA adapters merged successfully.")
        else:
            print("  WARNING: Adapters not found at:", LORA_PATH)
            self.model = base_model
            
        self.model.eval()
        print("\nModel loaded. Ready for inference.\n")

    def get_response(self, user_input: str) -> str:
        # STEP 1 — Classify and get dynamic parameters (V8)
        params = self.token_manager.get_params(user_input)
        
        # STEP 2 — Build prompt (ChatML format)
        prompt = f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
        for u, b in list(self.conversation_history)[-2:]:  # type: ignore[index]
            prompt += f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{b}<|im_end|>\n"
        prompt += f"<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"

        # STEP 3 — Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        # STEP 4 — Generate with Dynamic Parameters
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=params["max_tokens"],
                do_sample=(params["temperature"] > 0),
                temperature=params["temperature"] if params["temperature"] > 0 else None,
                top_k=params["top_k"] if params["temperature"] > 0 else None,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.pad_token_id
            )
            
        # STEP 5 — Decode and extract only assistant response
        full_text = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        assistant_part = full_text.split("<|im_start|>assistant\n")[-1].split("<|im_end|>")[0].strip()
        
        # STEP 6 — Post-processing filter
        cleaned = clean_response(assistant_part, user_input)
        self.conversation_history.append((user_input, cleaned))
        return cleaned

if __name__ == "__main__":
    bot = SeedScanV7Chatbot()
    while True:
        u_input = input("\nYou: ").strip()
        if u_input.lower() in ["exit", "quit"]: break
        print(f"\nSeedScan Expert: {bot.get_response(u_input)}")