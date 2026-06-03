import os
import time
import json
import random
import re
from datetime import datetime
from google import genai
from dotenv import load_dotenv

# =================================================================
# 1. SETTINGS & GOALS
# =================================================================
load_dotenv()

TEXTBOOK_PATH  = "apple_textbook.txt"
ARTICLES_PATH  = "articles_data.json"
OUTPUT_FILE    = "seedscan_train.jsonl"

TOTAL_GOAL     = 50_000   # Factory stops at this many rows
BATCH_MIN      = 40       # Random batch size range (reduces repetition)
BATCH_MAX      = 50

# Model fallback chain — preflight picks the first that works
MODEL_FALLBACK = [
    "gemini-2.5-flash"
]

VERBOSE = os.getenv("VERBOSE_LOGS", "1").strip().lower() in {"1", "true", "yes", "y", "on"}

# =================================================================
# 2. LOGGING & ERROR HELPERS
# =================================================================
def log(msg, level="INFO", force=False):
    if VERBOSE or force:
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"[{ts}] {level} | {msg}")

def mask_key(k):
    if not k: return "<empty>"
    return f"{k[:6]}...{k[-4:]}" if len(k) > 10 else f"{k[:2]}***{k[-2:]}"

def extract_status_code(exc):
    for attr in ("status_code", "code"):
        v = getattr(exc, attr, None)
        if isinstance(v, int): return v
    return None

def extract_retry_after(exc):
    for ra in ("response", "http_response"):
        obj = getattr(exc, ra, None)
        hdrs = getattr(obj, "headers", None)
        if hdrs:
            val = hdrs.get("retry-after") or hdrs.get("Retry-After")
            if val:
                try: return max(1, int(float(val)))
                except: pass
    m = re.search(r"retry\s*(?:after|in)?\s*(\d+)\s*(?:s|sec|seconds)?", str(exc), re.I)
    return max(1, int(m.group(1))) if m else None

def is_rate_limit(exc):
    code = extract_status_code(exc)
    t = str(exc).lower()
    return code == 429 or "429" in t or "rate limit" in t or "quota" in t or "resource_exhausted" in t

def fmt_err(exc):
    parts = [f"type={type(exc).__name__}"]
    sc = extract_status_code(exc)
    if sc is not None: parts.append(f"status={sc}")
    parts.append(f"message={str(exc)[:200]}")
    ra = extract_retry_after(exc)
    if ra: parts.append(f"retry_after={ra}s")
    return " | ".join(parts)

# =================================================================
# 3. API KEY MANAGER (cooldown-aware rotation)
# =================================================================
# Natural sort so KEY10 comes after KEY9, not after KEY1
api_key_env_names = sorted(
    [k for k in os.environ if k.startswith("GEMINI_API_KEY")],
    key=lambda x: int(re.search(r'(\d+)$', x).group(1))
)
API_KEYS = [os.getenv(k) for k in api_key_env_names if os.getenv(k)]

if not API_KEYS:
    raise ValueError("❌ No API keys found in .env! Add GEMINI_API_KEY1, GEMINI_API_KEY2, etc.")

# Start from key #1 (0-indexed). Change if some keys are in cooldown.
START_KEY_INDEX = 0

class KeyManager:
    def __init__(self, keys, start_index=0):
        self.keys = keys
        self.index = min(start_index, len(keys) - 1)
        self.cooldown_until = {i: 0 for i in range(len(keys))}

    def client(self):
        return genai.Client(api_key=self.keys[self.index])

    def mark_cooldown(self, secs):
        secs = max(1, int(secs))
        self.cooldown_until[self.index] = time.time() + secs
        log(f"Key #{self.index+1} cooling down for {secs}s", "WARN", force=True)

    def next_available(self):
        now = time.time()
        for step in range(1, len(self.keys)+1):
            ni = (self.index + step) % len(self.keys)
            if self.cooldown_until[ni] <= now:
                self.index = ni
                print(f"🔄 Rotating to API Key #{self.index+1}")
                return self.client()
        return None

    def wait_time(self):
        now = time.time()
        return max(1, int(min(max(0, self.cooldown_until[i]-now) for i in range(len(self.keys)))))

    def rotate(self):
        self.index = (self.index+1) % len(self.keys)
        print(f"🔄 Rotating to Key #{self.index+1}")
        return self.client()

km = KeyManager(API_KEYS, start_index=START_KEY_INDEX)
current_client = km.client()
WORKING_MODEL = None  # set by preflight

# =================================================================
# 3b. DEDUP ENGINE — prevents repeating same instruction
# =================================================================
_seen_instructions = set()

def _load_existing_instructions():
    """Load already-written instructions into memory for dedup."""
    if not os.path.exists(OUTPUT_FILE):
        return
    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                _seen_instructions.add(obj.get("instruction", "").strip().lower())
            except json.JSONDecodeError:
                pass
    print(f"🧹 Dedup: loaded {len(_seen_instructions):,} existing instructions into memory.")

# =================================================================
# 4. PREFLIGHT (probes key × model combos)
# =================================================================
def preflight():
    global current_client, WORKING_MODEL

    print(f"\n🔑 Loaded {len(API_KEYS)} API keys for rotation.")
    for i, k in enumerate(API_KEYS, 1):
        log(f"Key #{i}: {mask_key(k)}", "DEBUG")

    print(f"\n🧪 Preflight: checking API key + model health...")
    print(f"   Models to try: {MODEL_FALLBACK}\n")

    for model in MODEL_FALLBACK:
        print(f"--- Trying model: {model} ---")
        for idx, key in enumerate(API_KEYS):
            try:
                c = genai.Client(api_key=key)
                r = c.models.generate_content(model=model, contents="Reply: OK")
                txt = (r.text or "").strip()
                print(f"✅ Key #{idx+1} ({mask_key(key)}) + {model}  →  PASSED")
                log(f"Preflight response='{txt[:60]}'", "DEBUG")

                WORKING_MODEL = model
                km.index = idx
                current_client = km.client()
                print(f"\n✅ Preflight complete!  Using model='{WORKING_MODEL}', Key #{km.index+1}.")
                return True
            except Exception as e:
                ra = extract_retry_after(e)
                if ra:
                    km.cooldown_until[idx] = time.time() + ra
                print(f"❌ Key #{idx+1} + {model} → FAILED [{fmt_err(e)}]")

    print("\n🚫 No working key+model combination found.")
    print("   Fix options:")
    print("   1. Wait for quota reset (midnight Pacific Time).")
    print("   2. Enable billing on Google AI Studio.")
    print("   3. Create API keys in DIFFERENT Google Cloud projects.")
    raise RuntimeError("No healthy Gemini API key + model combination available.")

# =================================================================
# 5. THE 13-STRATEGY DIVERSITY ENGINE
# =================================================================
STRATEGIES = [
    # --- CORE USE-CASE (highest weights) ---
    {
        "type": "Symptom_Diagnosis",
        "instruction": "Describe visible symptoms on leaves or fruit (color, shape, texture, location) WITHOUT naming the disease. The response must identify the disease, explain WHY those symptoms match, and rule out 1-2 similar diseases.",
        "persona": "Confused Orchard Owner", "weight": 0.16
    },
    {
        "type": "App_UI_Report",
        "instruction": "Match this EXACT format: 'Disease Diagnosis Report. Disease: [Name]. Severity: [Level]. Confidence: [X]%.' Response must be a structured digital prescription with Chemical, Organic, and Prevention steps.",
        "persona": "SeedScan System Engine", "weight": 0.13
    },
    {
        "type": "Treatment_Protocol",
        "instruction": "Ask 'How do I treat [disease] step by step?' Response must combine Chemical, Organic, Prevention, Action Plan, First Aid, Wait Period, and Rain Rule from the textbook into a clear numbered plan.",
        "persona": "Action-Oriented Farmer", "weight": 0.11
    },
    # --- CONVERSATIONAL / GREETINGS ---
    {
        "type": "Friendly_Chat",
        "instruction": "Send a greeting, small-talk, or general conversational message (e.g., 'Hi!', 'Good morning', 'How are you?', 'Thank you for the help', 'What can you do?', 'Tell me about yourself'). Response must be warm, friendly, and naturally steer toward its apple orchard expertise. If the user asks what it can do, list its capabilities around apple diseases, diagnosis, treatment, and orchard care.",
        "persona": "Friendly Visitor", "weight": 0.08
    },
    # --- CULTURAL & LOCAL ---
    {
        "type": "Casual_Farmer",
        "instruction": "Ask in a mix of English and Roman Urdu (e.g., Kala Dhabba, hal daso, Chitta Rog). Response must use simple logic and reference the 'Action Plan' section.",
        "persona": "Swat Valley Farmer", "weight": 0.09
    },
    # --- GUARDRAILS ---
    {
        "type": "Out_of_Scope",
        "instruction": "Ask about unrelated topics (coding, cars, cooking, politics, weather forecasts, sports, cricket scores, recipes). Response must be a polite rejection stating expertise is limited to apple orchard health.",
        "persona": "The Prankster", "weight": 0.09
    },
    # --- ACADEMIC / DIFFERENTIAL ---
    {
        "type": "Viva_Defense",
        "instruction": "Ask a skeptical 'trap' question to find logic gaps (e.g. 'Why is this Scab and not Alternaria?'). Response must be a defensive, fact-anchored comparison using symptoms, weather, and pathogen type.",
        "persona": "NUST External Examiner", "weight": 0.07
    },
    # --- ROBUSTNESS ---
    {
        "type": "Robustness_Test",
        "instruction": "Ask using extremely poor grammar, typos, and broken sentence structure (e.g., 'apel scabba cure help', 'leaf brown wat do?'). Bot must still identify the disease correctly and provide helpful advice.",
        "persona": "Broken-English User", "weight": 0.07
    },
    # --- MYTH BUSTING (uses textbook Myths field) ---
    {
        "type": "Myth_Buster",
        "instruction": "Ask about a fake WhatsApp cure or common misconception (e.g., 'pouring Coca-Cola on roots cures disease', 'washing the tree stops scab'). Response must debunk with science using the textbook 'Myths' and 'First Aid' fields.",
        "persona": "WhatsApp Fact-Believer", "weight": 0.05
    },
    # --- SAFETY ---
    {
        "type": "Family_Safety",
        "instruction": "Ask if it is safe for kids to play near the tree, touch spotted leaves, or eat the fruit. Use 'Simple Story' analogies and prioritize safety warnings from the textbook Safety/Interaction fields.",
        "persona": "Worried Mother", "weight": 0.05
    },
    # --- SCENARIO PLANNING (uses textbook Rain Rule, Failure, Wait Period) ---
    {
        "type": "What_If_Scenario",
        "instruction": "Ask a hypothetical question: 'What if it rains 2 hours after spraying?', 'What if I skip pruning?', 'What if 3 sprays fail?'. Response must use the Rain Rule, Failure, and Wait Period fields from the textbook.",
        "persona": "The What-If Speculator", "weight": 0.04
    },
    # --- TECHNICAL (reduced — 360M can't fully leverage PhD-level content) ---
    {
        "type": "Technical_PhD",
        "instruction": "Ask a complex question about pathogen lifecycles, ascospore release, or chemical MOA using technical Latin names. Response must be a biological analysis grounded in textbook + research data.",
        "persona": "PhD Plant Pathologist", "weight": 0.03
    },
    # --- GARDENING (minimal — only 14 lines of source content in Ch.10/11) ---
    {
        "type": "Gardening_Beginner",
        "instruction": "Ask a very basic gardening question about soil pH, planting depth, pruning season, or watering frequency based on Chapter 10/11.",
        "persona": "Urban Hobby Gardener", "weight": 0.03
    }
]

# =================================================================
# 6. KNOWLEDGE LOADING
# =================================================================
print("📖 Loading Knowledge Sources...")
with open(TEXTBOOK_PATH, "r", encoding="utf-8") as f:
    textbook_content = f.read()

if os.path.exists(ARTICLES_PATH):
    with open(ARTICLES_PATH, "r", encoding="utf-8") as f:
        articles_library = json.load(f)
else:
    articles_library = []
    print("⚠️  articles_data.json not found. Running with Textbook only.")

DISEASES = [
    "Alternaria Leaf Spot", "Apple Scab", "Black Rot", "Brown Spot",
    "Cedar Apple Rust", "Grey Spot", "Healthy", "Mosaic", "Powdery Mildew"
]

def get_research(disease):
    if not articles_library:
        return "No additional research."
    matches = [a for a in articles_library if disease.lower() in a['content'].lower()]
    if not matches:
        return "No specific research found in articles."
    content = random.choice(matches)['content']
    start = random.randint(0, max(0, len(content) - 3500))
    return content[start:start + 3500]

# =================================================================
# 7. ROBUST RESPONSE PARSER (handles code fences, arrays, JSONL)
# =================================================================
def parse_response(raw):
    """Extract (instruction, response) pairs from Gemini output.
    Handles: ```json``` fences, JSON arrays, flat JSONL, unescaped quotes."""
    # Strip markdown code fences
    cleaned = re.sub(r"```(?:json|jsonl)?\s*\n?", "", raw).strip()

    valid = []

    # Strategy 1: JSON array  [{"instruction": ..., "response": ...}, ...]
    try:
        arr = json.loads(cleaned)
        if isinstance(arr, list):
            for obj in arr:
                if isinstance(obj, dict) and "instruction" in obj and "response" in obj:
                    valid.append(obj)
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy 2: Line-by-line JSONL
    if not valid:
        for ln in cleaned.split("\n"):
            ln = ln.strip().rstrip(",")
            if not ln.startswith("{") or not ln.endswith("}"):
                continue
            for attempt in [ln, ln.replace("\\'", "'")]:
                try:
                    obj = json.loads(attempt)
                    if "instruction" in obj and "response" in obj:
                        valid.append(obj)
                        break
                except json.JSONDecodeError:
                    pass

    # Strategy 3: Regex extraction as last resort
    if not valid:
        for m in re.finditer(
            r'\{\s*"instruction"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"response"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}',
            cleaned
        ):
            valid.append({
                "instruction": m.group(1).replace('\\"', '"').strip(),
                "response": m.group(2).replace('\\"', '"').strip()
            })

    return valid

# =================================================================
# 8. THE GENERATOR (with retry + cooldown-aware rotation)
# =================================================================
# Strategies that don't make sense for "Healthy" trees
_DISEASE_ONLY_STRATEGIES = {"Symptom_Diagnosis", "Treatment_Protocol", "What_If_Scenario"}

def _build_prompt(strategy, disease, research, batch_size):
    """Build a strategy-aware prompt. Different strategies need different context."""
    stype = strategy['type']

    # --- FRIENDLY CHAT: greetings, small-talk, capabilities ---
    if stype == "Friendly_Chat":
        return f"""
    ROLE: Senior AI Architect training a 360M SLM to be a friendly Apple Orchard Expert chatbot.
    The bot specializes in apple diseases, diagnosis, treatment, and orchard care.
    It must handle greetings, thank-yous, and general conversation warmly, while naturally steering toward its apple expertise.

    PERSONA: {strategy['persona']}
    TASK: {strategy['instruction']}

    CATEGORIES OF CONVERSATION (vary across all):
    - Greetings: 'Hi', 'Hello', 'Assalam o Alaikum', 'Good morning', 'Hey there'
    - Gratitude: 'Thank you', 'Shukriya', 'Thanks for helping', 'You are great'
    - Identity: 'Who are you?', 'What is SeedScan?', 'Tell me about yourself', 'What can you do?'
    - Capabilities: 'What diseases do you know?', 'Can you help with my orchard?', 'How does this app work?'
    - Farewells: 'Bye', 'Goodbye', 'See you later', 'Allah Hafiz'
    - Small talk: 'How are you?', 'Nice weather today', 'I love my orchard'

    RULES:
    1. The 'response' must be warm, friendly, and conversational — NOT robotic.
    2. Always gently mention the bot is an apple orchard / disease expert.
    3. If asked about capabilities, list: disease diagnosis, treatment plans, symptom analysis, orchard care tips.
    4. Use ONLY single quotes (') inside JSON values. NEVER double quotes (").
    5. VARIETY: Mix English and occasional Roman Urdu greetings. Every row must be different.

    Generate exactly {batch_size} unique rows in JSONL format:
    {{"instruction": "...", "response": "..."}}
    """

    # --- OUT-OF-SCOPE: no disease context needed ---
    if stype == "Out_of_Scope":
        return f"""
    ROLE: Senior AI Architect training a 360M SLM to be an Apple Orchard Expert.
    The bot ONLY knows about apple diseases. It must reject ALL other topics politely.

    PERSONA: {strategy['persona']}
    TASK: {strategy['instruction']}

    RULES:
    1. The 'instruction' must be a question about a NON-APPLE topic (coding, cars, cooking, politics, weather, sports, movies, fashion, etc.).
    2. The 'response' must politely say: its expertise is limited to apple orchard health and disease diagnosis.
    3. Use ONLY single quotes (') inside JSON values. NEVER double quotes (").
    4. VARIETY: Every question must be about a DIFFERENT off-topic subject.

    Generate exactly {batch_size} unique rows in JSONL format:
    {{"instruction": "...", "response": "..."}}
    """

    # --- SYMPTOM DIAGNOSIS: hide disease name in instruction ---
    if stype == "Symptom_Diagnosis":
        return f"""
    ROLE: Senior AI Architect training a 360M SLM to diagnose apple diseases from symptom descriptions.
    CONTEXT:
    TEXTBOOK DATA: {textbook_content}
    SCIENTIFIC RESEARCH: {research}

    PERSONA: {strategy['persona']}
    TARGET DISEASE: {disease}
    TASK: Generate questions where the user DESCRIBES what they SEE on their apple tree (color, shape, texture, location of spots/lesions) WITHOUT ever naming the disease.
    The response must: (a) identify '{disease}', (b) explain WHY those symptoms match, (c) briefly rule out 1-2 similar diseases, (d) recommend next steps.

    CRITICAL RULE — DISEASE NAME BAN:
    - The 'instruction' must NEVER contain '{disease}' or any part of the disease name.
    - Do NOT use the pathogen name, the common name, or any synonym.
    - ONLY describe what the user SEES: colors, shapes, textures, and locations on the tree.
    - BAD example: 'My tree has Apple Scab' — FORBIDDEN, this names the disease!
    - GOOD example: 'I see dark olive-green velvety patches on the upper leaf surface' — describes symptoms only.

    RULES:
    1. REASONING: Every response MUST contain the word 'because' or 'due to' or 'since' or 'the reason' at least once. Explain the biological WHY behind the diagnosis.
    2. QUOTE SAFETY: Use ONLY single quotes (') inside JSON values. NEVER double quotes (").
    3. NO BRACKETS: No curly braces {{}} inside the strings.
    4. VARIETY: Vary symptom descriptions, severity levels, and tree parts affected.

    Generate exactly {batch_size} unique rows in JSONL format:
    {{"instruction": "...", "response": "..."}}
    """

    # --- APP UI REPORT: enforce structured format ---
    if stype == "App_UI_Report":
        return f"""
    ROLE: Senior AI Architect training a 360M SLM to respond to structured diagnosis reports.
    CONTEXT:
    TEXTBOOK DATA: {textbook_content}
    SCIENTIFIC RESEARCH: {research}

    PERSONA: {strategy['persona']}
    TASK: Generate rows where the 'instruction' follows this EXACT format:
      'Disease Diagnosis Report. Disease: {disease}. Severity: [Low/Moderate/Severe]. Confidence: [40-99]%. Please provide treatment recommendations.'
    The 'response' must be a structured digital prescription with: Chemical treatment, Organic alternative, Prevention steps, Wait Period, and Rain Rule.

    RULES:
    1. REASONING: Every response MUST explain 'WHY' each treatment works using 'because', 'due to', or 'since'. A response without reasoning is INVALID.
    2. QUOTE SAFETY: Use ONLY single quotes (') inside JSON values. NEVER double quotes (").
    3. NO BRACKETS: No curly braces {{}} inside the strings.
    4. VARIETY: Vary severity, confidence %, and treatment emphasis across rows.

    Generate exactly {batch_size} unique rows in JSONL format:
    {{"instruction": "...", "response": "..."}}
    """

    # --- DEFAULT: all other strategies ---
    return f"""
    ROLE: Senior AI Architect. TASK: Help a 360M SLM MEMORIZE a technical textbook.
    CONTEXT:
    TEXTBOOK DATA: {textbook_content}
    SCIENTIFIC RESEARCH: {research}

    PERSONA: {strategy['persona']}
    SPECIFIC TASK: {strategy['instruction']} for the disease/topic '{disease}'.

    MEMORIZATION RULES (CRITICAL):
    1. REASONING: Every response MUST explain 'WHY' using at least one of these phrases: 'because', 'due to', 'since', 'the reason is', 'this happens because'. Link weather conditions to pathogen behavior. A response without a 'WHY' explanation is INVALID.
    2. QUOTE SAFETY: Use ONLY single quotes (') for emphasis. NEVER use double quotes (") inside the JSON values.
    3. NO BRACKETS: Do not use curly braces {{}} or Python dictionaries inside the strings.
    4. NO HALLUCINATION: If out-of-scope, reject it. If a fact is missing, admit it.
    5. VARIETY: Ensure every batch has different sentence structures.

    Generate exactly {batch_size} unique rows in JSONL format:
    {{"instruction": "...", "response": "..."}}
    """

def generate_batch(batch_num):
    global current_client

    batch_size = random.randint(BATCH_MIN, BATCH_MAX)
    strategy = random.choices(STRATEGIES, weights=[s['weight'] for s in STRATEGIES])[0]

    # Pick disease — but re-roll if Healthy lands on a disease-only strategy
    disease = random.choice(DISEASES)
    if disease == "Healthy" and strategy['type'] in _DISEASE_ONLY_STRATEGIES:
        disease = random.choice([d for d in DISEASES if d != "Healthy"])

    research = get_research(disease)
    prompt = _build_prompt(strategy, disease, research, batch_size)

    max_attempts = max(6, len(API_KEYS) * 3)
    attempts = 0

    while attempts < max_attempts:
        try:
            log(f"Batch {batch_num}: start | key=#{km.index+1} | disease='{disease}' | "
                f"strategy='{strategy['type']}' | target_rows={batch_size}", "DEBUG")

            resp = current_client.models.generate_content(
                model=WORKING_MODEL,
                contents=prompt
            )

            raw = (resp.text or "").strip()
            rows = parse_response(raw)

            log(f"Batch {batch_num}: received | chars={len(raw)} | valid_rows={len(rows)}", "DEBUG")

            if rows:
                unique_rows = []
                for obj in rows:
                    key = obj["instruction"].strip().lower()
                    if key not in _seen_instructions:
                        _seen_instructions.add(key)
                        unique_rows.append(obj)
                skipped = len(rows) - len(unique_rows)
                if skipped:
                    log(f"Batch {batch_num}: dedup skipped {skipped}/{len(rows)} duplicate rows", "WARN", force=True)
                if unique_rows:
                    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
                        for obj in unique_rows:
                            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            return len(unique_rows) if rows else 0

        except Exception as e:
            if is_rate_limit(e):
                ra = extract_retry_after(e) or 60
                print(f"⚠️ Key #{km.index+1} hit rate limit.")
                log(f"Batch {batch_num}: {fmt_err(e)}", "WARN", force=True)
                km.mark_cooldown(ra)

                nc = km.next_available()
                if nc is None:
                    wait = km.wait_time()
                    print(f"🚨 All keys exhausted. Sleeping {wait}s...")
                    time.sleep(wait)
                    nc = km.next_available()
                if nc is None:
                    time.sleep(2)
                    nc = km.rotate()
                current_client = nc
                attempts += 1
                time.sleep(2)
            else:
                print(f"❌ Batch {batch_num} error: {fmt_err(e)}")
                return 0

    print(f"🚨 Batch {batch_num}: max retries exceeded.")
    return 0

# =================================================================
# 9. COUNT EXISTING ROWS (once at startup)
# =================================================================
def count_existing():
    if not os.path.exists(OUTPUT_FILE):
        return 0
    with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
        return sum(1 for _ in f)

# =================================================================
# 10. THE AUTONOMOUS FACTORY
# =================================================================
def start_factory():
    _load_existing_instructions()  # populate dedup set before generating
    existing = count_existing()
    total = existing
    batch_num = 0

    print(f"\n🚀 SEEDSCAN MASTER FACTORY")
    print(f"   Model: {WORKING_MODEL}")
    print(f"   Keys:  {len(API_KEYS)}")
    print(f"   Existing rows: {existing:,}")
    print(f"   Target: {TOTAL_GOAL:,}")
    print(f"   Remaining: {max(0, TOTAL_GOAL - existing):,}\n")

    if existing >= TOTAL_GOAL:
        print(f"🏆 Already at {existing:,} rows — target met!")
        return

    while total < TOTAL_GOAL:
        batch_num += 1
        print(f"📦 Batch {batch_num} | Using Key #{km.index+1}...")

        added = generate_batch(batch_num)
        if added > 0:
            total += added

        if batch_num % 5 == 0:
            print(f"--- 📊 PROGRESS: {total:,} / {TOTAL_GOAL:,} ({total*100/TOTAL_GOAL:.1f}%) ---")

        # Smart sleep: 4s between batches, longer if keys are hot
        time.sleep(4)

    print(f"\n🏆 MISSION COMPLETE: {total:,} queries in {OUTPUT_FILE}")

# =================================================================
# ENTRY POINT
# =================================================================
if __name__ == "__main__":
    preflight()
    start_factory()