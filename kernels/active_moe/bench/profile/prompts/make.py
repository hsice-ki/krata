"""Writes the six routing-capture prompts as ChatML text (thinking off), one file per prompt: p1.txt .. p6.txt.
Sets: A = p1..p3 (choose the hot set), B = p4..p6 (test). The reverse split is also reported."""
import os

PROMPTS = {
    "p1": "Write a Python function that parses ISO-8601 timestamps without the datetime module. Explain its edge cases and show three unit tests.",
    "p2": "Solve step by step: a train leaves station A at 15:00 at 60 km/h. A second train leaves station B, 300 km away, at 15:30 at 80 km/h towards A. When and where do they meet? Then check the answer.",
    "p3": "Write the opening scene of a mystery novel set aboard a cargo ship crossing the Atlantic in 1923. Use close third person and about 400 words.",
    "p4": "Explain how photosynthesis differs in C3, C4 and CAM plants. Give one crop example for each and say why the differences matter in hot, dry climates.",
    "p5": "Produce a JSON array of 8 fictional books. Each object has title, author, year, genre and rating (1 to 5). Output only the JSON.",
    "p6": "Translate this paragraph into French and into Spanish, then give a one-sentence summary in English: 'The river flooded three villages last spring. Volunteers built sandbag walls for two weeks, and the regional government promised new levees by next year, though residents doubt the schedule.'",
}

here = os.path.dirname(os.path.abspath(__file__))
for tag, text in PROMPTS.items():
    body = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    with open(os.path.join(here, f"{tag}.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(body)
print("wrote", len(PROMPTS), "prompts")
