"""Writes the ten expert-prediction prompts as ChatML text (thinking off), one file per prompt: c1.txt .. q3.txt.

Categories: code (c), prose (r), chat (ch), lists (l), reasoning (q). Split by prompt, five per split:
train = c1, r1, ch1, l1, q1 (predictor fitting), plus c3, r3; test = c2, r2, ch2, l2, q2 (held out), plus l3, q3.
c3, r3, l3, q3 were added after the first ten because the first ten gave only 4,180 decode tokens (chat and list
prompts stop early at end of turn).
"""
import os

PROMPTS = {
    # train
    "c1": "Write a C function that reads a CSV file line by line, handles quoted fields with embedded commas and "
          "doubled quotes, and returns the number of rows. Add comments and a short usage example.",
    "r1": "Write a short story of about 500 words about a lighthouse keeper who receives a letter addressed to "
          "someone who died forty years ago. Keep the tone quiet and reflective.",
    "ch1": "I have been feeling burned out at work for three months. My manager is supportive but the workload keeps "
           "growing. How should I start a conversation about it? Keep the answer conversational, not a list.",
    "l1": "List 12 practical tips for reducing household food waste. Use a numbered list with a one-sentence "
          "explanation for each tip.",
    "q1": "A shop sells pencils in packs of 7 and boxes of 12. Maya buys some packs and boxes and gets exactly 100 "
          "pencils, using the fewest total packs and boxes possible. How many of each? Reason step by step and verify.",
    # test
    "c3": "Implement a Python function that parses a simple arithmetic expression with +, -, *, /, parentheses and "
          "unary minus, using recursive descent. Include error messages with positions and five asserted test cases.",
    "r3": "Write a detailed explanation of how a hash table handles collisions, comparing chaining and open addressing, "
          "with an example trace for each. Aim for about 600 words.",
    "l3": "Write a step-by-step checklist for setting up a new Linux server for web hosting. List at least 15 numbered "
          "steps, each with the exact command or config file to edit.",
    "q3": "A farmer has a fox, a goose and a bag of corn on the west bank of a river, and a boat that carries him plus "
          "one item. Find the shortest sequence of crossings that moves everything to the east bank without leaving "
          "the fox with the goose or the goose with the corn. List each move and explain why it is safe.",
    "c2": "Write a Python class LRUCache with get and put in O(1) time, built from a dict and a doubly linked list. "
          "Include docstrings and three unit tests with assert statements.",
    "r2": "Write an essay of about 400 words arguing whether cities should invest in public libraries or in bike lanes. "
          "Give a clear position and address one strong objection.",
    "ch2": "Hey, what do you think about learning to cook as an adult? I only know how to boil pasta. Where should I "
           "start, and is it worth it if I eat alone most nights?",
    "l2": "Give a comparison table of five common databases (PostgreSQL, MySQL, SQLite, MongoDB, Redis) with columns "
          "for data model, typical use, and main limitation. Then list three selection criteria.",
    "q2": "Three friends, Ana, Ben and Chloe, each own one pet: a cat, a dog and a fish. Ana does not own the dog. Ben "
          "does not own the cat or the fish. Chloe owns neither the cat nor the dog. Who owns which pet? Reason step "
          "by step and check each clue.",
}

here = os.path.dirname(os.path.abspath(__file__))
for tag, text in PROMPTS.items():
    body = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    with open(os.path.join(here, f"{tag}.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(body)
print("wrote", len(PROMPTS), "prompts")
