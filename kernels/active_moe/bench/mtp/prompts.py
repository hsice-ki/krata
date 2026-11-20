"""Decode prompts for the MTP runs: the benchmark prompt and three others (acceptance depends on the text).

Each is sent as one user message with thinking off, greedy, 256 output tokens (as bench_server.py).
"""
PROMPTS = {
    "bench": ("Write a detailed technical explanation of how a mixture-of-experts transformer layer "
              "routes each token to its experts, including the router, top-k selection, the shared "
              "expert, and how the outputs are combined. Use several paragraphs."),
    "code": ("Write a Python function that parses a CSV file of orders (id, customer, amount, date), "
             "groups the total amount per customer per month, and prints a sorted table. Include the "
             "code only, with short comments."),
    "prose": ("Write a short story of about 300 words about a lighthouse keeper who receives a letter "
              "from a person who died forty years earlier."),
    "list": ("List 25 practical tips for keeping a home vegetable garden productive through a dry "
             "summer. One line per tip, numbered."),
}

# A prompt whose answer runs past 1,024 tokens: the earlier candidates stopped at 560 and 851 tokens (end of text),
# so the long-generation test (issue #60 part 2d) uses this one.
PROMPTS["long"] = ("Write a long science fiction story of at least 2,500 words, in several chapters with headings. "
                   "Keep the plot moving and include dialogue.")
