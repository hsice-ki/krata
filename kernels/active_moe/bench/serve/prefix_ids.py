"""Compare the token ids the front end sent to the engine for consecutive chat turns (the GEN lines that
STRATA_DUMP_GEN_IDS writes, patch strata/prefix-reuse/02). Prints, per turn, the common prefix with the previous
request and the text around the first difference. Needs no packages: reads the pack's vocab.json and tokenizer.json.
usage: python3 prefix_ids.py GEN_FILE [TOKENIZER_DIR]"""
import json
import sys

TOK = __import__("os").path.expanduser("~") + "/.local/share/strata/Strata-data/packs/qwen36-ud-q4_k_xl/tokenizer/"


def byte_decoder():
    """GPT-2 byte-level BPE: the printable code points map back to the bytes they stand for."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main():
    tok_dir = sys.argv[2] if len(sys.argv) > 2 else TOK
    vocab = json.load(open(tok_dir + "vocab.json"))
    tj = json.load(open(tok_dir + "tokenizer.json"))
    inv = {v: k for k, v in vocab.items()}
    for t in tj.get("added_tokens", []):
        inv[t["id"]] = t["content"]
    u2b = byte_decoder()

    def dec(ids):
        out = bytearray()
        for ch in "".join(inv.get(i, "<?%d>" % i) for i in ids):
            out += bytes([u2b[ch]]) if ch in u2b else ch.encode()
        return out.decode("utf-8", "replace")

    rows = []
    for line in open(sys.argv[1]):
        rows.append([int(x) for x in line.rstrip("\n").rsplit(" ", 1)[1].split(",")])
    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        print("turn %d: previous request %d ids, this %d ids, common prefix %d" % (i + 1, len(a), len(b), k))
        if k < len(a):
            print("   previous at %d: %r" % (k, dec(a[max(0, k - 3):k + 4])))
        print("   this     at %d: %r" % (k, dec(b[max(0, k - 3):k + 4])))


if __name__ == "__main__":
    main()
