"""
Chapter 9 — PyTorch in the Wild
Topic 8: Generating text with GPT-2 (and how sampling works)

Book sections: "GPT-2", "Generating Text with GPT-2"

Needs:   pip install transformers
Downloads the GPT-2 model (~550 MB) from the Hugging Face Hub on first run.

Run:
    python 08_gpt2_text_generation.py
    python 08_gpt2_text_generation.py --prompt "Deep learning is" --model distilgpt2
"""

import argparse

import torch

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:
    raise SystemExit("This script needs Hugging Face transformers:  pip install transformers")

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="gpt2", help="gpt2, distilgpt2, gpt2-medium, ...")
parser.add_argument("--prompt", default="Hello, I'm a language model and")
parser.add_argument("--max-new-tokens", type=int, default=40)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()
print(f"Loaded {args.model}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters")

# --- 1. Text -> tokens (sub-word pieces) -> ids ------------------------------
ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)
print("\nPrompt tokens:", tokenizer.convert_ids_to_tokens(ids[0]))


# --- 2. Generation by hand: predict next token, append, repeat ---------------
@torch.no_grad()
def generate(ids, steps, temperature=1.0, top_k=None, top_p=None, greedy=False):
    for _ in range(steps):
        logits = model(ids).logits[:, -1, :]                 # scores for the NEXT token
        if greedy:
            next_id = logits.argmax(-1, keepdim=True)
        else:
            logits = logits / temperature                    # <1 = safer, >1 = wilder
            if top_k:                                        # keep only the k best tokens
                kth = torch.topk(logits, top_k).values[:, -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            if top_p:                                        # keep the smallest set with prob >= p
                sorted_logits, idx = logits.sort(descending=True)
                cum = sorted_logits.softmax(-1).cumsum(-1)
                remove = cum - sorted_logits.softmax(-1) > top_p
                logits = logits.masked_fill(remove.scatter(1, idx, remove), float("-inf"))
            next_id = torch.multinomial(logits.softmax(-1), 1)
        ids = torch.cat([ids, next_id], dim=1)
    return tokenizer.decode(ids[0], skip_special_tokens=True)


strategies = {
    "greedy (always the top token, tends to repeat)": dict(greedy=True),
    "sampling, temperature 1.0": dict(temperature=1.0),
    "top-k = 40, temperature 0.7": dict(top_k=40, temperature=0.7),
    "top-p (nucleus) = 0.9": dict(top_p=0.9),
}
for name, kw in strategies.items():
    print(f"\n--- {name} ---\n{generate(ids, args.max_new_tokens, **kw)}")

# --- 3. The one-liner most people use -----------------------------------
out = model.generate(ids, max_new_tokens=args.max_new_tokens, do_sample=True, top_k=50, top_p=0.95,
                     pad_token_id=tokenizer.eos_token_id)
print("\n--- model.generate(do_sample=True, top_k=50, top_p=0.95) ---")
print(tokenizer.decode(out[0], skip_special_tokens=True))
