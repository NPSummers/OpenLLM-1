import argparse
import pathlib
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def main():
    parser = argparse.ArgumentParser(description="Generate text with a trained OpenGPT-1 model.")
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--system-prompt", type=str, default=None, help="Optional system instruction to prepend")
    parser.add_argument("--bad-words", type=str, default=None, help="Comma-separated words/phrases to ban during generation")
    parser.add_argument("--stop-sequences", type=str, default=None, help="Comma-separated strings to stop generation on (post-decoding)")
    args = parser.parse_args()

    model_dir = pathlib.Path(args.model_dir).expanduser().resolve()
    if not model_dir.exists():
        print(f"Model directory not found: {model_dir}")
        sys.exit(1)

    # Load tokenizer (prefer HF folder; fallback to tokenizer.json)
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    except Exception:
        from transformers import PreTrainedTokenizerFast
        tok_json = model_dir / "tokenizer.json"
        if not tok_json.exists():
            raise
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tok_json))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or "<eos>"

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Compose final prompt with an optional system instruction
    if args.system_prompt:
        final_prompt = f"[SYSTEM]: {args.system_prompt}\n[USER]: {args.prompt}\n[ASSISTANT]:"
    else:
        final_prompt = args.prompt

    # Prepare bad words ids if provided
    bad_words_ids = None
    if args.bad_words:
        phrases = [w.strip() for w in args.bad_words.split(",") if w.strip()]
        if phrases:
            tokenized_bad = tokenizer(phrases, add_special_tokens=False).input_ids
            bad_words_ids = [ids for ids in tokenized_bad if ids]

    inputs = tokenizer(final_prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        top_p=0.9,
        top_k=50,
        temperature=0.8,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3,
        bad_words_ids=bad_words_ids,
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Optionally truncate on stop sequences
    if args.stop_sequences:
        stops = [s for s in [t.strip() for t in args.stop_sequences.split(",")] if s]
        for stop in stops:
            idx = text.find(stop)
            if idx != -1:
                text = text[:idx]
                break
    print(text)


if __name__ == "__main__":
    main()


