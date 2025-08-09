import argparse
import pathlib
from typing import Iterable, Iterator, Optional

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import NFD, Lowercase, StripAccents, Sequence
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from transformers import PreTrainedTokenizerFast


def iter_text_files(data_dir: pathlib.Path) -> Iterable[str]:
    for p in sorted(data_dir.glob("*.txt")):
        yield str(p)


def iter_dataset_texts(dataset_name: str, dataset_config: Optional[str], split: str, text_column: str) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, dataset_config, split=split)
    for example in ds:
        text = example.get(text_column)
        if isinstance(text, str) and text.strip():
            yield text


def main():
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer from files or an HF dataset.")

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=str, help="Directory containing .txt files")
    source.add_argument("--hf-dataset-name", type=str, help="HF dataset name, e.g. 'wikitext'")

    parser.add_argument("--hf-dataset-config", type=str, default=None, help="HF dataset config, e.g. 'wikitext-103-raw-v1'")
    parser.add_argument("--hf-split", type=str, default="train", help="HF dataset split to use for training")
    parser.add_argument("--text-column", type=str, default="text", help="Text column name for HF dataset")

    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--vocab-size", type=int, default=32000)

    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.normalizer = Sequence([NFD(), Lowercase(), StripAccents()])
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"]
    )

    if args.data_dir:
        files = list(iter_text_files(pathlib.Path(args.data_dir)))
        if not files:
            raise SystemExit("No .txt files found for tokenizer training.")
        tokenizer.train(files=files, trainer=trainer)
    else:
        iterator = iter_dataset_texts(
            dataset_name=args.hf_dataset_name,
            dataset_config=args.hf_dataset_config,
            split=args.hf_split,
            text_column=args.text_column,
        )
        tokenizer.train_from_iterator(iterator, trainer=trainer, length=None)

    # Save raw tokenizer.json
    tokenizer_path = out_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    # Also save a HF-compatible fast tokenizer folder
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    hf_tokenizer.save_pretrained(str(out_dir))


if __name__ == "__main__":
    main()


