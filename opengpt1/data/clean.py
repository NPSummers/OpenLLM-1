import argparse
import pathlib
import re


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\u00A0", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    return text


def main():
    parser = argparse.ArgumentParser(description="Clean raw text files.")
    parser.add_argument("--in-dir", type=str, required=True, help="Input directory of raw .txt files")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for cleaned .txt files")
    args = parser.parse_args()

    in_dir = pathlib.Path(args.in_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in sorted(in_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        cleaned = normalize_text(text)
        if cleaned:
            (out_dir / path.name).write_text(cleaned + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()


