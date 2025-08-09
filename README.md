## OpenGPT-1

Custom GPT-style language model you can train on online resources you provide.

### Quick start (Windows PowerShell)

1. Create and activate a virtual environment

```powershell
python -m venv .venv
./.venv/Scripts/Activate.ps1
```

2. Install dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

3. Provide your data sources

- Put a list of URLs (one per line) into `data/urls.txt`.

4. Fetch and clean the data

```powershell
python -m opengpt1.data.ingest --urls data/urls.txt --out-dir data/raw
python -m opengpt1.data.clean --in-dir data/raw --out-dir data/clean
```

5. (Optional) Train a custom tokenizer

```powershell
# From local cleaned text files
python -m opengpt1.tokenizer.train_tokenizer --data-dir data/clean --out-dir artifacts/tokenizer --vocab-size 32000

# Or directly from a Hugging Face dataset (e.g., WikiText-2 raw)
python -m opengpt1.tokenizer.train_tokenizer --hf-dataset-name wikitext --hf-dataset-config wikitext-2-raw-v1 --hf-split train --text-column text --out-dir artifacts/tokenizer --vocab-size 32000
```

6. Train OpenGPT-1

```powershell
# From local cleaned text
python -m opengpt1.train `
  --data-dir data/clean `
  --output-dir artifacts/opengpt1 `
  --context-length 512 `
  --batch-size 8 `
  --learning-rate 3e-4 `
  --max-steps 2000 `
  --tokenizer artifacts/tokenizer

# Or directly from WikiText (e.g., WikiText-103 raw)
python -m opengpt1.train `
  --hf-dataset-name wikitext `
  --hf-dataset-config wikitext-103-raw-v1 `
  --hf-split train `
  --text-column text `
  --output-dir artifacts/opengpt1 `
  --context-length 512 `
  --batch-size 8 `
  --learning-rate 2e-4 `
  --max-steps 20000 `
  --tokenizer artifacts/tokenizer `
  --init-from gpt2
```

7. Generate text

```powershell
python -m opengpt1.generate --model-dir artifacts/opengpt1 --prompt "Hello, my name is"
```

### Optional: Web UI for training

```powershell
# Start the training UI (FastAPI + Uvicorn)
python -m uvicorn opengpt1.ui.server:app --host 127.0.0.1 --port 8000

# Then open http://127.0.0.1:8000 in your browser.
# You can configure training (data source, hyperparameters) and start/stop jobs.
```

### Notes

- Training large models requires a GPU. Start with small configs (default is similar to GPT-2 small) and short context lengths if you're on CPU.
- Please ensure you have permission to download and train on the provided URLs and that you comply with each site's terms and robots.txt.
- For better performance, consider running under WSL2 + CUDA, or on a cloud GPU.

- (P.S.) I hate this code its like 10pm and im trying to figure ts out.... :sob:
