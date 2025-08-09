import asyncio
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse


HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>OpenGPT-1 Trainer</title>
  <style>
    :root { color-scheme: light dark; }
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Ubuntu, Cantarell, 'Helvetica Neue', Arial, 'Noto Sans', 'Apple Color Emoji', 'Segoe UI Emoji'; margin: 0; padding: 0; }
    header { padding: 12px 16px; border-bottom: 1px solid #ccc; position: sticky; top: 0; background: #fff; }
    h1 { font-size: 18px; margin: 0; }
    main { display: grid; grid-template-columns: 360px 1fr; gap: 16px; padding: 16px; }
    form { display: grid; gap: 8px; align-content: start; }
    fieldset { border: 1px solid #ccc; border-radius: 8px; padding: 12px; }
    legend { padding: 0 6px; }
    label { display: block; font-size: 12px; color: #555; margin-bottom: 4px; }
    input, select { width: 100%; padding: 8px; border: 1px solid #ccc; border-radius: 6px; }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    button { padding: 10px 12px; border-radius: 6px; border: 1px solid #888; cursor: pointer; }
    .primary { background: #0d6efd; color: white; border-color: #0d6efd; }
    .danger { background: #dc3545; color: white; border-color: #dc3545; }
    .muted { color: #666; font-size: 12px; }
    #logs { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace; white-space: pre-wrap; background: #0b1021; color: #e0e6f0; padding: 12px; border-radius: 8px; height: 70vh; overflow: auto; }
    .status { display: flex; gap: 8px; align-items: center; font-size: 13px; }
    .pill { padding: 2px 8px; border-radius: 999px; background: #eee; border: 1px solid #ccc; }
  </style>
  <script>
    let ws;
    async function refreshStatus() {
      const res = await fetch('/status');
      const st = await res.json();
      const pill = document.getElementById('state-pill');
      pill.textContent = st.state;
      pill.style.background = st.state === 'idle' ? '#eef6ff' : (st.state === 'running' ? '#eaffea' : '#fff3cd');
      document.getElementById('cmd').textContent = st.command || '';
      document.getElementById('elapsed').textContent = st.elapsed_seconds != null ? st.elapsed_seconds.toFixed(1) + 's' : '-';
      const startBtn = document.getElementById('start');
      const stopBtn = document.getElementById('stop');
      startBtn.disabled = st.state === 'running';
      stopBtn.disabled = st.state !== 'running';
    }
    function connectLogs() {
      if (ws) { ws.close(); }
      ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws/logs');
      const logs = document.getElementById('logs');
      ws.onmessage = (ev) => {
        logs.textContent += ev.data;
        logs.scrollTop = logs.scrollHeight;
      };
      ws.onclose = () => { /* try reconnect later */ };
    }
    async function startTraining(ev) {
      ev.preventDefault();
      const form = new FormData(document.getElementById('form'));
      const payload = Object.fromEntries(form.entries());
      // Normalize empty strings to null
      for (const k in payload) { if (payload[k] === '') payload[k] = null; }
      // Convert numerics
      const ints = ['context_length', 'batch_size', 'max_steps', 'seed'];
      const floats = ['learning_rate'];
      ints.forEach(k => { if (payload[k] != null) payload[k] = parseInt(payload[k], 10); });
      floats.forEach(k => { if (payload[k] != null) payload[k] = parseFloat(payload[k]); });
      const res = await fetch('/start-training', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      const out = await res.json();
      if (!res.ok) { alert(out.detail || 'Failed to start'); return; }
      connectLogs();
      refreshStatus();
    }
    async function stopTraining() {
      const res = await fetch('/stop-training', { method: 'POST' });
      const out = await res.json();
      if (!res.ok) { alert(out.detail || 'Failed to stop'); return; }
      refreshStatus();
    }
    window.addEventListener('DOMContentLoaded', () => {
      connectLogs();
      refreshStatus();
      setInterval(refreshStatus, 2000);
    });
  </script>
  </head>
  <body>
    <header>
      <h1>OpenGPT-1 Training UI</h1>
      <div class="status">
        <span class="muted">Status:</span>
        <span id="state-pill" class="pill">idle</span>
        <span class="muted">Elapsed:</span>
        <span id="elapsed">-</span>
      </div>
    </header>
    <main>
      <section>
        <form id="form" onsubmit="startTraining(event)">
          <fieldset>
            <legend>Data source</legend>
            <label>Local cleaned text directory (`--data-dir`)</label>
            <input name="data_dir" placeholder="e.g., data/clean" />
            <div class="row">
              <div>
                <label>HF dataset name (`--hf-dataset-name`)</label>
                <input name="hf_dataset_name" placeholder="e.g., wikitext" />
              </div>
              <div>
                <label>HF dataset config (`--hf-dataset-config`)</label>
                <input name="hf_dataset_config" placeholder="e.g., wikitext-2-raw-v1" />
              </div>
            </div>
            <div class="row">
              <div>
                <label>HF split (`--hf-split`)</label>
                <input name="hf_split" placeholder="train" />
              </div>
              <div>
                <label>Text column (`--text-column`)</label>
                <input name="text_column" placeholder="text" />
              </div>
            </div>
          </fieldset>
          <fieldset>
            <legend>Training</legend>
            <label>Output dir (`--output-dir`)</label>
            <input name="output_dir" placeholder="artifacts/opengpt1" />
            <div class="row">
              <div>
                <label>Context length (`--context-length`)</label>
                <input name="context_length" type="number" value="512" />
              </div>
              <div>
                <label>Batch size (`--batch-size`)</label>
                <input name="batch_size" type="number" value="8" />
              </div>
            </div>
            <div class="row">
              <div>
                <label>Learning rate (`--learning-rate`)</label>
                <input name="learning_rate" type="number" step="0.000001" value="0.0003" />
              </div>
              <div>
                <label>Max steps (`--max-steps`)</label>
                <input name="max_steps" type="number" value="2000" />
              </div>
            </div>
            <div class="row">
              <div>
                <label>Tokenizer path or name (`--tokenizer`)</label>
                <input name="tokenizer" placeholder="artifacts/tokenizer" />
              </div>
              <div>
                <label>Init from (`--init-from`)</label>
                <select name="init_from">
                  <option value="scratch" selected>scratch</option>
                  <option value="gpt2">gpt2</option>
                </select>
              </div>
            </div>
            <div>
              <label>Seed (`--seed`)</label>
              <input name="seed" type="number" value="42" />
            </div>
          </fieldset>
          <div style="display:flex; gap: 8px; margin-top: 8px;">
            <button id="start" class="primary" type="submit">Start training</button>
            <button id="stop" class="danger" type="button" onclick="stopTraining()">Stop</button>
          </div>
          <div class="muted" style="margin-top:6px;">
            Command: <code id="cmd"></code>
          </div>
        </form>
      </section>
      <section>
        <div id="logs"></div>
      </section>
    </main>
  </body>
</html>
"""


class TrainingManager:
    def __init__(self) -> None:
        self.process: Optional[subprocess.Popen] = None
        self.command: Optional[List[str]] = None
        self._start_time: Optional[float] = None
        self._stdout_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._clients: Set[WebSocket] = set()

    def is_running(self) -> bool:
        with self._lock:
            return self.process is not None and self.process.poll() is None

    def elapsed_seconds(self) -> Optional[float]:
        import time
        if self._start_time is None:
            return None
        return time.time() - self._start_time

    async def register_client(self, ws: WebSocket) -> None:
        await ws.accept()
        with self._lock:
            self._clients.add(ws)

    def unregister_client(self, ws: WebSocket) -> None:
        with self._lock:
            self._clients.discard(ws)

    def _broadcast_line(self, line: str) -> None:
        # Schedule sends on the event loop
        loop = asyncio.get_event_loop()
        for client in list(self._clients):
            async def send(c: WebSocket, msg: str) -> None:
                try:
                    await c.send_text(msg)
                except Exception:
                    self.unregister_client(c)
            loop.create_task(send(client, line))

    def _reader(self, pipe) -> None:
        try:
            for raw in iter(pipe.readline, ''):
                if not raw:
                    break
                self._broadcast_line(raw)
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def start(self, payload: Dict) -> None:
        with self._lock:
            if self.is_running():
                raise RuntimeError("Training already running")

            cmd: List[str] = [sys.executable, '-m', 'opengpt1.train']

            # Data source (mutually exclusive)
            data_dir = payload.get('data_dir')
            hf_name = payload.get('hf_dataset_name')
            hf_config = payload.get('hf_dataset_config')
            hf_split = payload.get('hf_split') or 'train'
            text_column = payload.get('text_column') or 'text'

            if data_dir:
                cmd += ['--data-dir', str(data_dir)]
            elif hf_name:
                cmd += ['--hf-dataset-name', str(hf_name)]
                if hf_config:
                    cmd += ['--hf-dataset-config', str(hf_config)]
                if hf_split:
                    cmd += ['--hf-split', str(hf_split)]
                if text_column:
                    cmd += ['--text-column', str(text_column)]
            else:
                raise RuntimeError("Provide either data_dir or hf_dataset_name")

            # Required output dir
            output_dir = payload.get('output_dir') or 'artifacts/opengpt1'
            cmd += ['--output-dir', str(output_dir)]

            # Optional hyperparams
            def add_opt(flag: str, key: str):
                val = payload.get(key)
                if val is None or val == '':
                    return
                cmd.extend([flag, str(val)])

            add_opt('--context-length', 'context_length')
            add_opt('--batch-size', 'batch_size')
            add_opt('--learning-rate', 'learning_rate')
            add_opt('--max-steps', 'max_steps')
            add_opt('--tokenizer', 'tokenizer')
            add_opt('--init-from', 'init_from')
            add_opt('--seed', 'seed')

            # Ensure output dir exists
            Path(output_dir).mkdir(parents=True, exist_ok=True)

            # Spawn process
            self.command = cmd
            self._start_time = __import__('time').time()
            creationflags = 0
            if os.name == 'nt':
                # Create a new process group to allow graceful termination
                creationflags = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                universal_newlines=True,
                creationflags=creationflags,
            )
            assert self.process.stdout is not None
            self._stdout_thread = threading.Thread(target=self._reader, args=(self.process.stdout,), daemon=True)
            self._stdout_thread.start()

    def stop(self) -> None:
        with self._lock:
            if not self.is_running():
                return
            assert self.process is not None
            try:
                if os.name == 'nt':
                    self.process.terminate()
                else:
                    self.process.terminate()
            except Exception:
                pass


manager = TrainingManager()

app = FastAPI()


@app.get('/', response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(HTML)


@app.get('/status')
async def status() -> JSONResponse:
    state = 'running' if manager.is_running() else 'idle'
    return JSONResponse(
        {
            'state': state,
            'command': ' '.join(manager.command) if manager.command else None,
            'elapsed_seconds': manager.elapsed_seconds(),
        }
    )


@app.post('/start-training')
async def start_training(payload: Dict) -> JSONResponse:
    try:
        manager.start(payload)
    except RuntimeError as e:
        return JSONResponse({'detail': str(e)}, status_code=400)
    return JSONResponse({'ok': True, 'command': manager.command})


@app.post('/stop-training')
async def stop_training() -> JSONResponse:
    manager.stop()
    return JSONResponse({'ok': True})


@app.websocket('/ws/logs')
async def ws_logs(ws: WebSocket) -> None:
    try:
        await manager.register_client(ws)
        # Keep the socket open; we don't expect client messages
        while True:
            try:
                await ws.receive_text()
            except Exception:
                await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass
    finally:
        manager.unregister_client(ws)


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('opengpt1.ui.server:app', host='127.0.0.1', port=8000, reload=False)


