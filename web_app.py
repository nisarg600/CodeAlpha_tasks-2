import http.server
import socketserver
import json
import urllib.parse
import webbrowser
import threading
import time
import sys

# Ensure UTF-8 output on Windows terminal
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from chatbot import FAQBot, load_faqs

PORT = 8501
bot = FAQBot()
faqs_data = load_faqs()

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>FAQ Chatbot - Customer Support</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg-color: #0f172a;
      --card-bg: rgba(30, 41, 59, 0.7);
      --card-border: rgba(255, 255, 255, 0.1);
      --primary: #3b82f6;
      --primary-hover: #2563eb;
      --user-bubble: #2563eb;
      --bot-bubble: #1e293b;
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --accent: #10b981;
      --warn: #f59e0b;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', sans-serif;
      background: radial-gradient(circle at top right, #1e1b4b, #0f172a 60%);
      color: var(--text);
      min-height: 100vh;
      display: flex;
    }
    /* Layout */
    .app-container {
      display: flex;
      width: 100vw;
      height: 100vh;
    }
    /* Sidebar */
    .sidebar {
      width: 340px;
      background: rgba(15, 23, 42, 0.85);
      border-right: 1px solid var(--card-border);
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 20px;
      overflow-y: auto;
    }
    .sidebar h2 { font-size: 1.1rem; font-weight: 700; color: #fff; }
    .sidebar p { font-size: 0.85rem; color: var(--text-muted); line-height: 1.4; }
    .control-group { display: flex; flex-direction: column; gap: 8px; }
    .control-label { font-size: 0.82rem; font-weight: 600; display: flex; justify-content: space-between; }
    input[type=range] { width: 100%; accent-color: var(--primary); cursor: pointer; }
    .sample-btn {
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid var(--card-border);
      color: var(--text);
      padding: 8px 12px;
      border-radius: 8px;
      font-size: 0.82rem;
      text-align: left;
      cursor: pointer;
      transition: all 0.2s;
    }
    .sample-btn:hover { background: rgba(59, 130, 246, 0.2); border-color: var(--primary); }
    /* Chat Area */
    .chat-container {
      flex: 1;
      display: flex;
      flex-direction: column;
      height: 100vh;
    }
    .header {
      padding: 16px 28px;
      background: rgba(15, 23, 42, 0.6);
      border-bottom: 1px solid var(--card-border);
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .header h1 { font-size: 1.2rem; font-weight: 600; }
    .header span { font-size: 0.8rem; background: rgba(59, 130, 246, 0.2); color: #60a5fa; padding: 2px 8px; border-radius: 12px; }
    .messages-area {
      flex: 1;
      overflow-y: auto;
      padding: 24px 28px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .msg-row { display: flex; flex-direction: column; max-width: 75%; }
    .msg-row.user { align-self: flex-end; align-items: flex-end; }
    .msg-row.bot { align-self: flex-start; align-items: flex-start; }
    .bubble {
      padding: 14px 18px;
      border-radius: 16px;
      font-size: 0.92rem;
      line-height: 1.5;
    }
    .user .bubble {
      background: var(--user-bubble);
      color: white;
      border-bottom-right-radius: 4px;
    }
    .bot .bubble {
      background: var(--bot-bubble);
      color: var(--text);
      border: 1px solid var(--card-border);
      border-bottom-left-radius: 4px;
    }
    .meta-tag {
      margin-top: 6px;
      font-size: 0.75rem;
      color: var(--text-muted);
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .badge-match { color: #34d399; font-weight: 600; }
    .badge-fallback { color: #f87171; font-weight: 600; }
    /* Input Form */
    .input-area {
      padding: 18px 28px;
      background: rgba(15, 23, 42, 0.8);
      border-top: 1px solid var(--card-border);
      display: flex;
      gap: 12px;
    }
    .input-box {
      flex: 1;
      background: rgba(30, 41, 59, 0.9);
      border: 1px solid var(--card-border);
      border-radius: 10px;
      padding: 12px 16px;
      font-size: 0.92rem;
      color: white;
      outline: none;
      transition: border 0.2s;
    }
    .input-box:focus { border-color: var(--primary); }
    .send-btn {
      background: var(--primary);
      color: white;
      border: none;
      border-radius: 10px;
      padding: 0 20px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.2s;
    }
    .send-btn:hover { background: var(--primary-hover); }
  </style>
</head>
<body>
  <div class="app-container">
    <aside class="sidebar">
      <div>
        <h2>⚙️ Configuration</h2>
        <p>NLP Powered by <strong>TF-IDF Vectorizer</strong> & <strong>Cosine Similarity</strong>.</p>
      </div>

      <div class="control-group">
        <div class="control-label">
          <span>Similarity Threshold</span>
          <span id="thresh-val">0.20</span>
        </div>
        <input type="range" id="threshold" min="0.05" max="0.80" step="0.05" value="0.20">
      </div>

      <div>
        <h2>💡 Try Sample Questions</h2>
        <div style="display:flex; flex-direction:column; gap:8px; margin-top:10px;">
          <button class="sample-btn" onclick="askQuestion('How do I reset my password?')">🔑 How do I reset my password?</button>
          <button class="sample-btn" onclick="askQuestion('Where do I get help?')">📞 Where do I get help?</button>
          <button class="sample-btn" onclick="askQuestion('Can I stop an order?')">📦 Can I stop an order?</button>
          <button class="sample-btn" onclick="askQuestion('What payment methods do you accept?')">💳 What payment methods do you accept?</button>
          <button class="sample-btn" onclick="askQuestion('What is the weather today?')">🌦️ What is the weather today? (Out of domain)</button>
        </div>
      </div>
    </aside>

    <main class="chat-container">
      <header class="header">
        <h1>🤖 FAQ Customer Support Chatbot</h1>
        <span>CodeAlpha Project 2</span>
      </header>

      <section class="messages-area" id="chat">
        <div class="msg-row bot">
          <div class="bubble">Hello! I am your AI-powered FAQ Assistant. Ask me anything about orders, payments, accounts, shipping, or returns!</div>
        </div>
      </section>

      <form class="input-area" id="chat-form" onsubmit="event.preventDefault(); sendMessage();">
        <input type="text" id="user-input" class="input-box" placeholder="Type your question here..." autocomplete="off">
        <button type="submit" class="send-btn">Send</button>
      </form>
    </main>
  </div>

  <script>
    const chat = document.getElementById('chat');
    const input = document.getElementById('user-input');
    const thresholdInput = document.getElementById('threshold');
    const threshVal = document.getElementById('thresh-val');

    thresholdInput.addEventListener('input', (e) => {
      threshVal.textContent = parseFloat(e.target.value).toFixed(2);
    });

    function askQuestion(q) {
      input.value = q;
      sendMessage();
    }

    async function sendMessage() {
      const q = input.value.trim();
      if (!q) return;

      appendMessage('user', q);
      input.value = '';

      try {
        const threshold = parseFloat(thresholdInput.value);
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q, threshold: threshold })
        });
        const data = await res.json();
        appendMessage('bot', data.answer, data);
      } catch (err) {
        appendMessage('bot', 'Network error. Please try again.');
      }
    }

    function appendMessage(role, text, meta) {
      const row = document.createElement('div');
      row.className = `msg-row ${role}`;
      
      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.textContent = text;
      row.appendChild(bubble);

      if (meta && role === 'bot') {
        const metaDiv = document.createElement('div');
        metaDiv.className = 'meta-tag';
        if (meta.is_match) {
          metaDiv.innerHTML = `<span class="badge-match">✓ Matched:</span> "${meta.matched_question}" (Similarity: ${meta.score.toFixed(2)})`;
        } else {
          metaDiv.innerHTML = `<span class="badge-fallback">✕ Score:</span> ${meta.score.toFixed(2)} (Below threshold)`;
        }
        row.appendChild(metaDiv);
      }

      chat.appendChild(row);
      chat.scrollTop = chat.scrollHeight;
    }
  </script>
</body>
</html>
"""

class FAQRequestHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        elif self.path == "/api/faqs":
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(faqs_data).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/api/chat":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            try:
                data = json.loads(body)
                question = data.get("question", "")
                threshold = float(data.get("threshold", 0.2))
                response = bot.get_response(question, threshold=threshold)
            except Exception as e:
                response = {
                    "answer": f"Error processing query: {str(e)}",
                    "matched_question": None,
                    "score": 0.0,
                    "is_match": False
                }

            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        # Suppress verbose default access logs for a clean console
        pass


def run_server(port=PORT, open_browser=True):
    with socketserver.TCPServer(("", port), FAQRequestHandler) as httpd:
        url = f"http://localhost:{port}"
        print("=" * 60)
        print(f"[*] FAQ Chatbot Web Interface running at: {url}")
        print("Press Ctrl+C to stop the web server.")
        print("=" * 60)
        if open_browser:
            threading.Thread(target=lambda: (time.sleep(1), webbrowser.open(url)), daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server...")


if __name__ == "__main__":
    run_server()
