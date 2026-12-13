"""
Web Application & REST API for the FAQ Customer Support Chatbot.

Author: Nisarg Pawar
Uses Python's built-in ThreadingHTTPServer so the web UI runs with
zero external web-framework dependencies beyond scikit-learn.
"""

from __future__ import annotations

__author__ = "Nisarg Pawar"

import argparse
import http.server
import json
import sys
import threading
import time
import urllib.parse
import webbrowser
from typing import Any, Dict

# Ensure UTF-8 output on Windows terminal
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from chatbot import DEFAULT_THRESHOLD, FAQBot, load_faqs

DEFAULT_PORT = 8501
MAX_BODY_BYTES = 65536

bot = FAQBot()
faqs_data = load_faqs()

_stats_lock = threading.Lock()
_server_stats: Dict[str, Any] = {
    "total_queries": 0,
    "matched_queries": 0,
    "total_latency_ms": 0.0,
    "helpful_votes": 0,
    "unhelpful_votes": 0,
}

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>SupportAI — FAQ Customer Support Assistant</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0b1120;
      --panel: #111827;
      --panel-alt: #1e293b;
      --border: rgba(148, 163, 184, 0.16);
      --primary: #3b82f6;
      --primary-hover: #2563eb;
      --primary-soft: rgba(59, 130, 246, 0.14);
      --text: #f1f5f9;
      --text-muted: #94a3b8;
      --green: #10b981;
      --green-soft: rgba(16, 185, 129, 0.14);
      --amber: #f59e0b;
      --amber-soft: rgba(245, 158, 11, 0.14);
      --red: #ef4444;
      --red-soft: rgba(239, 68, 68, 0.14);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      background: radial-gradient(circle at top right, #172554 0%, var(--bg) 55%);
      color: var(--text);
      height: 100vh;
      overflow: hidden;
    }
    .layout {
      display: flex;
      width: 100vw;
      height: 100vh;
    }

    /* Sidebar */
    .sidebar {
      width: 340px;
      background: rgba(17, 24, 39, 0.92);
      border-right: 1px solid var(--border);
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 18px;
      overflow-y: auto;
      flex-shrink: 0;
    }
    .brand {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }
    .brand-title {
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      font-size: 1.05rem;
    }
    .status-dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: var(--green);
      box-shadow: 0 0 8px var(--green);
    }
    .card {
      background: rgba(30, 41, 59, 0.55);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .section-title {
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
      font-weight: 600;
    }
    .slider-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.85rem;
      font-weight: 500;
    }
    .slider-pill {
      background: var(--primary-soft);
      color: #93c5fd;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
    }
    input[type=range] {
      width: 100%;
      accent-color: var(--primary);
      cursor: pointer;
    }
    .helper-text {
      font-size: 0.76rem;
      color: var(--text-muted);
      line-height: 1.4;
    }
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
    }
    .stat-box {
      background: rgba(15, 23, 42, 0.7);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px;
      text-align: center;
    }
    .stat-val {
      font-size: 1rem;
      font-weight: 700;
      color: #fff;
    }
    .stat-lbl {
      font-size: 0.68rem;
      color: var(--text-muted);
      margin-top: 2px;
    }
    .sample-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .sample-btn {
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 8px 10px;
      border-radius: 8px;
      font-size: 0.81rem;
      text-align: left;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .sample-btn:hover {
      background: var(--primary-soft);
      border-color: rgba(59, 130, 246, 0.5);
    }
    .kb-open-btn {
      background: rgba(59, 130, 246, 0.15);
      border: 1px solid rgba(59, 130, 246, 0.4);
      color: #93c5fd;
      padding: 10px 12px;
      border-radius: 10px;
      font-size: 0.84rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .kb-open-btn:hover {
      background: rgba(59, 130, 246, 0.28);
    }

    /* Main Chat Area */
    .main {
      flex: 1;
      display: flex;
      flex-direction: column;
      min-width: 0;
      height: 100vh;
    }
    .header {
      padding: 14px 24px;
      background: rgba(17, 24, 39, 0.78);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .header-left {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .header h1 {
      font-size: 1.08rem;
      font-weight: 600;
    }
    .tag {
      font-size: 0.74rem;
      background: var(--primary-soft);
      color: #93c5fd;
      padding: 3px 9px;
      border-radius: 999px;
      font-weight: 500;
    }
    .header-actions {
      display: flex;
      gap: 8px;
    }
    .ghost-btn {
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text-muted);
      padding: 6px 12px;
      border-radius: 8px;
      font-size: 0.8rem;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .ghost-btn:hover {
      color: var(--text);
      border-color: rgba(148, 163, 184, 0.45);
      background: rgba(255, 255, 255, 0.04);
    }
    .menu-toggle {
      display: none;
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text);
      padding: 6px 10px;
      border-radius: 8px;
      cursor: pointer;
    }

    .messages {
      flex: 1;
      overflow-y: auto;
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }
    .msg-row {
      display: flex;
      flex-direction: column;
      max-width: 78%;
      animation: fadeIn 0.2s ease;
    }
    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(4px); }
      to { opacity: 1; transform: translateY(0); }
    }
    .msg-row.user {
      align-self: flex-end;
      align-items: flex-end;
    }
    .msg-row.bot {
      align-self: flex-start;
      align-items: flex-start;
    }
    .bubble {
      padding: 13px 17px;
      border-radius: 14px;
      font-size: 0.92rem;
      line-height: 1.55;
      white-space: pre-wrap;
    }
    .user .bubble {
      background: var(--primary);
      color: #fff;
      border-bottom-right-radius: 4px;
    }
    .bot .bubble {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-bottom-left-radius: 4px;
    }
    .meta-bar {
      margin-top: 8px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      font-size: 0.75rem;
      color: var(--text-muted);
    }
    .badge {
      padding: 2px 8px;
      border-radius: 999px;
      font-weight: 600;
      font-size: 0.72rem;
    }
    .badge-high { background: var(--green-soft); color: #34d399; }
    .badge-medium { background: var(--primary-soft); color: #60a5fa; }
    .badge-low { background: var(--amber-soft); color: #fbbf24; }
    .badge-none { background: var(--red-soft); color: #f87171; }
    .cat-pill {
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid var(--border);
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.72rem;
      color: #cbd5e1;
    }
    .feedback-group {
      display: inline-flex;
      gap: 4px;
      margin-left: 4px;
    }
    .fb-btn {
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text-muted);
      border-radius: 6px;
      padding: 2px 7px;
      font-size: 0.72rem;
      cursor: pointer;
    }
    .fb-btn:hover { color: #fff; border-color: var(--primary); }
    .fb-btn.active { background: var(--primary-soft); color: #93c5fd; border-color: var(--primary); }

    .suggestions-box {
      margin-top: 8px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .suggestions-label {
      font-size: 0.76rem;
      color: var(--text-muted);
    }
    .chip-row {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }
    .chip {
      background: rgba(59, 130, 246, 0.12);
      border: 1px solid rgba(59, 130, 246, 0.35);
      color: #93c5fd;
      padding: 5px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      cursor: pointer;
    }
    .chip:hover { background: rgba(59, 130, 246, 0.25); }

    .candidates-details {
      margin-top: 6px;
      font-size: 0.76rem;
      color: var(--text-muted);
    }
    .candidates-details summary {
      cursor: pointer;
      user-select: none;
    }
    .candidates-list {
      margin-top: 6px;
      padding: 8px 10px;
      background: rgba(15, 23, 42, 0.65);
      border: 1px solid var(--border);
      border-radius: 8px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .input-bar {
      padding: 16px 24px;
      background: rgba(17, 24, 39, 0.88);
      border-top: 1px solid var(--border);
      display: flex;
      gap: 10px;
    }
    .input-box {
      flex: 1;
      background: rgba(30, 41, 59, 0.9);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 15px;
      font-size: 0.92rem;
      color: #fff;
      outline: none;
    }
    .input-box:focus { border-color: var(--primary); }
    .send-btn {
      background: var(--primary);
      color: #fff;
      border: none;
      border-radius: 10px;
      padding: 0 22px;
      font-weight: 600;
      cursor: pointer;
    }
    .send-btn:hover { background: var(--primary-hover); }

    /* Modal for Knowledge Base Explorer */
    .modal-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(2, 6, 23, 0.75);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 20px;
      z-index: 50;
    }
    .modal-backdrop.open { display: flex; }
    .modal {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      width: 100%;
      max-width: 780px;
      max-height: 84vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .modal-head {
      padding: 16px 20px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .modal-controls {
      padding: 12px 20px;
      border-bottom: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .cat-tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }
    .cat-tab {
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid var(--border);
      color: var(--text-muted);
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.76rem;
      cursor: pointer;
    }
    .cat-tab.active {
      background: var(--primary-soft);
      border-color: var(--primary);
      color: #93c5fd;
    }
    .modal-body {
      padding: 16px 20px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .faq-item {
      background: rgba(30, 41, 59, 0.6);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .faq-item-top {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 10px;
    }
    .faq-q { font-weight: 600; font-size: 0.9rem; }
    .faq-a { font-size: 0.83rem; color: var(--text-muted); line-height: 1.45; }

    @media (max-width: 860px) {
      .sidebar {
        position: fixed;
        left: -350px;
        top: 0;
        bottom: 0;
        z-index: 40;
        transition: left 0.2s ease;
      }
      .sidebar.open { left: 0; }
      .menu-toggle { display: inline-block; }
      .msg-row { max-width: 92%; }
    }
  </style>
</head>
<body>
  <div class="layout">
    <aside class="sidebar" id="sidebar">
      <div class="brand">
        <div class="brand-title">
          <span class="status-dot"></span>
          <span>SupportAI Engine</span>
        </div>
        <span class="tag" id="kb-count-tag">Loading...</span>
      </div>

      <div class="card">
        <div class="section-title">Similarity Threshold</div>
        <div class="slider-row">
          <span id="thresh-mode">Balanced</span>
          <span class="slider-pill" id="thresh-val">0.20</span>
        </div>
        <input type="range" id="threshold" min="0.05" max="0.80" step="0.05" value="0.20">
        <div class="helper-text">
          Controls minimum cosine similarity required to answer. Increase for stricter matching; decrease for broader recall.
        </div>
      </div>

      <div class="card">
        <div class="section-title">Live Session Metrics</div>
        <div class="stats-grid">
          <div class="stat-box">
            <div class="stat-val" id="stat-total">0</div>
            <div class="stat-lbl">Queries</div>
          </div>
          <div class="stat-box">
            <div class="stat-val" id="stat-rate">0%</div>
            <div class="stat-lbl">Match Rate</div>
          </div>
          <div class="stat-box">
            <div class="stat-val" id="stat-helpful">0</div>
            <div class="stat-lbl">Helpful</div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="section-title">Sample Test Queries</div>
        <div class="sample-list">
          <button class="sample-btn" onclick="askQuestion('I forgot my password, what should I do?')">I forgot my password, what should I do?</button>
          <button class="sample-btn" onclick="askQuestion('Where do I get help?')">Where do I get help?</button>
          <button class="sample-btn" onclick="askQuestion('Can I stop an order?')">Can I stop an order?</button>
          <button class="sample-btn" onclick="askQuestion('How can I track my package?')">How can I track my package?</button>
          <button class="sample-btn" onclick="askQuestion('What payment methods do you accept?')">What payment methods do you accept?</button>
          <button class="sample-btn" onclick="askQuestion('What is the weather today in Tokyo?')">What is the weather today in Tokyo? (Out of domain)</button>
        </div>
      </div>

      <button class="kb-open-btn" onclick="openKbModal()">Browse Knowledge Base</button>
      <div class="helper-text" style="margin-top: auto; padding-top: 8px; border-top: 1px solid var(--border); text-align: center;">
        Developed by <strong>Nisarg Pawar</strong> &bull; CodeAlpha Project 2
      </div>
    </aside>

    <main class="main">
      <header class="header">
        <div class="header-left">
          <button class="menu-toggle" onclick="toggleSidebar()">Menu</button>
          <h1>Customer Support FAQ Chatbot</h1>
          <span class="tag">TF-IDF + Cosine Similarity</span>
        </div>
        <div class="header-actions">
          <button class="ghost-btn" onclick="exportChat()">Export</button>
          <button class="ghost-btn" onclick="clearChat()">Clear</button>
        </div>
      </header>

      <section class="messages" id="chat"></section>

      <form class="input-bar" onsubmit="event.preventDefault(); sendMessage();">
        <input type="text" id="user-input" class="input-box" placeholder="Ask about orders, shipping, refunds, payments, or account settings..." autocomplete="off">
        <button type="submit" class="send-btn">Send</button>
      </form>
    </main>
  </div>

  <!-- Knowledge Base Modal -->
  <div class="modal-backdrop" id="kb-modal" onclick="if(event.target===this) closeKbModal()">
    <div class="modal">
      <div class="modal-head">
        <h3>FAQ Knowledge Base Explorer</h3>
        <button class="ghost-btn" onclick="closeKbModal()">Close</button>
      </div>
      <div class="modal-controls">
        <input type="text" id="kb-search" class="input-box" placeholder="Search FAQs by keyword..." oninput="renderKbList()">
        <div class="cat-tabs" id="kb-categories"></div>
      </div>
      <div class="modal-body" id="kb-list"></div>
    </div>
  </div>

  <script>
    const chatEl = document.getElementById('chat');
    const inputEl = document.getElementById('user-input');
    const thresholdEl = document.getElementById('threshold');
    const threshValEl = document.getElementById('thresh-val');
    const threshModeEl = document.getElementById('thresh-mode');

    let allFaqs = [];
    let allCategories = [];
    let activeCategory = 'All';
    let transcript = [];

    function initWelcome() {
      chatEl.textContent = '';
      transcript = [];
      appendMessage('bot', 'Hello! I am your Customer Support FAQ Assistant. Ask me anything about orders, tracking, shipping, returns, payments, or your account.');
    }

    thresholdEl.addEventListener('input', (e) => {
      const v = parseFloat(e.target.value);
      threshValEl.textContent = v.toFixed(2);
      if (v >= 0.45) threshModeEl.textContent = 'Strict';
      else if (v <= 0.15) threshModeEl.textContent = 'Permissive';
      else threshModeEl.textContent = 'Balanced';
    });

    function toggleSidebar() {
      document.getElementById('sidebar').classList.toggle('open');
    }

    function askQuestion(q) {
      inputEl.value = q;
      document.getElementById('sidebar').classList.remove('open');
      sendMessage();
    }

    async function loadKnowledgeBase() {
      try {
        const res = await fetch('/api/faqs');
        const data = await res.json();
        allFaqs = data.faqs || [];
        allCategories = data.categories || [];
        document.getElementById('kb-count-tag').textContent = `${allFaqs.length} FAQs`;
      } catch (e) {
        document.getElementById('kb-count-tag').textContent = 'Offline';
      }
    }

    async function refreshStats() {
      try {
        const res = await fetch('/api/stats');
        const s = await res.json();
        document.getElementById('stat-total').textContent = s.total_queries;
        const rate = s.total_queries > 0 ? Math.round((s.matched_queries / s.total_queries) * 100) : 0;
        document.getElementById('stat-rate').textContent = `${rate}%`;
        document.getElementById('stat-helpful').textContent = s.helpful_votes;
      } catch (e) {}
    }

    async function sendMessage() {
      const q = inputEl.value.trim();
      if (!q) return;

      appendMessage('user', q);
      inputEl.value = '';

      try {
        const threshold = parseFloat(thresholdEl.value);
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q, threshold })
        });
        const data = await res.json();
        appendMessage('bot', data.answer, data);
        refreshStats();
      } catch (err) {
        appendMessage('bot', 'Unable to reach the server. Please verify the service is running.');
      }
    }

    async function sendFeedback(query, matchedId, helpful, upBtn, downBtn) {
      try {
        await fetch('/api/feedback', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query, matched_id: matchedId, helpful })
        });
        upBtn.classList.toggle('active', helpful);
        downBtn.classList.toggle('active', !helpful);
        upBtn.disabled = true;
        downBtn.disabled = true;
        refreshStats();
      } catch (e) {}
    }

    function appendMessage(role, text, meta = null) {
      transcript.push({ role, text, meta, timestamp: new Date().toISOString() });

      const row = document.createElement('div');
      row.className = `msg-row ${role}`;

      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.textContent = text;
      row.appendChild(bubble);

      if (meta && role === 'bot') {
        const metaBar = document.createElement('div');
        metaBar.className = 'meta-bar';

        const badge = document.createElement('span');
        const conf = (meta.confidence || 'None').toLowerCase();
        badge.className = `badge badge-${conf}`;
        badge.textContent = meta.is_match
          ? `${meta.confidence} (${meta.score.toFixed(2)})`
          : `No Match (${meta.score.toFixed(2)})`;
        metaBar.appendChild(badge);

        if (meta.is_match && meta.category) {
          const catPill = document.createElement('span');
          catPill.className = 'cat-pill';
          catPill.textContent = `${meta.category} • ${meta.matched_id}`;
          metaBar.appendChild(catPill);
        }

        if (meta.is_match && meta.matched_question) {
          const matchedSpan = document.createElement('span');
          matchedSpan.textContent = `Matched: "${meta.matched_question}"`;
          metaBar.appendChild(matchedSpan);
        }

        if (typeof meta.latency_ms === 'number') {
          const latSpan = document.createElement('span');
          latSpan.textContent = `${meta.latency_ms.toFixed(1)} ms`;
          metaBar.appendChild(latSpan);
        }

        // Feedback buttons
        const fbGroup = document.createElement('span');
        fbGroup.className = 'feedback-group';
        const upBtn = document.createElement('button');
        upBtn.className = 'fb-btn';
        upBtn.type = 'button';
        upBtn.textContent = 'Helpful';
        const downBtn = document.createElement('button');
        downBtn.className = 'fb-btn';
        downBtn.type = 'button';
        downBtn.textContent = 'Not Helpful';
        upBtn.onclick = () => sendFeedback(meta.query, meta.matched_id, true, upBtn, downBtn);
        downBtn.onclick = () => sendFeedback(meta.query, meta.matched_id, false, upBtn, downBtn);
        fbGroup.appendChild(upBtn);
        fbGroup.appendChild(downBtn);
        metaBar.appendChild(fbGroup);

        row.appendChild(metaBar);

        // Suggestions when not matched
        if (!meta.is_match && Array.isArray(meta.suggestions) && meta.suggestions.length > 0) {
          const sugBox = document.createElement('div');
          sugBox.className = 'suggestions-box';
          const sugLabel = document.createElement('div');
          sugLabel.className = 'suggestions-label';
          sugLabel.textContent = 'Did you mean one of these?';
          sugBox.appendChild(sugLabel);

          const chipRow = document.createElement('div');
          chipRow.className = 'chip-row';
          meta.suggestions.forEach((s) => {
            const chip = document.createElement('button');
            chip.type = 'button';
            chip.className = 'chip';
            chip.textContent = `${s.question} (${s.score.toFixed(2)})`;
            chip.onclick = () => askQuestion(s.question);
            chipRow.appendChild(chip);
          });
          sugBox.appendChild(chipRow);
          row.appendChild(sugBox);
        }

        // Top candidates inspector
        if (Array.isArray(meta.top_matches) && meta.top_matches.length > 0) {
          const details = document.createElement('details');
          details.className = 'candidates-details';
          const summary = document.createElement('summary');
          summary.textContent = `Inspect top ${meta.top_matches.length} ranked FAQ candidates`;
          details.appendChild(summary);

          const list = document.createElement('div');
          list.className = 'candidates-list';
          meta.top_matches.forEach((m, idx) => {
            const item = document.createElement('div');
            item.textContent = `${idx + 1}. [${m.id}] ${m.question} — score: ${m.score.toFixed(3)}`;
            list.appendChild(item);
          });
          details.appendChild(list);
          row.appendChild(details);
        }
      }

      chatEl.appendChild(row);
      chatEl.scrollTop = chatEl.scrollHeight;
    }

    function clearChat() {
      initWelcome();
    }

    function exportChat() {
      const lines = transcript.map((m) => {
        const who = m.role === 'user' ? 'User' : 'Bot';
        return `[${m.timestamp}] ${who}: ${m.text}`;
      });
      const blob = new Blob([lines.join('\\n\\n')], { type: 'text/plain;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'faq-chat-transcript.txt';
      a.click();
      URL.revokeObjectURL(url);
    }

    function openKbModal() {
      renderCategoryTabs();
      renderKbList();
      document.getElementById('kb-modal').classList.add('open');
    }

    function closeKbModal() {
      document.getElementById('kb-modal').classList.remove('open');
    }

    function renderCategoryTabs() {
      const container = document.getElementById('kb-categories');
      container.textContent = '';
      ['All', ...allCategories].forEach((cat) => {
        const btn = document.createElement('button');
        btn.className = `cat-tab ${cat === activeCategory ? 'active' : ''}`;
        btn.textContent = cat;
        btn.onclick = () => {
          activeCategory = cat;
          renderCategoryTabs();
          renderKbList();
        };
        container.appendChild(btn);
      });
    }

    function renderKbList() {
      const container = document.getElementById('kb-list');
      const search = document.getElementById('kb-search').value.trim().toLowerCase();
      container.textContent = '';

      const filtered = allFaqs.filter((faq) => {
        const catOk = activeCategory === 'All' || faq.category === activeCategory;
        const textOk = !search ||
          faq.question.toLowerCase().includes(search) ||
          faq.answer.toLowerCase().includes(search) ||
          (faq.keywords || []).some((k) => k.toLowerCase().includes(search));
        return catOk && textOk;
      });

      if (filtered.length === 0) {
        const empty = document.createElement('div');
        empty.className = 'helper-text';
        empty.textContent = 'No FAQs match your filter.';
        container.appendChild(empty);
        return;
      }

      filtered.forEach((faq) => {
        const card = document.createElement('div');
        card.className = 'faq-item';

        const top = document.createElement('div');
        top.className = 'faq-item-top';

        const qEl = document.createElement('div');
        qEl.className = 'faq-q';
        qEl.textContent = `[${faq.id}] ${faq.question}`;

        const askBtn = document.createElement('button');
        askBtn.className = 'chip';
        askBtn.textContent = 'Ask';
        askBtn.onclick = () => {
          closeKbModal();
          askQuestion(faq.question);
        };

        top.appendChild(qEl);
        top.appendChild(askBtn);

        const catEl = document.createElement('div');
        catEl.className = 'helper-text';
        catEl.textContent = `Category: ${faq.category}`;

        const aEl = document.createElement('div');
        aEl.className = 'faq-a';
        aEl.textContent = faq.answer;

        card.appendChild(top);
        card.appendChild(catEl);
        card.appendChild(aEl);
        container.appendChild(card);
      });
    }

    initWelcome();
    loadKnowledgeBase();
    refreshStats();
  </script>
</body>
</html>
"""


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class FAQRequestHandler(http.server.BaseHTTPRequestHandler):
    """HTTP request handler serving the FAQ UI and JSON REST endpoints."""

    def _send_json(self, payload: Any, status: int = 200) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> Dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValueError("Missing Content-Length header.")
        content_length = int(raw_len)
        if content_length <= 0 or content_length > MAX_BODY_BYTES:
            raise ValueError("Request body empty or exceeds maximum size.")
        raw = self.rfile.read(content_length).decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("JSON payload must be an object.")
        return data

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            page_bytes = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page_bytes)))
            self.end_headers()
            self.wfile.write(page_bytes)
        elif path == "/api/health":
            self._send_json(
                {
                    "status": "ok",
                    "author": __author__,
                    "faq_count": len(bot.faqs),
                    "categories": bot.get_categories(),
                    "default_threshold": bot.threshold,
                }
            )
        elif path == "/api/faqs":
            params = urllib.parse.parse_qs(parsed.query)
            category = params.get("category", [None])[0]
            items = bot.list_faqs(category=category)
            self._send_json(
                {
                    "faqs": items,
                    "categories": bot.get_categories(),
                    "total": len(items),
                }
            )
        elif path == "/api/stats":
            with _stats_lock:
                total = _server_stats["total_queries"]
                avg_ms = (
                    round(_server_stats["total_latency_ms"] / total, 2)
                    if total > 0
                    else 0.0
                )
                snapshot = {
                    **_server_stats,
                    "avg_latency_ms": avg_ms,
                }
            self._send_json(snapshot)
        else:
            self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path

        if path == "/api/chat":
            try:
                data = self._read_json_body()
                question = str(data.get("question", ""))
                threshold = float(data.get("threshold", bot.threshold))
                if not 0.0 <= threshold <= 1.0:
                    raise ValueError("threshold must be between 0.0 and 1.0")
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=400)
                return

            response = bot.get_response(question, threshold=threshold)
            with _stats_lock:
                _server_stats["total_queries"] += 1
                if response["is_match"]:
                    _server_stats["matched_queries"] += 1
                _server_stats["total_latency_ms"] += response["latency_ms"]

            self._send_json(response)
        elif path == "/api/feedback":
            try:
                data = self._read_json_body()
                helpful = bool(data.get("helpful"))
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=400)
                return

            with _stats_lock:
                if helpful:
                    _server_stats["helpful_votes"] += 1
                else:
                    _server_stats["unhelpful_votes"] += 1
                snapshot = dict(_server_stats)
            self._send_json({"status": "recorded", "stats": snapshot})
        else:
            self._send_json({"error": "Not found"}, status=404)

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress default HTTP access log noise on stdout
        pass


def run_server(port: int = DEFAULT_PORT, open_browser: bool = True) -> None:
    """Start the threaded HTTP server for the FAQ Chatbot web interface."""
    with ReusableThreadingHTTPServer(("127.0.0.1", port), FAQRequestHandler) as httpd:
        url = f"http://localhost:{port}"
        print("=" * 64)
        print(f"FAQ Chatbot Web Interface running at: {url}")
        print(f"Loaded {len(bot.faqs)} FAQs across {len(bot.get_categories())} categories.")
        print("Press Ctrl+C to stop the web server.")
        print("=" * 64)
        if open_browser:
            threading.Thread(
                target=lambda: (time.sleep(0.8), webbrowser.open(url)),
                daemon=True,
            ).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server...")


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch the FAQ Chatbot Web UI.")
    parser.add_argument(
        "-p", "--port", type=int, default=DEFAULT_PORT, help=f"Server port (default: {DEFAULT_PORT})."
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not open a browser window automatically."
    )
    parser.add_argument(
        "-t", "--threshold", type=float, default=DEFAULT_THRESHOLD, help="Default similarity threshold."
    )
    args = parser.parse_args()
    bot.threshold = args.threshold
    run_server(port=args.port, open_browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    sys.exit(main())
