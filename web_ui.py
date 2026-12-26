"""
web_ui.py
---------
ChatGPT-style, 100%-offline local Web UI for Qwen3-1.7B K-9 STEM Tutor.
Architecture:
  - Backend LLM (Qwen3-1.7B) generates strictly in English with grade-level
    calibration (Grades 1-9) and multi-turn conversation memory.
  - Presentation / GUI layer supports instant switching between English and Urdu (اردو)
    via offline translation (`argostranslate` CTranslate2) with native RTL rendering.
  - Ultra-low-latency Pipelined TTS: prefetches and plays sentences in parallel via Piper ONNX
    (`/api/tts`) as Qwen3 streams text so the tutor begins speaking within ~1-2 seconds.
"""

import inspect
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Edge-STEM Tutor</title>
  <style>
    :root {
      --bg-main: #212121;
      --bg-sidebar: #171717;
      --bg-elevated: #2f2f2f;
      --bg-hover: #2a2a2a;
      --bg-card: #282828;
      --border: rgba(255, 255, 255, 0.10);
      --border-strong: rgba(255, 255, 255, 0.18);
      --text: #ececec;
      --text-muted: #a8a8a8;
      --text-dim: #7c7c7c;
      --accent: #10a37f;
      --accent-soft: rgba(16, 163, 127, 0.16);
      --danger: #ef4444;
      --sidebar-w: 264px;
      --chat-max: 768px;
    }

    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      height: 100%;
      background: var(--bg-main);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Noto Naskh Arabic', 'Noto Nastaliq Urdu', Tahoma, sans-serif;
      overflow: hidden;
    }

    .app {
      display: flex;
      height: 100vh;
      width: 100vw;
      overflow: hidden;
    }

    /* --- Sidebar (ChatGPT Style) --- */
    .sidebar {
      width: var(--sidebar-w);
      min-width: var(--sidebar-w);
      background: var(--bg-sidebar);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      transition: margin-left 0.2s ease, opacity 0.2s ease;
      z-index: 30;
    }
    .sidebar.collapsed {
      margin-left: calc(-1 * var(--sidebar-w));
      pointer-events: none;
      opacity: 0;
    }
    .sidebar-top {
      padding: 12px 12px 8px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .icon-btn {
      background: transparent;
      border: 1px solid transparent;
      color: var(--text-muted);
      border-radius: 8px;
      width: 36px;
      height: 36px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      transition: background 0.15s, color 0.15s;
    }
    .icon-btn:hover {
      background: var(--bg-hover);
      color: var(--text);
    }
    .new-chat-btn {
      flex: 1;
      height: 36px;
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 8px;
      padding: 0 12px;
      font-size: 0.875rem;
      font-weight: 500;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      cursor: pointer;
      transition: background 0.15s;
    }
    .new-chat-btn:hover { background: var(--bg-hover); }

    .sidebar-section-label {
      padding: 12px 14px 6px;
      font-size: 0.72rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-dim);
    }
    .history-list {
      flex: 1;
      overflow-y: auto;
      padding: 0 8px 10px;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }
    .history-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding: 8px 10px;
      border-radius: 8px;
      font-size: 0.85rem;
      color: var(--text-muted);
      cursor: pointer;
      transition: background 0.12s, color 0.12s;
    }
    .history-item:hover {
      background: var(--bg-hover);
      color: var(--text);
    }
    .history-item.active {
      background: #252525;
      color: var(--text);
      font-weight: 500;
    }
    .history-title {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      flex: 1;
    }
    .history-del {
      opacity: 0;
      background: transparent;
      border: none;
      color: var(--text-dim);
      cursor: pointer;
      padding: 2px 5px;
      border-radius: 4px;
      font-size: 0.85rem;
    }
    .history-item:hover .history-del { opacity: 1; }
    .history-del:hover { color: var(--danger); background: rgba(239, 68, 68, 0.12); }

    .sidebar-grade-box {
      border-top: 1px solid var(--border);
      padding: 12px;
      background: rgba(255, 255, 255, 0.02);
    }
    .grade-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 5px;
      margin-top: 8px;
    }
    .grade-chip {
      background: #222;
      border: 1px solid var(--border);
      color: var(--text-muted);
      border-radius: 7px;
      padding: 6px 4px;
      font-size: 0.78rem;
      font-weight: 500;
      cursor: pointer;
      text-align: center;
      transition: all 0.15s;
    }
    .grade-chip:hover {
      border-color: var(--border-strong);
      color: var(--text);
    }
    .grade-chip.active {
      background: var(--accent-soft);
      border-color: var(--accent);
      color: #6ee7b7;
      font-weight: 600;
    }
    .grade-desc {
      margin-top: 8px;
      font-size: 0.74rem;
      color: var(--text-muted);
      line-height: 1.35;
    }

    /* --- Main Workspace --- */
    .main {
      flex: 1;
      display: flex;
      flex-direction: column;
      min-width: 0;
      height: 100vh;
      position: relative;
      background: var(--bg-main);
    }

    .topbar {
      height: 56px;
      padding: 0 16px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-shrink: 0;
      border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }
    .topbar-left {
      display: flex;
      align-items: center;
      gap: 8px;
      min-width: 0;
    }
    .model-pill-wrap {
      position: relative;
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }
    .brand-title {
      font-size: 1rem;
      font-weight: 600;
      color: var(--text);
      letter-spacing: -0.01em;
      white-space: nowrap;
    }
    .grade-select-pill {
      appearance: none;
      -webkit-appearance: none;
      background: var(--bg-elevated);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 6px 28px 6px 12px;
      font-size: 0.83rem;
      font-weight: 500;
      cursor: pointer;
      outline: none;
      background-image: linear-gradient(45deg, transparent 50%, #a8a8a8 50%), linear-gradient(135deg, #a8a8a8 50%, transparent 50%);
      background-position: calc(100% - 14px) 13px, calc(100% - 9px) 13px;
      background-size: 5px 5px, 5px 5px;
      background-repeat: no-repeat;
    }
    .grade-select-pill:hover { border-color: var(--border-strong); }

    .topbar-right {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .pill-group {
      display: inline-flex;
      background: #181818;
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 2px;
    }
    .pill-opt {
      border: none;
      background: transparent;
      color: var(--text-muted);
      border-radius: 999px;
      padding: 4px 11px;
      font-size: 0.8rem;
      font-weight: 500;
      cursor: pointer;
    }
    .pill-opt.active {
      background: var(--bg-elevated);
      color: var(--text);
    }
    .ctl-select {
      background: #181818;
      color: var(--text-muted);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 5px 10px;
      font-size: 0.8rem;
      cursor: pointer;
      outline: none;
    }
    .ctl-btn {
      background: #181818;
      color: var(--text-muted);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 5px 12px;
      font-size: 0.8rem;
      font-weight: 500;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }
    .ctl-btn:hover { color: var(--text); border-color: var(--border-strong); }
    .ctl-btn.on {
      background: var(--accent-soft);
      color: #6ee7b7;
      border-color: var(--accent);
    }
    .ctl-btn.danger {
      display: none;
      background: rgba(239, 68, 68, 0.16);
      color: #fca5a5;
      border-color: var(--danger);
    }

    /* --- Chat Area --- */
    .chat-scroll {
      flex: 1;
      overflow-y: auto;
      padding: 18px 16px 28px;
      scroll-behavior: smooth;
    }
    .chat-inner {
      max-width: var(--chat-max);
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 22px;
      min-height: 100%;
    }

    /* Empty Welcome State (ChatGPT style) */
    .welcome {
      margin: auto 0;
      padding: 24px 0 36px;
      display: flex;
      flex-direction: column;
      align-items: center;
      text-align: center;
    }
    .welcome-logo {
      width: 48px;
      height: 48px;
      border-radius: 14px;
      background: var(--accent-soft);
      border: 1px solid rgba(16, 163, 127, 0.35);
      display: flex;
      align-items: center;
      justify-content: center;
      color: #6ee7b7;
      margin-bottom: 16px;
    }
    .welcome h2 {
      margin: 0;
      font-size: 1.65rem;
      font-weight: 600;
      letter-spacing: -0.02em;
    }
    .welcome-sub {
      margin-top: 8px;
      font-size: 0.9rem;
      color: var(--text-muted);
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid var(--border);
      padding: 5px 12px;
      border-radius: 999px;
    }
    .starter-grid {
      margin-top: 26px;
      width: 100%;
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }
    .starter-card {
      text-align: left;
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 13px 15px;
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s, transform 0.1s;
    }
    .starter-card:hover {
      background: #303030;
      border-color: var(--border-strong);
      transform: translateY(-1px);
    }
    .starter-tag {
      font-size: 0.72rem;
      font-weight: 600;
      color: #6ee7b7;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      margin-bottom: 4px;
    }
    .starter-q {
      font-size: 0.88rem;
      color: var(--text);
      line-height: 1.4;
    }

    /* Message Rows */
    .turn-user {
      display: flex;
      justify-content: flex-end;
    }
    .user-bubble {
      background: var(--bg-elevated);
      color: var(--text);
      padding: 11px 17px;
      border-radius: 20px;
      max-width: 78%;
      line-height: 1.6;
      font-size: 0.98rem;
      white-space: pre-wrap;
      word-wrap: break-word;
    }
    .turn-bot {
      display: flex;
      align-items: flex-start;
      gap: 14px;
    }
    .bot-avatar {
      width: 30px;
      height: 30px;
      border-radius: 50%;
      background: var(--accent);
      color: #ffffff;
      flex-shrink: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      margin-top: 2px;
      box-shadow: 0 0 0 1px rgba(255,255,255,0.12);
    }
    .bot-col {
      flex: 1;
      min-width: 0;
    }
    .bot-content {
      font-size: 0.99rem;
      line-height: 1.72;
      color: var(--text);
      word-wrap: break-word;
    }
    .bot-content[dir="rtl"] {
      line-height: 1.95;
      font-size: 1.05rem;
    }
    .bot-content p { margin: 0 0 10px; }
    .bot-content p:last-child { margin-bottom: 0; }
    .bot-content ul, .bot-content ol {
      margin: 6px 0 10px;
      padding-inline-start: 22px;
    }
    .bot-content li { margin-bottom: 4px; }
    .bot-content strong { color: #ffffff; font-weight: 600; }
    .bot-content h3, .bot-content h4 {
      margin: 12px 0 6px;
      font-size: 1.02rem;
      color: #ffffff;
    }
    .bot-content code {
      background: #2c2c2c;
      padding: 2px 6px;
      border-radius: 5px;
      font-family: Consolas, 'Courier New', monospace;
      font-size: 0.88em;
    }
    .bot-content pre {
      background: #141414;
      border: 1px solid var(--border);
      padding: 12px;
      border-radius: 10px;
      overflow-x: auto;
      font-family: Consolas, 'Courier New', monospace;
      font-size: 0.86rem;
      line-height: 1.45;
      margin: 8px 0;
    }
    .bot-content pre code {
      background: transparent;
      padding: 0;
    }

    .typing-cursor::after {
      content: "▍";
      margin-left: 2px;
      color: var(--accent);
      animation: blink 0.9s infinite;
    }
    @keyframes blink {
      0%, 49% { opacity: 1; }
      50%, 100% { opacity: 0; }
    }

    .bot-actions {
      margin-top: 8px;
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      font-size: 0.76rem;
      color: var(--text-dim);
      direction: ltr;
    }
    .act-btn {
      background: transparent;
      border: 1px solid transparent;
      color: var(--text-muted);
      border-radius: 6px;
      padding: 3px 8px;
      font-size: 0.76rem;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }
    .act-btn:hover {
      background: var(--bg-hover);
      color: var(--text);
      border-color: var(--border);
    }

    /* --- Floating Pill Composer (ChatGPT style) --- */
    .composer-wrap {
      padding: 6px 16px 14px;
      flex-shrink: 0;
      background: linear-gradient(180deg, rgba(33,33,33,0) 0%, var(--bg-main) 24%);
    }
    .composer-box {
      max-width: var(--chat-max);
      margin: 0 auto;
      background: var(--bg-elevated);
      border: 1px solid var(--border);
      border-radius: 26px;
      padding: 10px 12px 10px 18px;
      display: flex;
      align-items: flex-end;
      gap: 8px;
      box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    .composer-box:focus-within {
      border-color: var(--border-strong);
    }
    #promptInput {
      flex: 1;
      background: transparent;
      border: none;
      color: var(--text);
      font-family: inherit;
      font-size: 0.98rem;
      line-height: 1.5;
      max-height: 160px;
      min-height: 26px;
      resize: none;
      outline: none;
      padding: 4px 0;
    }
    #promptInput::placeholder { color: var(--text-dim); }
    .composer-actions {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-shrink: 0;
    }
    .round-btn {
      width: 34px;
      height: 34px;
      border-radius: 50%;
      border: none;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      transition: background 0.15s, opacity 0.15s;
    }
    #micBtn {
      background: rgba(255, 255, 255, 0.08);
      color: var(--text);
    }
    #micBtn:hover { background: rgba(255, 255, 255, 0.16); }
    #micBtn.recording {
      background: var(--danger);
      color: #ffffff;
      animation: pulse 1.2s infinite;
    }
    @keyframes pulse {
      0% { opacity: 1; }
      50% { opacity: 0.6; }
      100% { opacity: 1; }
    }
    #sendBtn {
      background: #ffffff;
      color: #171717;
    }
    #sendBtn:disabled {
      background: #555555;
      color: #212121;
      cursor: default;
    }
    #sendBtn.stop-mode {
      background: #ffffff;
      color: #171717;
    }
    .composer-footer {
      max-width: var(--chat-max);
      margin: 7px auto 0;
      text-align: center;
      font-size: 0.74rem;
      color: var(--text-dim);
    }

    @media (max-width: 780px) {
      .sidebar {
        position: fixed;
        top: 0;
        bottom: 0;
        left: 0;
      }
      .starter-grid {
        grid-template-columns: 1fr;
      }
      .brand-title { display: none; }
    }
  </style>
</head>
<body>
  <div class="app">
    <aside id="sidebar" class="sidebar">
      <div class="sidebar-top">
        <button id="closeSidebarBtn" class="icon-btn" type="button" title="Toggle sidebar">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <rect x="3" y="3" width="18" height="18" rx="2"/><line x1="9" y1="3" x2="9" y2="21"/>
          </svg>
        </button>
        <button id="newChatBtn" class="new-chat-btn" type="button">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/>
          </svg>
          New chat
        </button>
      </div>

      <div class="sidebar-section-label">Recent Chats</div>
      <div id="historyList" class="history-list"></div>

      <div class="sidebar-grade-box">
        <div class="sidebar-section-label" style="padding:0;">Student Grade Level</div>
        <div id="gradeGrid" class="grade-grid"></div>
        <div id="gradeDesc" class="grade-desc"></div>
      </div>
    </aside>

    <div class="main">
      <header class="topbar">
        <div class="topbar-left">
          <button id="openSidebarBtn" class="icon-btn" type="button" title="Open sidebar" style="display:none;">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <rect x="3" y="3" width="18" height="18" rx="2"/><line x1="9" y1="3" x2="9" y2="21"/>
            </svg>
          </button>
          <span class="brand-title">Edge-STEM</span>
          <select id="gradeSelect" class="grade-select-pill" title="Select your school grade level">
            <option value="1">Grade 1 (Ages 6-7 • Fun &amp; Simple)</option>
            <option value="2">Grade 2 (Ages 7-8 • Fun &amp; Simple)</option>
            <option value="3">Grade 3 (Ages 8-9 • Fun &amp; Simple)</option>
            <option value="4">Grade 4 (Ages 9-10 • Clear Steps)</option>
            <option value="5">Grade 5 (Ages 10-11 • Clear Steps)</option>
            <option value="6">Grade 6 (Ages 11-12 • Clear Steps)</option>
            <option value="7">Grade 7 (Ages 12-13 • Deep &amp; Formulas)</option>
            <option value="8">Grade 8 (Ages 13-14 • Deep &amp; Formulas)</option>
            <option value="9">Grade 9 (Ages 14-15 • Deep &amp; Formulas)</option>
          </select>
        </div>

        <div class="topbar-right">
          <div class="pill-group" title="Switch answer display language">
            <button id="dispEnBtn" class="pill-opt active" type="button">English</button>
            <button id="dispUrBtn" class="pill-opt" type="button">اردو</button>
          </div>
          <select id="langSelect" class="ctl-select" title="Microphone speech language">
            <option value="auto">Mic: Auto</option>
            <option value="en">Mic: EN</option>
            <option value="ur">Mic: UR</option>
          </select>
          <button id="ttsToggleBtn" class="ctl-btn" type="button" title="Toggle automatic voice output">Voice Out: OFF</button>
          <button id="stopAudioBtn" class="ctl-btn danger" type="button">Stop Voice</button>
        </div>
      </header>

      <div id="chatScroll" class="chat-scroll">
        <div id="chatInner" class="chat-inner"></div>
      </div>

      <div class="composer-wrap">
        <div class="composer-box">
          <textarea id="promptInput" dir="auto" rows="1" placeholder="Ask a STEM question (English or اردو)..."></textarea>
          <div class="composer-actions">
            <button id="micBtn" class="round-btn" type="button" title="Click to speak, click again to stop">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>
                <path d="M19 10v2a7 7 0 0 1-14 0v-2"/>
                <line x1="12" y1="19" x2="12" y2="23"/>
                <line x1="8" y1="23" x2="16" y2="23"/>
              </svg>
            </button>
            <button id="sendBtn" class="round-btn" type="button" title="Send message">
              <svg id="sendIcon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
                <line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/>
              </svg>
            </button>
          </div>
        </div>
        <div id="statusBar" class="composer-footer">Offline Ready • Qwen3-1.7B • Grade 6</div>
      </div>
    </div>
  </div>

  <script>
    const GRADE_META = {
      "1": { band: "early", title: "Grade 1 Explorer", desc: "Short, cheerful sentences with fun everyday examples.", starters: [
        { tag: "Science", q: "Why do plants need sunlight to grow?" },
        { tag: "Math", q: "If I have 6 apples and get 4 more, how many do I have?" },
        { tag: "Engineering", q: "Why do bicycles have round wheels instead of square ones?" },
        { tag: "Technology", q: "What does a computer keyboard do?" }
      ]},
      "2": { band: "early", title: "Grade 2 Explorer", desc: "Short, playful wording and easy comparisons.", starters: [
        { tag: "Science", q: "Why does ice melt when you leave it in the sun?" },
        { tag: "Math", q: "Liam has 8 toy cars and gets 5 more, then gives 3 away. How many remain?" },
        { tag: "Engineering", q: "How does a seesaw lift someone heavier on a playground?" },
        { tag: "Technology", q: "What is the difference between a mouse and a monitor?" }
      ]},
      "3": { band: "early", title: "Grade 3 Explorer", desc: "Simple words, concise steps, and engaging examples.", starters: [
        { tag: "Science", q: "What are the three states of matter with everyday examples?" },
        { tag: "Math", q: "A baker puts 6 cookies in each box. How many boxes hold 42 cookies?" },
        { tag: "Engineering", q: "Why do magnets stick to a fridge door?" },
        { tag: "Technology", q: "What is an algorithm? Explain using brushing teeth!" }
      ]},
      "4": { band: "mid", title: "Grade 4 Learner", desc: "Clear 3-step explanations with helpful definitions.", starters: [
        { tag: "Science", q: "How does rain form in the water cycle?" },
        { tag: "Engineering", q: "What are the six classical simple machines?" },
        { tag: "Math", q: "A garden is 12 meters long and 5 meters wide. Find its perimeter and area." },
        { tag: "Science", q: "Why do we see lightning before we hear thunder?" }
      ]},
      "5": { band: "mid", title: "Grade 5 Learner", desc: "Step-by-step reasoning and relatable examples.", starters: [
        { tag: "Science", q: "What is photosynthesis and why is chlorophyll important?" },
        { tag: "Engineering", q: "Why do engineers use triangular trusses in bridges?" },
        { tag: "Math", q: "A $40 backpack has a 25% discount. How much do you save?" },
        { tag: "Technology", q: "What is the difference between computer hardware and software?" }
      ]},
      "6": { band: "mid", title: "Grade 6 Learner", desc: "Balanced elementary/middle-school STEM depth.", starters: [
        { tag: "Science", q: "Compare a plant cell and an animal cell." },
        { tag: "Engineering", q: "Why are homes wired with parallel circuits instead of series circuits?" },
        { tag: "Math", q: "A train travels at 60 km/h for 4 hours. How far does it travel?" },
        { tag: "Technology", q: "What is the difference between RAM and SSD storage?" }
      ]},
      "7": { band: "high", title: "Grade 7 Scholar", desc: "Proper STEM terms, equations, and technical detail.", starters: [
        { tag: "Science", q: "Describe protons, neutrons, and electrons in an atom." },
        { tag: "Technology", q: "Why do computers use binary (0s and 1s)? Convert 21 into binary." },
        { tag: "Math", q: "Solve the linear equation step by step: 5x + 7 = 42." },
        { tag: "Science", q: "Compare acids and bases using the pH scale." }
      ]},
      "8": { band: "high", title: "Grade 8 Scholar", desc: "Causal scientific reasoning, units, and formulas.", starters: [
        { tag: "Science", q: "Why does water pressure increase as a diver goes deeper?" },
        { tag: "Engineering", q: "How do bicycle gear ratios trade speed for torque uphill?" },
        { tag: "Math", q: "If an object has mass 150 g and volume 50 cm³, will it sink or float in water?" },
        { tag: "Technology", q: "Explain how data packets travel across routers on the Internet." }
      ]},
      "9": { band: "high", title: "Grade 9 Scholar", desc: "Rigorous formulas, derivations, and engineering apps.", starters: [
        { tag: "Science", q: "Calculate the kinetic energy of a 4 kg object moving at 6 m/s." },
        { tag: "Science", q: "Compare ionic bonding and covalent bonding with real examples." },
        { tag: "Science", q: "State Newton's Second Law and find force for m = 1200 kg, a = 3 m/s²." },
        { tag: "Science", q: "How does the lock-and-key model explain enzyme specificity?" }
      ]}
    };

    const STORAGE_KEY = "edge_stem_chatgpt_sessions_v1";
    const INITIAL_GRADE = "__DEFAULT_GRADE__";

    const sidebar = document.getElementById("sidebar");
    const openSidebarBtn = document.getElementById("openSidebarBtn");
    const closeSidebarBtn = document.getElementById("closeSidebarBtn");
    const newChatBtn = document.getElementById("newChatBtn");
    const historyList = document.getElementById("historyList");
    const gradeGrid = document.getElementById("gradeGrid");
    const gradeDesc = document.getElementById("gradeDesc");
    const gradeSelect = document.getElementById("gradeSelect");
    const dispEnBtn = document.getElementById("dispEnBtn");
    const dispUrBtn = document.getElementById("dispUrBtn");
    const langSelect = document.getElementById("langSelect");
    const ttsToggleBtn = document.getElementById("ttsToggleBtn");
    const stopAudioBtn = document.getElementById("stopAudioBtn");
    const chatScroll = document.getElementById("chatScroll");
    const chatInner = document.getElementById("chatInner");
    const promptInput = document.getElementById("promptInput");
    const micBtn = document.getElementById("micBtn");
    const sendBtn = document.getElementById("sendBtn");
    const sendIcon = document.getElementById("sendIcon");
    const statusBar = document.getElementById("statusBar");

    let sessions = [];
    let activeSessionId = null;
    let currentGrade = GRADE_META[INITIAL_GRADE] ? INITIAL_GRADE : "6";
    let displayLang = "en";
    let autoSpeak = false;
    let isRecording = false;
    let isGenerating = false;
    let activeAbortCtrl = null;

    // --- Audio Queue (Low-Latency Pipelined TTS) ---
    let audioQueue = [];
    let isPlayingAudio = false;
    let activeAudioEl = null;
    let ttsEpoch = 0;

    function stripMarkdownForSpeech(text) {
      return (text || "")
        .replace(/```[\s\S]*?```/g, " ")
        .replace(/`([^`]+)`/g, "$1")
        .replace(/\*\*(.*?)\*\*/g, "$1")
        .replace(/\*(.*?)\*/g, "$1")
        .replace(/^#+\s+/gm, "")
        .replace(/\s+/g, " ")
        .trim();
    }

    function stopAllAudio() {
      ttsEpoch += 1;
      audioQueue = [];
      if (activeAudioEl) {
        try {
          activeAudioEl.pause();
          URL.revokeObjectURL(activeAudioEl.src);
        } catch (e) {}
        activeAudioEl = null;
      }
      isPlayingAudio = false;
      stopAudioBtn.style.display = "none";
    }

    async function fetchTtsBlobPromise(sentence, lang, epoch) {
      const cleanSpeech = stripMarkdownForSpeech(sentence);
      if (!cleanSpeech) return null;
      const res = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: cleanSpeech, lang: lang })
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || "TTS failed");
      }
      const blob = await res.blob();
      if (epoch !== ttsEpoch) return null;
      return URL.createObjectURL(blob);
    }

    function enqueueSentenceTts(sentence, lang, epoch) {
      const trimmed = (sentence || "").trim();
      if (!trimmed || epoch !== ttsEpoch) return;
      const promise = fetchTtsBlobPromise(trimmed, lang, epoch);
      audioQueue.push({ promise, epoch });
      if (!isPlayingAudio) drainAudioQueue();
    }

    async function drainAudioQueue() {
      if (isPlayingAudio) return;
      isPlayingAudio = true;
      stopAudioBtn.style.display = "inline-flex";

      while (audioQueue.length > 0) {
        const item = audioQueue.shift();
        if (item.epoch !== ttsEpoch) continue;
        try {
          const url = await item.promise;
          if (!url || item.epoch !== ttsEpoch) {
            if (url) URL.revokeObjectURL(url);
            continue;
          }
          await new Promise((resolve) => {
            const audio = new Audio(url);
            activeAudioEl = audio;
            audio.onended = () => { URL.revokeObjectURL(url); activeAudioEl = null; resolve(); };
            audio.onerror = () => { URL.revokeObjectURL(url); activeAudioEl = null; resolve(); };
            audio.play().catch(() => { URL.revokeObjectURL(url); activeAudioEl = null; resolve(); });
          });
        } catch (e) {
          setStatus("TTS notice: " + e.message);
          stopAllAudio();
          break;
        }
      }

      isPlayingAudio = false;
      stopAudioBtn.style.display = "none";
    }

    function splitCompleteSentences(buffer) {
      const parts = buffer.split(/(?<=[.!?\n۔])\s+/);
      if (parts.length <= 1) return { complete: [], remainder: buffer };
      return {
        complete: parts.slice(0, -1).filter(s => s.trim().length > 0),
        remainder: parts[parts.length - 1]
      };
    }

    function speakFullTextPipelined(text, lang) {
      stopAllAudio();
      const epoch = ttsEpoch;
      const sentences = (text || "").split(/(?<=[.!?\n۔])\s+/).filter(s => s.trim().length > 0);
      for (const s of sentences) enqueueSentenceTts(s, lang, epoch);
    }

    // --- Safe Offline Markdown Renderer ---
    function escapeHtml(str) {
      return (str || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function formatInlineMarkdown(escapedLine) {
      return escapedLine
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    }

    function renderMarkdownSafe(raw) {
      if (!raw) return "";
      const text = raw.replace(/\r\n/g, "\n");
      const segments = text.split(/```/);
      let html = "";

      for (let idx = 0; idx < segments.length; idx++) {
        if (idx % 2 === 1) {
          const codeLines = segments[idx].split("\n");
          if (codeLines.length > 1 && /^[a-zA-Z0-9_-]{1,16}$/.test(codeLines[0].trim())) {
            codeLines.shift();
          }
          html += "<pre><code>" + escapeHtml(codeLines.join("\n")) + "</code></pre>";
          continue;
        }

        const lines = segments[idx].split("\n");
        let inUl = false;
        let inOl = false;

        const closeLists = () => {
          if (inUl) { html += "</ul>"; inUl = false; }
          if (inOl) { html += "</ol>"; inOl = false; }
        };

        for (const rawLine of lines) {
          const trimmed = rawLine.trim();
          if (!trimmed) {
            closeLists();
            continue;
          }
          const esc = escapeHtml(trimmed);
          if (/^#{1,3}\s+/.test(trimmed)) {
            closeLists();
            html += "<h4>" + formatInlineMarkdown(esc.replace(/^#{1,3}\s+/, "")) + "</h4>";
          } else if (/^[-*•]\s+/.test(trimmed)) {
            if (inOl) { html += "</ol>"; inOl = false; }
            if (!inUl) { html += "<ul>"; inUl = true; }
            html += "<li>" + formatInlineMarkdown(esc.replace(/^[-*•]\s+/, "")) + "</li>";
          } else if (/^\d+\.\s+/.test(trimmed)) {
            if (inUl) { html += "</ul>"; inUl = false; }
            if (!inOl) { html += "<ol>"; inOl = true; }
            html += "<li>" + formatInlineMarkdown(esc.replace(/^\d+\.\s+/, "")) + "</li>";
          } else {
            closeLists();
            html += "<p>" + formatInlineMarkdown(esc) + "</p>";
          }
        }
        closeLists();
      }
      return html;
    }

    // --- Session & Grade State ---
    function loadSessions() {
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        sessions = raw ? JSON.parse(raw) : [];
      } catch (e) {
        sessions = [];
      }
      if (!Array.isArray(sessions) || sessions.length === 0) {
        createNewSession(false);
      } else {
        activeSessionId = sessions[0].id;
        currentGrade = sessions[0].grade || currentGrade;
      }
    }

    function saveSessions() {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions.slice(0, 30)));
      } catch (e) {}
    }

    function getActiveSession() {
      return sessions.find(s => s.id === activeSessionId) || sessions[0];
    }

    function createNewSession(render = true) {
      stopAllAudio();
      const s = {
        id: "chat_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6),
        title: "New chat",
        grade: currentGrade,
        messages: []
      };
      sessions.unshift(s);
      activeSessionId = s.id;
      saveSessions();
      if (render) {
        renderSidebarHistory();
        renderChat();
        promptInput.focus();
      }
    }

    function setGrade(grade) {
      if (!GRADE_META[grade]) return;
      currentGrade = grade;
      gradeSelect.value = grade;
      const active = getActiveSession();
      if (active) {
        active.grade = grade;
        saveSessions();
      }
      renderGradeControls();
      const activeSess = getActiveSession();
      if (!activeSess || activeSess.messages.length === 0) {
        renderChat();
      }
      setStatus("Offline Ready • Qwen3-1.7B • " + GRADE_META[grade].title);
    }

    function setStatus(msg) {
      statusBar.textContent = msg;
    }

    function renderGradeControls() {
      gradeSelect.value = currentGrade;
      gradeGrid.innerHTML = "";
      for (let g = 1; g <= 9; g++) {
        const key = String(g);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "grade-chip" + (currentGrade === key ? " active" : "");
        btn.textContent = "Grade " + g;
        btn.onclick = () => setGrade(key);
        gradeGrid.appendChild(btn);
      }
      const meta = GRADE_META[currentGrade];
      gradeDesc.textContent = meta.title + ": " + meta.desc;
    }

    function renderSidebarHistory() {
      historyList.innerHTML = "";
      for (const s of sessions) {
        const row = document.createElement("div");
        row.className = "history-item" + (s.id === activeSessionId ? " active" : "");

        const titleSpan = document.createElement("span");
        titleSpan.className = "history-title";
        titleSpan.textContent = s.title || "New chat";
        row.appendChild(titleSpan);

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "history-del";
        delBtn.textContent = "×";
        delBtn.title = "Delete chat";
        delBtn.onclick = (ev) => {
          ev.stopPropagation();
          sessions = sessions.filter(x => x.id !== s.id);
          if (sessions.length === 0) {
            createNewSession(true);
            return;
          }
          if (activeSessionId === s.id) {
            activeSessionId = sessions[0].id;
            currentGrade = sessions[0].grade || currentGrade;
          }
          saveSessions();
          renderGradeControls();
          renderSidebarHistory();
          renderChat();
        };
        row.appendChild(delBtn);

        row.onclick = () => {
          if (isGenerating) return;
          stopAllAudio();
          activeSessionId = s.id;
          if (s.grade && GRADE_META[s.grade]) {
            currentGrade = s.grade;
            renderGradeControls();
          }
          renderSidebarHistory();
          renderChat();
        };
        historyList.appendChild(row);
      }
    }

    function buildBotTurnEl(msg) {
      const wrap = document.createElement("div");
      wrap.className = "turn-bot";

      const avatar = document.createElement("div");
      avatar.className = "bot-avatar";
      avatar.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M12 2L14.8 9.2L22 12L14.8 14.8L12 22L9.2 14.8L2 12L9.2 9.2Z"/></svg>';
      wrap.appendChild(avatar);

      const col = document.createElement("div");
      col.className = "bot-col";

      const content = document.createElement("div");
      content.className = "bot-content";
      col.appendChild(content);

      const actions = document.createElement("div");
      actions.className = "bot-actions";
      col.appendChild(actions);

      wrap.appendChild(col);
      wrap._contentEl = content;
      wrap._actionsEl = actions;
      wrap._msg = msg;
      updateBotTurnDisplay(wrap);
      return wrap;
    }

    function renderBotActions(wrap) {
      const msg = wrap._msg;
      const actions = wrap._actionsEl;
      actions.innerHTML = "";
      if (!msg.enText) return;

      const listenBtn = document.createElement("button");
      listenBtn.type = "button";
      listenBtn.className = "act-btn";
      listenBtn.textContent = "Listen";
      listenBtn.onclick = () => {
        const txt = (displayLang === "ur" && msg.urText) ? msg.urText : msg.enText;
        const lang = (displayLang === "ur" && msg.urText) ? "ur" : "en";
        speakFullTextPipelined(txt, lang);
      };
      actions.appendChild(listenBtn);

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "act-btn";
      copyBtn.textContent = "Copy";
      copyBtn.onclick = async () => {
        const txt = (displayLang === "ur" && msg.urText) ? msg.urText : msg.enText;
        try {
          await navigator.clipboard.writeText(txt);
          copyBtn.textContent = "Copied";
          setTimeout(() => { copyBtn.textContent = "Copy"; }, 1200);
        } catch (e) {}
      };
      actions.appendChild(copyBtn);

      if (msg.metrics) {
        const m = msg.metrics;
        const stats = document.createElement("span");
        stats.textContent = `Grade ${msg.grade || currentGrade} • ${m.tokens} tok • ${m.ttft_ms.toFixed(0)}ms TTFT • ${m.tps.toFixed(1)} tok/s`;
        actions.appendChild(stats);
      }
    }

    function updateBotTurnDisplay(wrap, streaming = false) {
      const msg = wrap._msg;
      const content = wrap._contentEl;
      const showUrdu = displayLang === "ur" && msg.urText;
      content.setAttribute("dir", showUrdu ? "rtl" : "ltr");
      const activeText = showUrdu ? msg.urText : (msg.enText || "");
      content.innerHTML = renderMarkdownSafe(activeText);
      content.classList.toggle("typing-cursor", streaming);
      if (!streaming) renderBotActions(wrap);
    }

    function renderChat() {
      const sess = getActiveSession();
      chatInner.innerHTML = "";

      if (!sess || sess.messages.length === 0) {
        const meta = GRADE_META[currentGrade];
        const welcome = document.createElement("div");
        welcome.className = "welcome";
        welcome.innerHTML = `
          <div class="welcome-logo">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M12 2L14.8 9.2L22 12L14.8 14.8L12 22L9.2 14.8L2 12L9.2 9.2Z"/>
            </svg>
          </div>
          <h2>What STEM topic can I help you learn today?</h2>
          <div class="welcome-sub">${escapeHtml(meta.title)} &bull; ${escapeHtml(meta.desc)}</div>
          <div class="starter-grid"></div>
        `;
        const grid = welcome.querySelector(".starter-grid");
        for (const st of meta.starters) {
          const card = document.createElement("button");
          card.type = "button";
          card.className = "starter-card";
          card.innerHTML = `<div class="starter-tag">${escapeHtml(st.tag)}</div><div class="starter-q">${escapeHtml(st.q)}</div>`;
          card.onclick = () => sendPrompt(st.q);
          grid.appendChild(card);
        }
        chatInner.appendChild(welcome);
        return;
      }

      for (const msg of sess.messages) {
        if (msg.role === "user") {
          const row = document.createElement("div");
          row.className = "turn-user";
          const bubble = document.createElement("div");
          bubble.className = "user-bubble";
          bubble.setAttribute("dir", "auto");
          bubble.textContent = msg.content;
          row.appendChild(bubble);
          chatInner.appendChild(row);
        } else {
          chatInner.appendChild(buildBotTurnEl(msg));
        }
      }
      chatScroll.scrollTop = chatScroll.scrollHeight;
    }

    async function translateEnToUr(enText) {
      const res = await fetch("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: enText, from_code: "en", to_code: "ur" })
      });
      return await res.json();
    }

    async function ensureMessageTranslation(msg, wrap) {
      if (displayLang === "en" || !msg.enText || msg.urText) {
        updateBotTurnDisplay(wrap);
        return;
      }
      setStatus("Translating English answer to اردو...");
      const data = await translateEnToUr(msg.enText);
      if (data.error) {
        setStatus("Translator notice: " + data.error);
        updateBotTurnDisplay(wrap);
        return;
      }
      msg.urText = data.translated;
      saveSessions();
      updateBotTurnDisplay(wrap);
      setStatus(`Displayed in اردو (${data.elapsed.toFixed(2)}s)`);
    }

    async function setDisplayLanguage(lang) {
      if (displayLang === lang) return;
      displayLang = lang;
      dispEnBtn.classList.toggle("active", lang === "en");
      dispUrBtn.classList.toggle("active", lang === "ur");

      const turns = Array.from(chatInner.querySelectorAll(".turn-bot"));
      for (const wrap of turns) {
        await ensureMessageTranslation(wrap._msg, wrap);
      }
      if (turns.length === 0) {
        setStatus(`Offline Ready • Display: ${lang === "ur" ? "اردو" : "English"} • Grade ${currentGrade}`);
      }
    }

    function setGeneratingState(generating) {
      isGenerating = generating;
      if (generating) {
        sendBtn.classList.add("stop-mode");
        sendBtn.title = "Stop generating";
        sendIcon.innerHTML = '<rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" stroke="none"/>';
      } else {
        sendBtn.classList.remove("stop-mode");
        sendBtn.title = "Send message";
        sendIcon.innerHTML = '<line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/>';
      }
    }

    async function sendPrompt(overrideText) {
      if (isGenerating) {
        if (activeAbortCtrl) activeAbortCtrl.abort();
        stopAllAudio();
        return;
      }
      const q = (overrideText !== undefined ? overrideText : promptInput.value).trim();
      if (!q) return;

      stopAllAudio();
      const currentEpoch = ttsEpoch;
      const sess = getActiveSession();

      // Capture compact prior turns before pushing the new message
      const historyPayload = sess.messages.slice(-6).map(m => ({
        role: m.role,
        content: m.role === "user" ? m.content : (m.enText || "")
      })).filter(m => m.content);

      if (sess.messages.length === 0) {
        sess.title = q.length > 42 ? (q.slice(0, 42) + "...") : q;
      }
      sess.grade = currentGrade;
      sess.messages.push({ role: "user", content: q });
      const botMsg = { role: "assistant", grade: currentGrade, enText: "", urText: "", metrics: null };
      sess.messages.push(botMsg);
      saveSessions();

      promptInput.value = "";
      autoResizeInput();
      renderSidebarHistory();
      renderChat();

      const botTurns = chatInner.querySelectorAll(".turn-bot");
      const activeBotWrap = botTurns[botTurns.length - 1];
      updateBotTurnDisplay(activeBotWrap, true);

      setGeneratingState(true);
      setStatus(`Thinking for Grade ${currentGrade} (${GRADE_META[currentGrade].title})...`);

      activeAbortCtrl = new AbortController();
      let speechBuffer = "";

      try {
        const resp = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: activeAbortCtrl.signal,
          body: JSON.stringify({ prompt: q, grade: currentGrade, history: historyPayload })
        });
        const reader = resp.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop();

          for (const line of lines) {
            if (!line.startsWith("data: ")) continue;
            const payload = JSON.parse(line.slice(6));
            if (payload.token) {
              botMsg.enText += payload.token;
              updateBotTurnDisplay(activeBotWrap, true);
              chatScroll.scrollTop = chatScroll.scrollHeight;

              if (autoSpeak && displayLang === "en") {
                speechBuffer += payload.token;
                const split = splitCompleteSentences(speechBuffer);
                speechBuffer = split.remainder;
                for (const s of split.complete) {
                  enqueueSentenceTts(s, "en", currentEpoch);
                }
              }
            }
            if (payload.metrics) {
              botMsg.metrics = payload.metrics;
            }
            if (payload.error) {
              botMsg.enText += "\n\n**[Error]:** " + payload.error;
            }
          }
        }

        if (autoSpeak && displayLang === "en" && speechBuffer.trim()) {
          enqueueSentenceTts(speechBuffer.trim(), "en", currentEpoch);
        }

        saveSessions();
        updateBotTurnDisplay(activeBotWrap, false);

        if (displayLang === "ur" && botMsg.enText) {
          await ensureMessageTranslation(botMsg, activeBotWrap);
          if (autoSpeak && botMsg.urText) {
            speakFullTextPipelined(botMsg.urText, "ur");
          }
        } else {
          setStatus("Offline Ready • Grade " + currentGrade);
        }
      } catch (err) {
        if (err && err.name === "AbortError") {
          saveSessions();
          updateBotTurnDisplay(activeBotWrap, false);
          setStatus("Generation stopped • Grade " + currentGrade);
        } else {
          botMsg.enText += "\n\n**[Connection Error]:** " + err;
          saveSessions();
          updateBotTurnDisplay(activeBotWrap, false);
          setStatus("Connection Error");
        }
      } finally {
        activeAbortCtrl = null;
        setGeneratingState(false);
        promptInput.focus();
      }
    }

    function autoResizeInput() {
      promptInput.style.height = "auto";
      promptInput.style.height = Math.min(promptInput.scrollHeight, 160) + "px";
    }

    // --- Event Bindings ---
    closeSidebarBtn.addEventListener("click", () => {
      sidebar.classList.add("collapsed");
      openSidebarBtn.style.display = "inline-flex";
    });
    openSidebarBtn.addEventListener("click", () => {
      sidebar.classList.remove("collapsed");
      openSidebarBtn.style.display = "none";
    });
    newChatBtn.addEventListener("click", () => {
      if (!isGenerating) createNewSession(true);
    });
    gradeSelect.addEventListener("change", (e) => setGrade(e.target.value));
    dispEnBtn.addEventListener("click", () => setDisplayLanguage("en"));
    dispUrBtn.addEventListener("click", () => setDisplayLanguage("ur"));

    ttsToggleBtn.addEventListener("click", () => {
      autoSpeak = !autoSpeak;
      ttsToggleBtn.classList.toggle("on", autoSpeak);
      ttsToggleBtn.textContent = autoSpeak ? "Voice Out: ON" : "Voice Out: OFF";
      if (!autoSpeak) stopAllAudio();
    });
    stopAudioBtn.addEventListener("click", stopAllAudio);

    micBtn.addEventListener("click", async () => {
      if (isGenerating) return;
      stopAllAudio();
      if (!isRecording) {
        setStatus("Starting microphone...");
        try {
          const res = await fetch("/api/voice/start", { method: "POST" });
          const data = await res.json();
          if (data.error) {
            setStatus("Mic error: " + data.error);
            return;
          }
          isRecording = true;
          micBtn.classList.add("recording");
          setStatus("Listening... Speak in English or اردو, then click mic again to send.");
        } catch (err) {
          setStatus("Mic error: " + err);
        }
      } else {
        isRecording = false;
        micBtn.classList.remove("recording");
        setStatus("Transcribing & translating speech to English offline...");
        try {
          const res = await fetch("/api/voice/stop", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ language: langSelect.value, to_english: true })
          });
          const data = await res.json();
          if (data.error) {
            setStatus("STT error: " + data.error);
            return;
          }
          if (!data.text) {
            setStatus("No speech detected. Try again.");
            return;
          }
          setStatus(`Voice -> English (${data.language}, ${Math.round(data.prob * 100)}%, ${data.elapsed.toFixed(2)}s)`);
          await sendPrompt(data.text);
        } catch (err) {
          setStatus("STT error: " + err);
        }
      }
    });

    sendBtn.addEventListener("click", () => sendPrompt());
    promptInput.addEventListener("input", autoResizeInput);
    promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendPrompt();
      }
    });

    // --- Boot ---
    loadSessions();
    renderGradeControls();
    renderSidebarHistory();
    renderChat();
    setStatus("Offline Ready • Qwen3-1.7B • " + GRADE_META[currentGrade].title);
  </script>
</body>
</html>
"""


def _invoke_stream_generator(stream_generator_fn, prompt: str, grade: str, history: list):
    """Calls stream_generator_fn with (prompt, grade, history) when supported, or falls back safely."""
    try:
        params = inspect.signature(stream_generator_fn).parameters
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs = {}
        if accepts_kwargs or "grade" in params:
            kwargs["grade"] = grade
        if accepts_kwargs or "history" in params:
            kwargs["history"] = history
        return stream_generator_fn(prompt, **kwargs)
    except (TypeError, ValueError):
        return stream_generator_fn(prompt)


def start_web_server(
    stream_generator_fn: Callable,
    get_stt_fn: Callable[[], object],
    get_translator_fn: Callable[[], object],
    get_tts_fn: Callable[[], object],
    host: str = "127.0.0.1",
    port: int = 8086,
    open_browser: bool = True,
    default_grade: str = "6",
):
    """Starts the offline ChatGPT-style local Web UI server for VS Code Browser / Chrome / Pi."""
    safe_default_grade = str(default_grade) if str(default_grade) in {str(i) for i in range(1, 10)} else "6"
    rendered_html = HTML_PAGE.replace("__DEFAULT_GRADE__", safe_default_grade)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, code: int, data: dict):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = rendered_html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                body = {}

            if self.path == "/api/voice/start":
                try:
                    stt = get_stt_fn()
                    if stt is None:
                        self._send_json(500, {"error": "STT dependencies missing (faster-whisper / sounddevice)."})
                        return
                    stt.start_recording()
                    self._send_json(200, {"status": "recording"})
                except Exception as e:
                    self._send_json(500, {"error": str(e)})
                return

            if self.path == "/api/voice/stop":
                try:
                    stt = get_stt_fn()
                    if stt is None:
                        self._send_json(500, {"error": "STT not initialized."})
                        return
                    lang = body.get("language", "auto")
                    task = "translate" if body.get("to_english", True) else "transcribe"
                    text, det_lang, prob, elapsed = stt.stop_and_transcribe(language=lang, task=task)
                    self._send_json(200, {
                        "text": text,
                        "language": det_lang,
                        "prob": prob,
                        "elapsed": elapsed,
                    })
                except Exception as e:
                    self._send_json(500, {"error": str(e)})
                return

            if self.path == "/api/translate":
                try:
                    tr = get_translator_fn()
                    if tr is None:
                        self._send_json(500, {"error": "Offline translator missing. Run: pip install argostranslate"})
                        return
                    text = str(body.get("text", ""))
                    from_code = str(body.get("from_code", "en"))
                    to_code = str(body.get("to_code", "ur"))
                    translated, elapsed = tr.translate(text, from_code=from_code, to_code=to_code)
                    self._send_json(200, {"translated": translated, "elapsed": elapsed})
                except Exception as e:
                    self._send_json(500, {"error": str(e)})
                return

            if self.path == "/api/tts":
                try:
                    tts = get_tts_fn()
                    if tts is None:
                        self._send_json(500, {"error": "Offline TTS missing. Run: pip install piper-tts"})
                        return
                    text = str(body.get("text", ""))
                    lang = str(body.get("lang", "en"))
                    wav_bytes, elapsed = tts.synthesize_wav_bytes(text, lang=lang)
                    if not wav_bytes:
                        self._send_json(400, {"error": "Empty text for TTS."})
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(wav_bytes)))
                    self.send_header("X-TTS-Time", f"{elapsed:.3f}")
                    self.end_headers()
                    self.wfile.write(wav_bytes)
                except Exception as e:
                    self._send_json(500, {"error": str(e)})
                return

            if self.path == "/api/chat":
                prompt = str(body.get("prompt", "")).strip()
                grade = str(body.get("grade", safe_default_grade))
                history = body.get("history") if isinstance(body.get("history"), list) else []
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    for item in _invoke_stream_generator(stream_generator_fn, prompt, grade, history):
                        msg = f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(msg)
                        self.wfile.flush()
                except Exception as e:
                    err = f"data: {json.dumps({'error': str(e)})}\n\n".encode("utf-8")
                    self.wfile.write(err)
                    self.wfile.flush()
                return

            self.send_error(404)

    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print("=" * 68)
    print(f"  Edge-STEM ChatGPT-Style Web UI running at: {url}")
    print("  Open this URL in VS Code Simple Browser or any browser!")
    print("  Features: Grade 1-9 Adaptive Tutor + Chat History + اردو Toggle + STT/TTS")
    print("  Press Ctrl+C in terminal to stop.")
    print("=" * 68)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nWeb server stopped.")
    finally:
        server.server_close()
