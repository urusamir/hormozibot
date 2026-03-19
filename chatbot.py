import os
import io
import json
import base64
from pathlib import Path
from PIL import Image as PILImage
from flask import Flask, request, jsonify, Response, stream_with_context
from dotenv import load_dotenv
from pinecone import Pinecone
import google.generativeai as genai
import anthropic

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_API_KEY   = os.getenv("GEMINI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
INDEX_NAME       = "alexhormozi"
EMBEDDING_MODEL  = "models/gemini-embedding-2-preview"
CLAUDE_MODEL     = "claude-opus-4-6"
TOP_K            = 5

genai.configure(api_key=GEMINI_API_KEY)
pc    = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)
claude = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

app = Flask(__name__)

def embed_query(text):
    result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=text,
        task_type="RETRIEVAL_QUERY"
    )
    return result["embedding"]

def search_pinecone(query_embedding, top_k=TOP_K):
    results = index.query(vector=query_embedding, top_k=top_k, include_metadata=True)
    return results["matches"]

def image_to_base64(image_path):
    try:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        return None

@app.route("/")
def home():
    return HTML_PAGE

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    question = data.get("question", "").strip()
    history  = data.get("history", [])

    if not question:
        return jsonify({"error": "No question provided"}), 400

    # Embed the question and retrieve relevant pages
    query_embedding = embed_query(question)
    matches = search_pinecone(query_embedding)

    # Build context from retrieved pages
    context_parts = []
    sources = []
    for match in matches:
        meta = match["metadata"]
        context_parts.append(
            f"[Source: {meta['source']}, Page {meta['page_num']}]\n{meta['text']}"
        )
        sources.append({
            "source": meta["source"],
            "page_num": meta["page_num"],
            "image_path": meta.get("image_path", ""),
            "score": round(match["score"], 3)
        })

    context = "\n\n---\n\n".join(context_parts)

    system_prompt = """You are an expert on Alex Hormozi's books: 100M Offers, 100M Leads, and 100M Money Models.

CRITICAL RULES:
1. Answer directly and confidently. Never open with "Based on the context...", "While the specific text...", "From the retrieved pages...", or any meta-commentary. Just answer.
2. NEVER draw ASCII art, text diagrams, pyramids, tables made of slashes, or any attempt to visually recreate a diagram using characters. It always looks broken and messy.
3. When asked about a diagram, chart, framework, or visual: describe it clearly in plain text (what it shows, its layers/components, what each part means). Then tell the user the actual page image is shown in the Sources below.
4. Reference book title and page number naturally within your answer where helpful.
5. If the context doesn't contain enough to answer fully, add a short note at the very END under "---". Never put disclaimers at the start.

Context from the books:
""" + context

    # Build messages including history
    messages = []
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": question})

    def generate():
        # First send the sources as a JSON header
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

        # Stream Claude's response
        with claude.messages.stream(
            model=CLAUDE_MODEL,
            max_tokens=1500,
            system=system_prompt,
            messages=messages
        ) as stream:
            for text in stream.text_stream:
                yield f"data: {json.dumps({'type': 'text', 'text': text})}\n\n"

        yield "data: [DONE]\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream")

@app.route("/thumb")
def serve_thumb():
    path = request.args.get("path", "")
    if not path or not os.path.exists(path):
        return "Not found", 404
    try:
        img = PILImage.open(path)
        img.thumbnail((240, 160))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        buf.seek(0)
        return Response(buf.getvalue(), mimetype="image/jpeg")
    except Exception:
        return "Error", 500

@app.route("/image")
def serve_image():
    path = request.args.get("path", "")
    if not path or not os.path.exists(path):
        return "Not found", 404
    b64 = image_to_base64(path)
    if not b64:
        return "Error", 500
    return jsonify({"image": b64})

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>HormoziBot</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background: #07070f;
    color: #e2e2f0;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  /* ── HEADER ── */
  header {
    background: #0e0e1a;
    border-bottom: 1px solid #1e1e30;
    padding: 0 20px;
    height: 58px;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-shrink: 0;
    z-index: 10;
  }
  .header-left { display: flex; align-items: center; gap: 10px; }
  .bot-avatars { display: flex; }
  .bot-avatar {
    width: 34px; height: 34px; border-radius: 50%;
    border: 2px solid #0e0e1a;
    display: flex; align-items: center; justify-content: center;
    font-size: 15px; font-weight: 700; color: #fff; flex-shrink: 0;
  }
  .bot-avatar:nth-child(1) { background: linear-gradient(135deg,#e05c20,#c23b00); z-index:2; margin-right:-10px; }
  .bot-avatar:nth-child(2) { background: linear-gradient(135deg,#2c2c4a,#1a1a30); z-index:1; }
  .header-title { font-size: 16px; font-weight: 600; color: #fff; margin-left: 14px; }
  .header-right { margin-left: auto; display: flex; align-items: center; gap: 6px; }
  .hdr-btn {
    background: #1a1a2e; border: 1px solid #2a2a42; color: #8888aa;
    border-radius: 8px; padding: 6px 10px; font-size: 12px; cursor: pointer;
    display: flex; align-items: center; gap: 5px; transition: all .15s;
    white-space: nowrap;
  }
  .hdr-btn:hover { background: #22223a; color: #ccc; }
  .hdr-btn.new { background: #1e1e35; color: #aaaacc; font-weight: 500; }
  .hdr-icon { width: 30px; height: 30px; border-radius: 8px; border: 1px solid #2a2a42;
              background: #1a1a2e; color: #666; display: flex; align-items: center;
              justify-content: center; cursor: pointer; transition: all .15s; font-size: 13px; }
  .hdr-icon:hover { background: #22223a; color: #ccc; }
  .hdr-close { width: 30px; height: 30px; border-radius: 50%; background: #2a2a3e;
               color: #888; display: flex; align-items: center; justify-content: center;
               cursor: pointer; font-size: 14px; margin-left: 4px; }

  /* ── CHAT ── */
  #chat-wrap { flex: 1; overflow-y: auto; padding: 28px 0; scroll-behavior: smooth; }
  #chat-wrap::-webkit-scrollbar { width: 4px; }
  #chat-wrap::-webkit-scrollbar-thumb { background: #2a2a42; border-radius: 2px; }

  #chat-inner {
    max-width: 780px; width: 100%; margin: 0 auto;
    padding: 0 20px;
    display: flex; flex-direction: column; gap: 24px;
  }

  /* ── WELCOME ── */
  .welcome {
    text-align: center; padding: 80px 20px 40px;
    display: flex; flex-direction: column; align-items: center; gap: 14px;
  }
  .welcome-icon {
    width: 64px; height: 64px; border-radius: 18px;
    background: linear-gradient(135deg,#e05c20,#c23b00);
    display: flex; align-items: center; justify-content: center; font-size: 28px;
  }
  .welcome h2 { font-size: 22px; font-weight: 700; color: #fff; }
  .welcome p  { font-size: 14px; color: #666; max-width: 400px; line-height: 1.6; }
  .pill-row { display: flex; gap: 8px; flex-wrap: wrap; justify-content: center; margin-top: 4px; }
  .pill {
    background: #141428; border: 1px solid #2a2a42; border-radius: 20px;
    padding: 6px 14px; font-size: 12px; color: #8888bb; cursor: pointer;
    transition: all .15s;
  }
  .pill:hover { border-color: #e05c20; color: #e8834a; }

  /* ── MESSAGES ── */
  .msg-row { display: flex; gap: 12px; align-items: flex-start; }
  .msg-row.user { flex-direction: row-reverse; }

  .msg-avatar {
    width: 36px; height: 36px; border-radius: 50%; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    font-size: 14px; font-weight: 700;
  }
  .msg-avatar.bot  { background: linear-gradient(135deg,#e05c20,#9b3000); color:#fff; }
  .msg-avatar.user { background: linear-gradient(135deg,#3a3a5c,#22223a); color:#aaa;
                     font-size: 16px; }

  .msg-body { display: flex; flex-direction: column; gap: 8px; max-width: 72%; }
  .msg-row.user .msg-body { align-items: flex-end; }

  .bubble {
    padding: 13px 16px; border-radius: 18px;
    font-size: 14px; line-height: 1.65;
  }
  .bubble.bot {
    background: #121220; border: 1px solid #1e1e32;
    border-top-left-radius: 4px; color: #d8d8f0;
  }
  .bubble.user {
    background: linear-gradient(135deg, #3a5fe0, #6b3fbb);
    border-top-right-radius: 4px; color: #fff;
  }
  .bubble.user .ts { color: rgba(255,255,255,.45); font-size: 11px;
                     text-align: right; margin-top: 4px; }

  /* formatted bot response */
  .bubble.bot p   { margin-bottom: 10px; }
  .bubble.bot p:last-child { margin-bottom: 0; }
  .bubble.bot strong { color: #fff; font-weight: 600; }
  .bubble.bot em { color: #aac; font-style: italic; }

  .num-list { list-style: none; display: flex; flex-direction: column; gap: 10px;
              margin: 8px 0; }
  .num-list li { display: flex; gap: 10px; align-items: flex-start; }
  .num-badge {
    min-width: 24px; height: 24px; border-radius: 50%;
    background: linear-gradient(135deg,#3a5fe0,#5a3fcc);
    color: #fff; font-size: 12px; font-weight: 700;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
    margin-top: 1px;
  }
  .num-list li span { flex: 1; font-size: 14px; line-height: 1.6; }

  /* typing cursor */
  .typing-cursor::after { content: '▋'; animation: blink .7s infinite; }
  @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0} }

  /* ── SOURCES ── */
  .sources-block { margin-left: 48px; }
  .sources-label {
    font-size: 11px; font-weight: 600; letter-spacing: .08em;
    color: #44446a; text-transform: uppercase; margin-bottom: 8px;
  }
  .source-thumbs { display: flex; gap: 10px; flex-wrap: wrap; }
  .source-thumb {
    width: 120px; border-radius: 10px; overflow: hidden; cursor: pointer;
    border: 2px solid #1e1e32; transition: border-color .2s, transform .15s;
    flex-shrink: 0; background: #0e0e1a;
  }
  .source-thumb:hover { border-color: #e05c20; transform: translateY(-2px); }
  .source-thumb img { width: 100%; height: 80px; object-fit: cover; display: block; }
  .source-thumb-label {
    padding: 5px 7px; font-size: 10px; color: #666; line-height: 1.3;
    background: #0e0e1a;
  }
  .source-thumb-label strong { display: block; color: #999; }

  /* ── INPUT ── */
  #input-area {
    background: #0e0e1a; border-top: 1px solid #1a1a2c;
    padding: 14px 20px 18px; flex-shrink: 0;
  }
  #input-wrap {
    max-width: 780px; margin: 0 auto;
    background: #141428; border: 1px solid #2a2a44; border-radius: 16px;
    display: flex; align-items: flex-end; padding: 10px 12px 10px 16px; gap: 8px;
    transition: border-color .2s;
  }
  #input-wrap:focus-within { border-color: #3a3a60; }
  #question {
    flex: 1; background: transparent; border: none; outline: none;
    color: #e2e2f0; font-size: 14px; resize: none; line-height: 1.5;
    font-family: inherit; max-height: 120px; padding: 2px 0;
  }
  #question::placeholder { color: #44445a; }
  #send-btn {
    width: 34px; height: 34px; border-radius: 10px; border: none; flex-shrink: 0;
    background: linear-gradient(135deg,#3a5fe0,#6b3fbb);
    color: #fff; cursor: pointer; display: flex; align-items: center;
    justify-content: center; transition: opacity .2s;
  }
  #send-btn:hover { opacity: .85; }
  #send-btn:disabled { opacity: .3; cursor: not-allowed; }
  #send-btn svg { width: 16px; height: 16px; }

  /* ── MODAL ── */
  .modal-overlay {
    display: none; position: fixed; inset: 0;
    background: rgba(0,0,0,.88); z-index: 200;
    align-items: center; justify-content: center;
  }
  .modal-overlay.open { display: flex; }
  .modal-box {
    background: #0e0e1a; border: 1px solid #2a2a42; border-radius: 18px;
    max-width: min(860px, 92vw); max-height: 90vh;
    overflow: auto; padding: 18px; position: relative;
  }
  .modal-box img { max-width: 100%; border-radius: 10px; display: block; }
  .modal-header { display: flex; justify-content: space-between; align-items: center;
                  margin-bottom: 12px; }
  .modal-header span { font-size: 13px; color: #666; }
  .modal-close-btn {
    width: 28px; height: 28px; border-radius: 50%; background: #1e1e32;
    border: none; color: #888; cursor: pointer; font-size: 14px;
    display: flex; align-items: center; justify-content: center;
  }
</style>
</head>
<body>

<!-- HEADER -->
<header>
  <div class="header-left">
    <div class="bot-avatars">
      <div class="bot-avatar">AH</div>
      <div class="bot-avatar" style="font-size:18px;">📚</div>
    </div>
    <span class="header-title">HormoziBot</span>
  </div>
  <div class="header-right">
    <div class="hdr-icon" title="Search">
      <svg viewBox="0 0 20 20" fill="none" width="14" height="14" stroke="currentColor" stroke-width="2">
        <circle cx="9" cy="9" r="6"/><path d="M15 15l3 3"/>
      </svg>
    </div>
    <div class="hdr-icon" title="Settings">
      <svg viewBox="0 0 20 20" fill="none" width="14" height="14" stroke="currentColor" stroke-width="2">
        <circle cx="10" cy="10" r="3"/>
        <path d="M10 2v2M10 16v2M2 10h2M16 10h2M4.22 4.22l1.42 1.42M14.36 14.36l1.42 1.42M4.22 15.78l1.42-1.42M14.36 5.64l1.42-1.42"/>
      </svg>
    </div>
    <button class="hdr-btn new" onclick="newChat()">+ New</button>
    <div class="hdr-icon" title="Copy">
      <svg viewBox="0 0 20 20" fill="none" width="14" height="14" stroke="currentColor" stroke-width="2">
        <rect x="8" y="8" width="10" height="10" rx="2"/><path d="M4 12H3a1 1 0 01-1-1V3a1 1 0 011-1h8a1 1 0 011 1v1"/>
      </svg>
    </div>
    <div class="hdr-icon" title="Download">
      <svg viewBox="0 0 20 20" fill="none" width="14" height="14" stroke="currentColor" stroke-width="2">
        <path d="M10 3v10M6 9l4 4 4-4"/><path d="M3 17h14"/>
      </svg>
    </div>
    <div class="hdr-icon" title="Share">
      <svg viewBox="0 0 20 20" fill="none" width="14" height="14" stroke="currentColor" stroke-width="2">
        <path d="M13 7l-3-3-3 3M10 4v9"/><path d="M5 11v5a1 1 0 001 1h8a1 1 0 001-1v-5"/>
      </svg>
    </div>
    <div class="hdr-close">✕</div>
  </div>
</header>

<!-- CHAT -->
<div id="chat-wrap">
  <div id="chat-inner">
    <div class="welcome" id="welcome">
      <div class="welcome-icon">📚</div>
      <h2>Ask me anything about Hormozi's books</h2>
      <p>I have deep knowledge of 100M Offers, 100M Leads, and 100M Money Models — including every diagram and framework.</p>
      <div class="pill-row">
        <div class="pill" onclick="ask('What is the value equation?')">Value equation</div>
        <div class="pill" onclick="ask('How do I get more leads?')">Getting leads</div>
        <div class="pill" onclick="ask('What are the 4 ways to grow a business?')">Growing a business</div>
        <div class="pill" onclick="ask('What is a grand slam offer?')">Grand slam offer</div>
      </div>
    </div>
  </div>
</div>

<!-- INPUT -->
<div id="input-area">
  <div id="input-wrap">
    <textarea id="question" rows="1" placeholder="Ask about any concept, framework, or diagram…"></textarea>
    <button id="send-btn" onclick="sendMessage()">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
        <path d="M5 12h14M13 6l6 6-6 6"/>
      </svg>
    </button>
  </div>
</div>

<!-- MODAL -->
<div class="modal-overlay" id="modal" onclick="closeModal(event)">
  <div class="modal-box">
    <div class="modal-header">
      <span id="modal-title"></span>
      <button class="modal-close-btn" onclick="document.getElementById('modal').classList.remove('open')">✕</button>
    </div>
    <img id="modal-img" src="" alt="Book page">
  </div>
</div>

<script>
  let chatHistory = [];

  // Auto-resize textarea
  const ta = document.getElementById('question');
  ta.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
  });
  ta.addEventListener('input', () => {
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight, 120) + 'px';
  });

  function ask(q) { ta.value = q; sendMessage(); }

  function newChat() {
    chatHistory = [];
    const inner = document.getElementById('chat-inner');
    inner.innerHTML = `<div class="welcome" id="welcome">
      <div class="welcome-icon">📚</div>
      <h2>Ask me anything about Hormozi's books</h2>
      <p>I have deep knowledge of 100M Offers, 100M Leads, and 100M Money Models — including every diagram and framework.</p>
      <div class="pill-row">
        <div class="pill" onclick="ask('What is the value equation?')">Value equation</div>
        <div class="pill" onclick="ask('How do I get more leads?')">Getting leads</div>
        <div class="pill" onclick="ask('What are the 4 ways to grow a business?')">Growing a business</div>
        <div class="pill" onclick="ask('What is a grand slam offer?')">Grand slam offer</div>
      </div></div>`;
  }

  function renderMarkdown(text) {
    const lines = text.split('\\n');
    let html = '';
    let inNumList = false;
    let numCounter = 0;

    for (let i = 0; i < lines.length; i++) {
      let line = lines[i];

      // headings: # ## ###
      const h3 = line.match(/^###\\s+(.+)/);
      const h2 = line.match(/^##\\s+(.+)/);
      const h1 = line.match(/^#\\s+(.+)/);
      if (h3) { if (inNumList) { html += '</ul>'; inNumList = false; numCounter = 0; } html += `<p style="font-size:14px;font-weight:700;color:#fff;margin:14px 0 6px">${formatInline(h3[1])}</p>`; continue; }
      if (h2) { if (inNumList) { html += '</ul>'; inNumList = false; numCounter = 0; } html += `<p style="font-size:15px;font-weight:700;color:#fff;margin:16px 0 6px">${formatInline(h2[1])}</p>`; continue; }
      if (h1) { if (inNumList) { html += '</ul>'; inNumList = false; numCounter = 0; } html += `<p style="font-size:16px;font-weight:700;color:#fff;margin:16px 0 8px">${formatInline(h1[1])}</p>`; continue; }

      // horizontal rule ---
      if (/^---+$/.test(line.trim())) {
        if (inNumList) { html += '</ul>'; inNumList = false; numCounter = 0; }
        html += '<hr style="border:none;border-top:1px solid #2a2a42;margin:14px 0">';
        continue;
      }

      // numbered list: "1. " or "1) "
      const numMatch = line.match(/^(\\d+)[.)\\s]\\s*(.+)/);
      if (numMatch) {
        if (!inNumList) { html += '<ul class="num-list">'; inNumList = true; }
        numCounter++;
        const content = formatInline(numMatch[2]);
        html += `<li><span class="num-badge">${numCounter}</span><span>${content}</span></li>`;
        continue;
      }
      if (inNumList) { html += '</ul>'; inNumList = false; numCounter = 0; }

      // bullet list
      if (/^[-*•]\\s/.test(line)) {
        html += `<p style="padding-left:16px;position:relative"><span style="position:absolute;left:0;color:#e05c20">•</span>${formatInline(line.replace(/^[-*•]\\s/,''))}</p>`;
        continue;
      }

      // blank line
      if (!line.trim()) { html += '<br>'; continue; }

      html += `<p>${formatInline(line)}</p>`;
    }
    if (inNumList) html += '</ul>';
    return html;
  }

  function formatInline(text) {
    return text
      .replace(/\\*\\*(.+?)\\*\\*/g, '<strong>$1</strong>')
      .replace(/\\*(.+?)\\*/g, '<em>$1</em>')
      .replace(/"(.+?)"/g, '"<em>$1</em>"');
  }

  function now() {
    return new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'});
  }

  function appendUserMsg(text) {
    const inner = document.getElementById('chat-inner');
    const welcome = inner.querySelector('.welcome');
    if (welcome) welcome.remove();

    const row = document.createElement('div');
    row.className = 'msg-row user';
    row.innerHTML = `
      <div class="msg-avatar user">👤</div>
      <div class="msg-body">
        <div class="bubble user">${escHtml(text)}<div class="ts">${now()}</div></div>
      </div>`;
    inner.appendChild(row);
    scrollBottom();
    return row;
  }

  function appendBotMsg() {
    const inner = document.getElementById('chat-inner');
    const row = document.createElement('div');
    row.className = 'msg-row';
    // Use a unique id so multiple messages never clash
    const bubbleId = 'bubble-' + Date.now();
    row.innerHTML = `
      <div class="msg-avatar bot">AH</div>
      <div class="msg-body">
        <div class="bubble bot typing-cursor" id="${bubbleId}"></div>
      </div>`;
    inner.appendChild(row);
    scrollBottom();
    return { bubble: document.getElementById(bubbleId), row };
  }

  function addSourceThumbs(sources, botRow) {
    if (!sources || !sources.length) return;
    const block = document.createElement('div');
    block.className = 'sources-block';
    block.innerHTML = '<div class="sources-label">Sources</div>';
    const thumbRow = document.createElement('div');
    thumbRow.className = 'source-thumbs';

    sources.forEach(s => {
      const thumb = document.createElement('div');
      thumb.className = 'source-thumb';
      const book = s.source
        .replace(/100M /g,'').replace(/ - Alex.*$/,'').replace(/\\.pdf$/,'')
        .replace(/_How.*$/,'').replace(/_-_.*$/,'').trim().replace(/_/g,' ');
      thumb.innerHTML = `
        <img src="/thumb?path=${encodeURIComponent(s.image_path)}" alt="Page ${s.page_num}" loading="lazy">
        <div class="source-thumb-label"><strong>${book}</strong>Page ${s.page_num}</div>`;
      thumb.onclick = () => showModal(s.image_path, s.source, s.page_num);
      thumbRow.appendChild(thumb);
    });

    block.appendChild(thumbRow);
    // Insert the sources block AFTER the entire bot message row in chat-inner
    botRow.after(block);
    scrollBottom();
  }

  async function showModal(path, source, pageNum) {
    const res  = await fetch(`/image?path=${encodeURIComponent(path)}`);
    const data = await res.json();
    document.getElementById('modal-img').src = `data:image/png;base64,${data.image}`;
    const book = source.replace(/\\.pdf$/,'').replace(/ - Alex.*$/,'').replace(/_How.*$/,'');
    document.getElementById('modal-title').textContent = `${book} — Page ${pageNum}`;
    document.getElementById('modal').classList.add('open');
  }

  function closeModal(e) {
    if (e.target.id === 'modal') document.getElementById('modal').classList.remove('open');
  }

  function scrollBottom() {
    const w = document.getElementById('chat-wrap');
    w.scrollTop = w.scrollHeight;
  }

  function escHtml(s) {
    return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  }

  async function sendMessage() {
    const question = ta.value.trim();
    if (!question) return;
    ta.value = ''; ta.style.height = 'auto';
    document.getElementById('send-btn').disabled = true;

    appendUserMsg(question);
    const { bubble, row: botRow } = appendBotMsg();

    try {
      const res = await fetch('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, history: chatHistory })
      });

      const reader  = res.body.getReader();
      const decoder = new TextDecoder();
      let fullText  = '';
      let sources   = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const lines = decoder.decode(value).split('\\n').filter(l => l.startsWith('data: '));
        for (const line of lines) {
          const payload = line.slice(6);
          if (payload === '[DONE]') break;
          const msg = JSON.parse(payload);
          if (msg.type === 'sources') { sources = msg.sources; }
          else if (msg.type === 'text') {
            fullText += msg.text;
            bubble.innerHTML = renderMarkdown(fullText);
            bubble.classList.add('typing-cursor');
            scrollBottom();
          }
        }
      }

      bubble.classList.remove('typing-cursor');
      bubble.innerHTML = renderMarkdown(fullText);

      // Insert sources BELOW the bot row in the main flow
      if (sources) addSourceThumbs(sources, botRow);

      chatHistory.push({ role: 'user',      content: question  });
      chatHistory.push({ role: 'assistant', content: fullText  });

    } catch (err) {
      bubble.classList.remove('typing-cursor');
      bubble.textContent = 'Error: ' + err.message;
    }

    document.getElementById('send-btn').disabled = false;
    ta.focus();
  }
</script>
</body>
</html>"""

if __name__ == "__main__":
    print("Starting Hormozi Books Chatbot...")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=False, port=5000)
