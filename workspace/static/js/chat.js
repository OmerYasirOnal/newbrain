window._copyCode = function(btn) {
  const codeId = btn.dataset.codeId;
  const el = document.getElementById(codeId);
  if (!el) return;
  navigator.clipboard.writeText(el.textContent).then(() => {
    btn.textContent = 'Kopyalandi!';
    btn.classList.add('copied');
    setTimeout(() => { btn.textContent = 'Kopyala'; btn.classList.remove('copied'); }, 2000);
  });
};

export class ChatSystem {
  constructor(avatarManager) {
    this.avatarManager = avatarManager;
    this.ws = null;
    this.activeBrain = null;
    this.muted = false;
    this.messages = document.getElementById('chatMessages');
    this.input = document.getElementById('chatInput');
    this.sendBtn = document.getElementById('sendBtn');
    this.statusEl = document.getElementById('statusIndicator');
    this.claudeFocusEl = document.getElementById('claudeFocus');
    this.ollamaFocusEl = document.getElementById('ollamaFocus');
    this.protoFocusEl = document.getElementById('protoFocus');
    this._audioCtx = null;

    this.sendBtn.addEventListener('click', () => this.send());
    this.input.addEventListener('keydown', e => {
      if (e.key === 'Enter') this.send();
    });

    const muteBtn = document.getElementById('muteBtn');
    if (muteBtn) {
      muteBtn.addEventListener('click', () => {
        this.muted = !this.muted;
        muteBtn.innerHTML = this.muted ? '&#128263;' : '&#128266;';
        muteBtn.style.borderColor = this.muted ? 'rgba(255,107,107,0.4)' : 'rgba(255,255,255,0.08)';
        if (this.muted) speechSynthesis.cancel();
      });
    }

    this._chatHistory = [];
    this._connect();
    this._loadHistory();
  }

  _saveHistory() {
    try {
      const toSave = this._chatHistory.slice(-100);
      localStorage.setItem('newbrain_chat_history', JSON.stringify(toSave));
    } catch (_) {}
  }

  _loadHistory() {
    try {
      const saved = localStorage.getItem('newbrain_chat_history');
      if (saved) this._chatHistory = JSON.parse(saved);
    } catch (_) {
      this._chatHistory = [];
    }
  }

  restoreHistory() {
    if (!this._chatHistory.length) return;
    for (const msg of this._chatHistory.slice(-20)) {
      this._addMessage(msg.text, msg.type, msg.agent, true);
    }
  }

  _connect() {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    this.ws = new WebSocket(`${proto}//${location.host}/ws/chat`);

    this.ws.onopen = () => {
      if (this.statusEl) {
        this.statusEl.textContent = 'Bagli';
        this.statusEl.style.color = '#7bed9f';
      }
      const connEl = document.getElementById('sidebarConnection');
      if (connEl) connEl.textContent = 'Bagli';
    };
    this.ws.onclose = () => {
      if (this.statusEl) {
        this.statusEl.textContent = 'Baglanti kesildi';
        this.statusEl.style.color = '#ff6b6b';
      }
      const connEl = document.getElementById('sidebarConnection');
      if (connEl) connEl.textContent = 'Kesik';
      setTimeout(() => this._connect(), 3000);
    };
    this.ws.onmessage = e => {
      let data;
      try { data = JSON.parse(e.data); } catch (_) { return; }
      if (data.type === 'thinking') {
        this._addMessage('', 'thinking');
        this.avatarManager.setSpeaking(data.brain, true);
        const agentLabel = data.agent_name || 'Dusunuyor';
        this._updateFocus(data.brain, agentLabel + '...');
        this.avatarManager.setThought(data.brain, agentLabel + ' modunda analiz ediyor...');
      } else if (data.type === 'token') {
        this._removeThinking();
        let row = document.getElementById('stream-row-temp');
        if (!row) {
          row = document.createElement('div');
          row.id = 'stream-row-temp';
          row.className = 'chat-msg-row ai';
          const bubble = document.createElement('div');
          bubble.className = 'chat-msg ai';
          bubble.id = 'stream-bubble-temp';
          row.appendChild(bubble);
          this.messages.appendChild(row);
        }
        const b = document.getElementById('stream-bubble-temp');
        if (b) b.textContent = data.text || '';
        this.messages.scrollTop = this.messages.scrollHeight;
      } else if (data.type === 'reply') {
        this._removeThinking();
        document.getElementById('stream-row-temp')?.remove();
        this._addMessage(data.text, 'ai', data.agent_name);
        this.avatarManager.setSpeaking(data.brain, false);
        this._speak(data.text);
        const shortThought = data.text.length > 40 ? data.text.substring(0, 40) + '...' : data.text;
        this.avatarManager.setThought(data.brain, shortThought);
        this._updateFocus(data.brain, data.agent_name || 'Hazir');
        setTimeout(() => this.avatarManager.setThought(data.brain, ''), 8000);
      } else if (data.type === 'chain_step') {
        let label = data.label || `${data.agent_name || data.agent || ''}${data.phase === 'start' ? '...' : ''}`;
        if (data.phase === 'done' && data.duration_ms != null) {
          label = `${data.agent_name || ''} tamamlandi (${data.duration_ms} ms)`;
          if (data.preview) label += '\n' + String(data.preview).slice(0, 160);
        }
        if (label) this._addMessage(label, 'chain', data.agent_name);
        if (this.avatarManager.setChainAgent) {
          this.avatarManager.setChainAgent(data.agent, data.phase);
        }
      } else if (data.type === 'error') {
        this._removeThinking();
        this._addMessage('Hata: ' + data.text, 'ai');
        if (this.activeBrain) this.avatarManager.setSpeaking(this.activeBrain, false);
      }
    };
  }

  open(brainId) {
    this.activeBrain = brainId;
    this.input.focus();
  }

  send() {
    let text = this.input.value.trim();
    if (!text) return;
    if (!this.activeBrain) this.activeBrain = 'ollama';

    let useChain = false;
    const lowStart = text.toLowerCase();
    if (lowStart.startsWith('/zincir ') || lowStart.startsWith('/chain ')) {
      useChain = true;
      text = text.split(/\s+/).slice(1).join(' ').trim();
    }
    const men = text.match(/^@(claude|qwen|proto|ollama)\s+/i);
    if (men) {
      const map = { claude: 'claude', qwen: 'ollama', ollama: 'ollama', proto: 'proto' };
      const b = map[men[1].toLowerCase()];
      this.activeBrain = b;
      const nav = document.querySelector(`.nav-item[data-brain="${b}"]`);
      if (nav) nav.click();
      text = text.slice(men[0].length).trim();
    }

    this.input.value = '';

    const welcomeScreen = document.getElementById('welcomeScreen');
    if (welcomeScreen && !welcomeScreen.classList.contains('hidden')) {
      welcomeScreen.classList.add('hidden');
      this.messages.classList.remove('hidden');
    }

    this._addMessage(text, 'user');

    if (text === '/temizle') {
      this.messages.innerHTML = '';
      this._chatHistory = [];
      this._saveHistory();
      return;
    }
    if (text === '/rag') {
      const ragPanel = document.getElementById('ragPanel');
      if (ragPanel) ragPanel.classList.toggle('hidden');
      return;
    }
    if (text.startsWith('/resim ') || text.startsWith('/image ')) {
      this._generateImage(text.replace(/^\/(resim|image)\s+/, ''));
      return;
    }

    const projectId = (() => {
      try { return localStorage.getItem('newbrain_project') || undefined; } catch (_) { return undefined; }
    })();
    const wsPayload = {
      brain: this.activeBrain,
      message: text,
      chain: useChain && this.activeBrain === 'ollama',
      project_id: projectId,
    };
    if (this.activeBrain === 'proto') wsPayload.stream = true;

    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(wsPayload));
    } else {
      fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          brain: this.activeBrain,
          message: text,
          project_id: projectId,
          chain: useChain && this.activeBrain === 'ollama',
        }),
      })
        .then(r => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.json();
        })
        .then(data => {
          if (data.error) {
            this._addMessage('Hata: ' + data.error, 'ai');
          } else {
            this._addMessage(data.reply, 'ai', data.agent_name);
          }
        })
        .catch(err => {
          this._addMessage('Baglanti hatasi: ' + err.message, 'ai');
        });
    }
  }

  async _generateImage(prompt) {
    this._addMessage('', 'thinking');
    this._updateFocus(this.activeBrain, 'Resim uretiyor...');
    this.avatarManager.setThought(this.activeBrain, 'Resim: ' + prompt.substring(0, 30));

    try {
      const res = await fetch('/api/generate-image', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, width: 512, height: 512 }),
      });
      const data = await res.json();
      this._removeThinking();

      if (data.error) {
        this._addMessage('Resim uretme hatasi: ' + data.error, 'ai');
      } else if (data.image_base64) {
        this._addImageMessage(data.image_base64, prompt, data.backend);
      } else if (data.description) {
        this._addMessage(data.description, 'ai');
      }
    } catch (e) {
      this._removeThinking();
      this._addMessage('Resim uretme hatasi: ' + e.message, 'ai');
    }
    this._updateFocus(this.activeBrain, 'Hazir');
    this.avatarManager.setThought(this.activeBrain, '');
  }

  _addImageMessage(base64Data, prompt, backend) {
    const { letter, variant } = this._avatarMeta('ai');
    const row = document.createElement('div');
    row.className = 'chat-msg-row ai';

    const avatar = document.createElement('div');
    avatar.className = `msg-avatar ${variant}`;
    avatar.textContent = letter;

    const col = document.createElement('div');
    col.className = 'chat-msg-col';

    const badge = document.createElement('div');
    badge.className = 'agent-badge';
    badge.textContent = 'Gorsel - ' + backend;
    col.appendChild(badge);

    const imgWrap = document.createElement('div');
    imgWrap.className = 'chat-msg ai';
    imgWrap.style.padding = '4px';
    const img = document.createElement('img');
    img.src = `data:image/png;base64,${base64Data}`;
    img.alt = prompt;
    img.style.cssText = 'max-width:100%;border-radius:8px;display:block;';
    imgWrap.appendChild(img);
    col.appendChild(imgWrap);

    const caption = document.createElement('div');
    caption.className = 'chat-msg-time';
    caption.textContent = prompt;
    col.appendChild(caption);

    row.appendChild(avatar);
    row.appendChild(col);
    this.messages.appendChild(row);
    this.messages.scrollTop = this.messages.scrollHeight;
    if (!this.muted) this._playIncomingTone();
  }

  _avatarMeta(type) {
    if (type === 'user') return { letter: 'Y', variant: 'user' };
    if (type === 'chain') return { letter: String.fromCharCode(0x21bb), variant: 'ai-ollama' };
    const brain = this.activeBrain || 'ollama';
    if (brain === 'claude') return { letter: 'C', variant: 'ai-claude' };
    if (brain === 'ollama') return { letter: 'Q', variant: 'ai-ollama' };
    return { letter: 'P', variant: 'ai-proto' };
  }

  _renderMarkdown(text) {
    let html = text
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

    const codeId = 'cb_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6);
    let codeIdx = 0;
    html = html.replace(/```(\w*)\n([\s\S]*?)```/g, (_m, lang, code) => {
      const langLabel = lang ? `<span class="code-lang">${lang}</span>` : '';
      const id = codeId + '_' + (codeIdx++);
      return `<div class="code-block">${langLabel}<button class="code-copy-btn" data-code-id="${id}" onclick="window._copyCode(this)">Kopyala</button><pre><code id="${id}">${code.trim()}</code></pre></div>`;
    });

    html = html.replace(/`([^`]+?)`/g, '<code class="inline-code">$1</code>');
    html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/\*(.+?)\*/g, '<em>$1</em>');
    html = html.replace(/^### (.+)$/gm, '<h4 class="md-h">$1</h4>');
    html = html.replace(/^## (.+)$/gm, '<h3 class="md-h">$1</h3>');
    html = html.replace(/^# (.+)$/gm, '<h2 class="md-h">$1</h2>');
    html = html.replace(/^[-*] (.+)$/gm, '<li>$1</li>');
    html = html.replace(/(<li>.*<\/li>)/gs, '<ul class="md-list">$1</ul>');
    html = html.replace(/\n/g, '<br>');

    return html;
  }

  _appendParsedContent(el, text) {
    el.innerHTML = this._renderMarkdown(text);
  }

  _formatTime(d) {
    const h = d.getHours().toString().padStart(2, '0');
    const m = d.getMinutes().toString().padStart(2, '0');
    return `${h}:${m}`;
  }

  _makeQuickActions() {
    const wrap = document.createElement('div');
    wrap.className = 'chat-quick-actions';
    const labels = ['Devam et', 'Acikla', 'Kod yaz', 'Ozet cikar'];
    for (const label of labels) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'chat-chip';
      btn.textContent = label;
      btn.addEventListener('click', () => {
        if (!this.activeBrain) return;
        this.input.value = label;
        this.send();
      });
      wrap.appendChild(btn);
    }
    return wrap;
  }

  _playIncomingTone() {
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      if (!this._audioCtx) this._audioCtx = new Ctx();
      const ctx = this._audioCtx;
      if (ctx.state === 'suspended') ctx.resume();

      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.type = 'sine';
      osc.frequency.value = 880;

      const t = ctx.currentTime;
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(0.05, t + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.1);
      osc.start(t);
      osc.stop(t + 0.12);
    } catch (_) {}
  }

  _updateFocus(brain, text) {
    if (brain === 'claude' && this.claudeFocusEl) this.claudeFocusEl.textContent = text;
    if (brain === 'ollama' && this.ollamaFocusEl) this.ollamaFocusEl.textContent = text;
    if (brain === 'proto' && this.protoFocusEl) this.protoFocusEl.textContent = text;
    if (this.avatarManager.setFocus) {
      this.avatarManager.setFocus(brain, text);
    }
  }

  _addMessage(text, type, agentName, isRestore = false) {
    if (!isRestore && type !== 'thinking' && type !== 'chain' && text) {
      this._chatHistory.push({ text, type, agent: agentName || '', time: Date.now() });
      this._saveHistory();
    }
    const { letter, variant } = this._avatarMeta(type);

    const row = document.createElement('div');
    row.className = `chat-msg-row ${type}`;

    const avatar = document.createElement('div');
    avatar.className = `msg-avatar ${variant}`;
    avatar.setAttribute('aria-hidden', 'true');
    avatar.textContent = letter;

    const col = document.createElement('div');
    col.className = 'chat-msg-col';

    const bubble = document.createElement('div');
    bubble.className = `chat-msg ${type}`;

    if (type === 'thinking') {
      const dots = document.createElement('div');
      dots.className = 'typing-dots';
      for (let i = 0; i < 3; i++) dots.appendChild(document.createElement('span'));
      bubble.appendChild(dots);
    } else {
      this._appendParsedContent(bubble, text);
    }

    const timeEl = document.createElement('div');
    timeEl.className = 'chat-msg-time';
    timeEl.textContent = this._formatTime(new Date());

    col.appendChild(bubble);
    col.appendChild(timeEl);

    if (text && (type === 'user' || type === 'ai')) {
      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'msg-copy-btn';
      copyBtn.textContent = 'Kopyala';
      copyBtn.addEventListener('click', () => {
        navigator.clipboard.writeText(text).then(() => {
          copyBtn.textContent = 'OK';
          setTimeout(() => { copyBtn.textContent = 'Kopyala'; }, 1500);
        });
      });
      col.appendChild(copyBtn);
    }

    const isAiReply = type === 'ai' && !String(text).startsWith('Hata:');
    if (isAiReply) {
      if (agentName) {
        const badge = document.createElement('div');
        badge.className = 'agent-badge';
        badge.textContent = agentName;
        col.insertBefore(badge, bubble);
      }
      col.appendChild(this._makeQuickActions());
      if (!this.muted) this._playIncomingTone();
    }

    if (type === 'user') {
      row.appendChild(col);
      row.appendChild(avatar);
    } else {
      row.appendChild(avatar);
      row.appendChild(col);
    }

    this.messages.appendChild(row);
    this.messages.scrollTop = this.messages.scrollHeight;
  }

  _removeThinking() {
    const thinking = this.messages.querySelector('.chat-msg-row.thinking');
    if (thinking) thinking.remove();
  }

  _speak(text) {
    if (this.muted) return;
    if ('speechSynthesis' in window && text.length < 200) {
      const u = new SpeechSynthesisUtterance(text);
      u.lang = 'tr-TR';
      u.rate = 1.1;
      u.volume = 0.5;
      speechSynthesis.speak(u);
    }
  }
}
