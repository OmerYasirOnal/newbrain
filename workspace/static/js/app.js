import * as THREE from 'three';
import { createScene } from './scene.js';
import { AvatarManager } from './avatar.js';
import { MindMap3D } from './mindmap3d.js';
import { ChatSystem } from './chat.js';
import { HUD } from './hud.js';

const {
  scene, camera, renderer, controls, composer,
  particles, particlesSlow, hologram, holographicScreens,
} = createScene();
const avatarManager = new AvatarManager(scene);
const mindMap = new MindMap3D(scene);
const chatSystem = new ChatSystem(avatarManager);
const hud = new HUD();

mindMap.load();
chatSystem.restoreHistory();

function refreshBackendStatus() {
  fetch('/api/backends/status')
    .then((r) => (r.ok ? r.json() : null))
    .then((s) => {
      if (!s) return;
      const cl = document.getElementById('claudeStatus');
      const oll = document.getElementById('ollamaStatus');
      const pr = document.getElementById('protoStatus');
      if (cl) {
        if (s.anthropic_configured) cl.textContent = 'API';
        else if (s.ollama_reachable) cl.textContent = 'Qwen koprusu';
        else cl.textContent = 'offline';
      }
      if (oll) {
        oll.textContent = s.ollama_reachable ? `${s.ollama_model_count} model` : 'kapali';
      }
      if (pr) {
        pr.textContent = s.proto_ready ? 'hazir' : 'ckpt yok';
      }
    })
    .catch(() => {});
}
refreshBackendStatus();
setInterval(refreshBackendStatus, 60000);

// ── DOM refs ──
const sidebar = document.getElementById('sidebar');
const welcomeScreen = document.getElementById('welcomeScreen');
const chatMessages = document.getElementById('chatMessages');
const toggleSidebarBtn = document.getElementById('toggleSidebar');
const navItems = document.querySelectorAll('.nav-item[data-brain]');
const navTools = document.querySelectorAll('.nav-tool[data-action]');
const capCards = document.querySelectorAll('.capability-card');
const suggestionChips = document.querySelectorAll('.suggestion-chip');
const mindmapControls = document.getElementById('mindmapControls');
const ragPanel = document.getElementById('ragPanel');
const settingsPanel = document.getElementById('settingsPanel');

// ── Sidebar toggle ──
const sidebarBackdrop = document.getElementById('sidebarBackdrop');
if (toggleSidebarBtn) {
  toggleSidebarBtn.addEventListener('click', () => {
    const isMobile = window.innerWidth <= 900;
    if (isMobile) {
      sidebar.classList.toggle('open');
      if (sidebarBackdrop) {
        sidebarBackdrop.classList.toggle('hidden', !sidebar.classList.contains('open'));
      }
    } else {
      sidebar.classList.toggle('collapsed');
    }
  });
}
if (sidebarBackdrop) {
  sidebarBackdrop.addEventListener('click', () => {
    sidebar.classList.remove('open');
    sidebarBackdrop.classList.add('hidden');
  });
  sidebarBackdrop.addEventListener('touchmove', (e) => {
    e.preventDefault();
    sidebar.classList.remove('open');
    sidebarBackdrop.classList.add('hidden');
  }, { passive: false });
}

// ── Mobil: sol kenardan kaydirarak sidebar ──
(function setupEdgeSwipeOpen() {
  const main = document.getElementById('mainContent');
  if (!main || !sidebar || !sidebarBackdrop) return;
  let touchStartX = 0;
  main.addEventListener('touchstart', (e) => {
    touchStartX = e.touches[0].clientX;
  }, { passive: true });
  main.addEventListener('touchend', (e) => {
    if (window.innerWidth > 900) return;
    const endX = e.changedTouches[0].clientX;
    const dx = endX - touchStartX;
    if (touchStartX < 28 && dx > 56) {
      sidebar.classList.add('open');
      sidebarBackdrop.classList.remove('hidden');
    }
  }, { passive: true });
})();

// ── Agent selection ──
navItems.forEach(item => {
  item.addEventListener('click', () => {
    navItems.forEach(n => n.classList.remove('active'));
    item.classList.add('active');
    const brain = item.dataset.brain;
    switchToChatMode(brain);
  });
});

const AGENT_NAMES = { claude: 'Claude', ollama: 'Qwen', proto: 'Proto' };
const AGENT_COLORS = { claude: '#7b68ee', ollama: '#ff8c42', proto: '#7bed9f' };

function updateAgentBadge(brain) {
  const badge = document.getElementById('activeAgentBadge');
  if (!badge) return;
  const dot = badge.querySelector('.agent-dot');
  const textNode = badge.querySelector('.agent-name-text');
  if (dot) dot.style.background = AGENT_COLORS[brain] || '#888';
  if (textNode) {
    textNode.textContent = AGENT_NAMES[brain] || brain;
  } else {
    const lastText = Array.from(badge.childNodes).find(n => n.nodeType === Node.TEXT_NODE);
    if (lastText) lastText.textContent = ' ' + (AGENT_NAMES[brain] || brain);
  }
  const modelSelect = document.getElementById('ollamaModelSelect');
  if (modelSelect) modelSelect.style.display = brain === 'ollama' ? '' : 'none';
}

function switchToChatMode(brain) {
  welcomeScreen.classList.add('hidden');
  chatMessages.classList.remove('hidden');
  chatSystem.open(brain);
  updateAgentBadge(brain);
  document.querySelectorAll('.chat-agent-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.brain === brain);
  });
}

function showWelcome() {
  welcomeScreen.classList.remove('hidden');
  chatMessages.classList.add('hidden');
}

// ── Capability cards ──
capCards.forEach(card => {
  card.addEventListener('click', () => {
    const brain = card.dataset.brain || 'ollama';
    const action = card.dataset.action;
    switchToChatMode(brain);

    const prompts = {
      ask: '',
      code: 'Python ile ',
      analyze: 'Su veriyi analiz et: ',
      create: 'Su konu hakkinda yaratici fikirler uret: ',
      image: '/resim ',
      plan: 'Su proje icin adim adim plan olustur: ',
    };

    const input = document.getElementById('chatInput');
    input.value = prompts[action] || '';
    input.focus();
  });
});

// ── Suggestion chips ──
suggestionChips.forEach(chip => {
  chip.addEventListener('click', () => {
    const text = chip.dataset.text;
    switchToChatMode('ollama');
    const input = document.getElementById('chatInput');
    input.value = text;
    chatSystem.send();
  });
});

// ── Tool navigation ──
const projectPanel = document.getElementById('projectPanel');

navTools.forEach(tool => {
  tool.addEventListener('click', () => {
    const action = tool.dataset.action;
    if (action === 'rag') toggleOverlay(ragPanel);
    else if (action === 'settings') toggleOverlay(settingsPanel);
    else if (action === 'projects') toggleOverlay(projectPanel);
    else if (action === 'image') {
      switchToChatMode('ollama');
      document.getElementById('chatInput').value = '/resim ';
      document.getElementById('chatInput').focus();
    }
    else if (action === 'mindmap') {
      mindmapControls.classList.toggle('hidden');
    }
  });
});

function toggleOverlay(panel) {
  if (!panel) return;
  const isHidden = panel.classList.contains('hidden');
  document.querySelectorAll('.overlay-panel').forEach(p => p.classList.add('hidden'));
  if (isHidden) {
    panel.classList.remove('hidden');
    if (panel === ragPanel) loadRagStats();
    if (panel === settingsPanel) loadSettings();
    if (panel === projectPanel) { renderProjects(); loadTasks(); }
  }
}

document.querySelectorAll('.close-overlay').forEach(btn => {
  btn.addEventListener('click', () => {
    btn.closest('.overlay-panel').classList.add('hidden');
  });
});

// ── RAG Panel ──
async function loadRagSources() {
  const el = document.getElementById('ragSourcesList');
  if (!el) return;
  try {
    const res = await fetch('/api/rag/sources');
    const data = await res.json();
    const rows = (data.sources || []).map(s =>
      `<div style="display:flex;justify-content:space-between;align-items:center;padding:4px 0;border-bottom:1px solid rgba(255,255,255,0.05);gap:6px;">
        <span style="overflow:hidden;text-overflow:ellipsis;flex:1;">${s.source} <small>(${s.chunk_count})</small></span>
        <button type="button" class="rag-src-del" data-src="${encodeURIComponent(s.source)}" style="font-size:9px;flex-shrink:0;">Sil</button>
      </div>`
    ).join('');
    el.innerHTML = rows || '<span style="color:#555;">Kaynak yok</span>';
    el.querySelectorAll('.rag-src-del').forEach(btn => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const src = decodeURIComponent(btn.dataset.src);
        if (!confirm('Bu kaynak silinsin mi?')) return;
        await fetch('/api/rag/source/' + encodeURIComponent(src), { method: 'DELETE' });
        loadRagStats();
        loadRagSources();
      });
    });
  } catch (_) {
    el.textContent = '—';
  }
}

async function loadRagStats() {
  try {
    const res = await fetch('/api/rag/stats');
    const data = await res.json();
    document.getElementById('ragStats').innerHTML =
      `Toplam parca: <strong>${data.total_chunks || 0}</strong><br>` +
      `Kaynak sayisi: <strong>${data.source_count || 0}</strong><br>` +
      `BM25 belge: <strong>${data.bm25_docs || 0}</strong><br>` +
      `Model: ${data.embedding_model || '-'}`;
    loadRagSources();
  } catch (_) {
    document.getElementById('ragStats').textContent = 'Baglanti hatasi';
  }
}

const ragAutoIngest = document.getElementById('ragAutoIngest');
if (ragAutoIngest) {
  ragAutoIngest.addEventListener('click', async () => {
    ragAutoIngest.textContent = 'Yukleniyor...';
    ragAutoIngest.disabled = true;
    try {
      const res = await fetch('/api/rag/auto-ingest', { method: 'POST' });
      const data = await res.json();
      ragAutoIngest.textContent = `${data.ingested_chunks} parca yuklendi`;
      loadRagStats();
    } catch (e) {
      ragAutoIngest.textContent = 'Hata: ' + e.message;
    }
    setTimeout(() => {
      ragAutoIngest.textContent = 'Proje Dosyalarini Yukle';
      ragAutoIngest.disabled = false;
    }, 3000);
  });
}

const ragClear = document.getElementById('ragClear');
if (ragClear) {
  ragClear.addEventListener('click', async () => {
    if (!confirm('Tum bilgi tabani silinecek, emin misin?')) return;
    await fetch('/api/rag/clear', { method: 'DELETE' });
    loadRagStats();
  });
}

const ragUploadBtn = document.getElementById('ragUploadBtn');
const ragFileInput = document.getElementById('ragFileInput');
if (ragUploadBtn && ragFileInput) {
  ragUploadBtn.addEventListener('click', () => ragFileInput.click());
  ragFileInput.addEventListener('change', async () => {
    const file = ragFileInput.files[0];
    if (!file) return;
    const formData = new FormData();
    formData.append('file', file);
    ragUploadBtn.textContent = 'Yukleniyor...';
    try {
      await fetch('/api/rag/upload', { method: 'POST', body: formData });
      ragUploadBtn.textContent = 'Yuklendi!';
      loadRagStats();
    } catch (e) {
      ragUploadBtn.textContent = 'Hata';
    }
    setTimeout(() => { ragUploadBtn.textContent = 'Dosya Yukle'; }, 2000);
  });
}

const ragSearchInput = document.getElementById('ragSearchInput');
if (ragSearchInput) {
  let searchTimeout;
  ragSearchInput.addEventListener('input', () => {
    clearTimeout(searchTimeout);
    searchTimeout = setTimeout(async () => {
      const q = ragSearchInput.value.trim();
      if (!q) { document.getElementById('ragResults').innerHTML = ''; return; }
      try {
        const useRerank = document.getElementById('ragUseRerank')?.checked !== false;
        const res = await fetch('/api/rag/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q, n_results: 5, use_rerank: useRerank }),
        });
        const data = await res.json();
        try {
          const hs = window.__newBrainHoloScreens;
          if (hs && hs[0]) hs[0].setContent('RAG\n' + q.slice(0, 40) + '\n---\n' + (data.results?.[0]?.text || '').slice(0, 200));
        } catch (_) {}
        const html = (data.results || []).map(r => {
          const method = r.method || 'hybrid';
          return `<div style="padding:8px;margin:4px 0;border-radius:8px;background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.04);">
            <div style="font-size:10px;color:#666;margin-bottom:4px;">[${r.source}] <span style="color:#00d2ff;">${method}</span> rel: ${r.relevance}</div>
            <div style="font-size:11px;color:#aaa;">${(r.text || '').substring(0, 200)}...</div>
          </div>`;
        }).join('');
        document.getElementById('ragResults').innerHTML = html || '<div style="color:#555;">Sonuc bulunamadi</div>';
      } catch (_) {}
    }, 500);
  });
}

// ── Settings Panel ──
async function loadSettings() {
  try {
    const pid = localStorage.getItem('newbrain_project') || '';
    const memUrl = pid ? `/api/memory?project_id=${encodeURIComponent(pid)}` : '/api/memory';
    const [modelsRes, memoryRes, ftRes, v3Res] = await Promise.all([
      fetch('/api/ollama/models'),
      fetch(memUrl),
      fetch('/api/finetune/status'),
      fetch('/api/train/proto-v3/job'),
    ]);
    const models = await modelsRes.json();
    const memory = await memoryRes.json();
    const ft = await ftRes.json();

    const sel = document.getElementById('settingsOllamaModel');
    sel.innerHTML = '';
    for (const m of (models.models || [])) {
      const opt = document.createElement('option');
      opt.value = m.name;
      opt.textContent = m.name;
      if (m.name === models.current) opt.selected = true;
      sel.appendChild(opt);
    }
    sel.onchange = async () => {
      await fetch('/api/ollama/switch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: sel.value }),
      });
    };

    document.getElementById('memoryInfo').innerHTML =
      `Toplam mesaj: ${memory.total_messages || 0}<br>` +
      `Tercihler: ${JSON.stringify(memory.preferences || {})}<br>` +
      `Profil: ${JSON.stringify(memory.profile || {})}`;

    document.getElementById('finetuneInfo').innerHTML =
      `Egitim verisi: ${ft.has_training_data ? 'Hazir' : 'Yok'}<br>` +
      `Adapterlar: ${(ft.adapters || []).join(', ') || 'Yok'}`;

    const job = ft.job || {};
    const jd = document.getElementById('finetuneJobDetail');
    if (jd) {
      jd.textContent = job.status && job.status !== 'idle'
        ? `Is: ${job.status}${job.model ? ' — ' + job.model : ''}${job.returncode != null ? ' (kod ' + job.returncode + ')' : ''}`
        : '';
    }
    const logBox = document.getElementById('finetuneLogBox');
    if (logBox && job.log_tail) logBox.textContent = job.log_tail;
    if (job.status === 'running') _startFinetunePolling();
    try {
      const v3 = await v3Res.json();
      const tv = document.getElementById('trainV3Job');
      if (tv) tv.textContent = v3.status && v3.status !== 'idle' ? `${v3.status}${v3.message ? ' — ' + v3.message : ''}` : 'Beklemede';
    } catch (_) {}
  } catch (_) {}
}

let _finetunePoll = null;
function _startFinetunePolling() {
  if (_finetunePoll) clearInterval(_finetunePoll);
  _finetunePoll = setInterval(async () => {
    try {
      const res = await fetch('/api/finetune/job');
      const j = await res.json();
      const jd = document.getElementById('finetuneJobDetail');
      if (jd && j.status && j.status !== 'idle') {
        jd.textContent = `Is: ${j.status}${j.message ? ' — ' + j.message : ''}${j.returncode != null ? ' (cikis ' + j.returncode + ')' : ''}`;
      }
      const logBox = document.getElementById('finetuneLogBox');
      if (logBox && j.log_tail) logBox.textContent = j.log_tail;
      if (j.status === 'done' || j.status === 'failed') {
        clearInterval(_finetunePoll);
        _finetunePoll = null;
        loadSettings();
        if (typeof hud !== 'undefined' && hud.toast) {
          hud.toast(j.status === 'done' ? 'Fine-tune tamamlandi' : 'Fine-tune basarisiz', j.status === 'done' ? 'success' : 'error');
        }
      }
    } catch (_) {}
  }, 2500);
}

document.getElementById('finetuneToggleLog')?.addEventListener('click', () => {
  const lb = document.getElementById('finetuneLogBox');
  if (!lb) return;
  lb.style.display = lb.style.display === 'none' ? 'block' : 'none';
});

const finetunePrep = document.getElementById('finetunePrep');
if (finetunePrep) {
  finetunePrep.addEventListener('click', async () => {
    finetunePrep.textContent = 'Hazirlaniyor...';
    finetunePrep.disabled = true;
    const hfMax = parseInt(document.getElementById('finetuneHfMax')?.value || '10000', 10);
    try {
      const res = await fetch('/api/finetune/prepare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ hf_max: hfMax }),
      });
      const data = await res.json();
      finetunePrep.textContent = data.returncode === 0 ? 'Hazir!' : 'Hata';
      loadSettings();
    } catch (e) {
      finetunePrep.textContent = 'Hata';
    }
    setTimeout(() => { finetunePrep.textContent = 'Egitim Verisi Hazirla'; finetunePrep.disabled = false; }, 3000);
  });
}

const finetuneStartBtn = document.getElementById('finetuneStartBtn');
if (finetuneStartBtn) {
  finetuneStartBtn.addEventListener('click', async () => {
    if (!confirm('LoRA egitimi baslasin mi? (mlx, uzun surebilir)')) return;
    finetuneStartBtn.disabled = true;
    const lrPow = parseFloat(document.getElementById('finetuneLr')?.value || '-5');
    const lr = Math.pow(10, lrPow);
    try {
      const res = await fetch('/api/finetune/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: document.getElementById('finetuneModel')?.value || 'mlx-community/Qwen2.5-7B-Instruct-4bit',
          epochs: parseInt(document.getElementById('finetuneEpochs')?.value || '3', 10),
          lr,
          batch_size: parseInt(document.getElementById('finetuneBatch')?.value || '4', 10),
        }),
      });
      const data = await res.json();
      if (res.status === 409) {
        alert('Zaten calisan bir egitim var.');
      } else if (!res.ok) {
        alert(data.detail || 'Baslatilamadi');
      }
      _startFinetunePolling();
      loadSettings();
    } catch (e) {
      alert('Baglanti hatasi');
    }
    setTimeout(() => { finetuneStartBtn.disabled = false; }, 2000);
  });
}

// /temizle and /rag are now handled inside chat.js send()

// ── Load Ollama models for main select ──
async function loadModelsForSelect() {
  try {
    const res = await fetch('/api/ollama/models');
    const data = await res.json();
    const sel = document.getElementById('ollamaModelSelect');
    if (!sel || !data.models) return;
    sel.innerHTML = '';
    for (const m of data.models) {
      const opt = document.createElement('option');
      opt.value = m.name;
      const sizeGB = m.size ? (m.size / 1e9).toFixed(1) + 'GB' : '';
      opt.textContent = `${m.name} ${sizeGB}`;
      if (m.name === data.current) opt.selected = true;
      sel.appendChild(opt);
    }
    sel.onchange = () => {
      fetch('/api/ollama/switch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: sel.value }),
      });
    };
  } catch (_) {}
}
loadModelsForSelect();

document.getElementById('finetuneEpochs')?.addEventListener('input', (e) => {
  const el = document.getElementById('finetuneEpochVal');
  if (el) el.textContent = e.target.value;
});
document.getElementById('finetuneBatch')?.addEventListener('input', (e) => {
  const el = document.getElementById('finetuneBatchVal');
  if (el) el.textContent = e.target.value;
});

document.getElementById('trainV3StartBtn')?.addEventListener('click', async () => {
  if (!confirm('Proto V3 egitimi cok uzun surebilir ve yuksek CPU/GPU kullanir. Baslatilsin mi?')) return;
  try {
    const res = await fetch('/api/train/proto-v3/start', { method: 'POST' });
    const data = await res.json().catch(() => ({}));
    if (res.status === 409) alert('Zaten calisan bir V3 egitimi var');
    else if (typeof hud !== 'undefined' && hud.toast) hud.toast(data.message || 'V3 kuyruga alindi', 'success');
    loadSettings();
  } catch (_) {
    alert('Baslatilamadi');
  }
});

setInterval(async () => {
  try {
    const r = await fetch('/api/model-stats');
    const s = await r.json();
    const line = s.loaded
      ? `step=${s.step} loss=${s.val_loss}\nvocab=${s.vocab_size}`
      : 'model yok';
    const hs = window.__newBrainHoloScreens;
    if (hs && hs[1]) hs[1].setContent('NEURAL\n' + line);
  } catch (_) {}
}, 12000);

document.getElementById('chatAttachBtn')?.addEventListener('click', () => {
  document.getElementById('chatFileInput')?.click();
});
document.getElementById('chatFileInput')?.addEventListener('change', (e) => {
  const f = e.target.files && e.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    const inp = document.getElementById('chatInput');
    if (inp) inp.value = '[Dosya: ' + f.name + ']\n' + String(rd.result || '').slice(0, 8000);
  };
  rd.readAsText(f);
});

// ── Demo Mode ──
let demoMode = false;
let demoAngle = 0;
const demoBanner = document.getElementById('demoBanner');

const DEMO_SCRIPT = [
  { time: 2,  brain: 'claude', who: 'user', text: 'Merhaba Claude, newBrain projesini ozetle' },
  { time: 5,  brain: 'claude', who: 'ai',   text: 'Sifirdan BPE tokenizer ve GPT Transformer yazdik. 14M param Turkce LLM, M4 Pro MPS GPU ile egitildi. Simdi bu 3D ortamda yasiyoruz!' },
  { time: 10, brain: 'proto',  who: 'user', text: 'Proto, sen nasil calisiyorsun?' },
  { time: 13, brain: 'proto',  who: 'ai',   text: 'Ben senin egittigin local Turkce modelim. Wikipedia verisi uzerinde ogrendim.' },
  { time: 18, brain: 'claude', who: 'user', text: 'AKIS Platform ile entegrasyon nasil olacak?' },
  { time: 21, brain: 'claude', who: 'ai',   text: 'Cok-ajanli mimari: her avatar bir uzman ajan. Knowledge graph, RAG, task yonetimi ile senkron calisiyor.' },
];
let demoScriptIdx = 0;
let demoStartTime = 0;

function startDemo() {
  demoMode = true;
  demoAngle = Math.atan2(camera.position.x, camera.position.z);
  demoScriptIdx = 0;
  demoStartTime = performance.now() * 0.001;
  controls.enabled = false;
  if (demoBanner) demoBanner.classList.remove('hidden');
  switchToChatMode('claude');
  chatMessages.innerHTML = '';
}
function stopDemo() {
  demoMode = false;
  controls.enabled = true;
  if (demoBanner) demoBanner.classList.add('hidden');
}
function updateDemo(t) {
  if (!demoMode) return;
  demoAngle += 0.15 * 0.016;
  camera.position.x = Math.sin(demoAngle) * 16;
  camera.position.z = Math.cos(demoAngle) * 16;
  camera.position.y = 8 + Math.sin(t * 0.3) * 1.5;
  camera.lookAt(0, 2.5, 0);

  const elapsed = t - demoStartTime;
  while (demoScriptIdx < DEMO_SCRIPT.length && elapsed >= DEMO_SCRIPT[demoScriptIdx].time) {
    const line = DEMO_SCRIPT[demoScriptIdx];
    chatSystem.activeBrain = line.brain;
    chatSystem._addMessage(line.text, line.who === 'user' ? 'user' : 'ai');
    if (line.who === 'ai') {
      avatarManager.setSpeaking(line.brain, true);
      setTimeout(() => avatarManager.setSpeaking(line.brain, false), 3000);
    }
    demoScriptIdx++;
  }
  if (demoScriptIdx >= DEMO_SCRIPT.length && elapsed > DEMO_SCRIPT[DEMO_SCRIPT.length - 1].time + 8) {
    demoScriptIdx = 0;
    demoStartTime = t;
    chatMessages.innerHTML = '';
  }
}

window.addEventListener('keydown', (e) => {
  if (e.key === 'd' || e.key === 'D') {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
    if (demoMode) stopDemo(); else startDemo();
  }
});

// ── Raycaster ──
const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();

renderer.domElement.addEventListener('click', (e) => {
  mouse.x = (e.clientX / renderer.domElement.clientWidth) * 2 - 1;
  mouse.y = -(e.clientY / renderer.domElement.clientHeight) * 2 + 1;
  raycaster.setFromCamera(mouse, camera);

  const avatarHits = raycaster.intersectObjects(avatarManager.getClickableObjects(), false);
  if (avatarHits.length > 0) {
    const avatarId = avatarHits[0].object.userData.avatarId;
    if (avatarId) {
      navItems.forEach(n => {
        n.classList.toggle('active', n.dataset.brain === avatarId);
      });
      switchToChatMode(avatarId);
      return;
    }
  }

  const nodeHits = raycaster.intersectObjects(mindMap.getClickableObjects(), false);
  if (nodeHits.length > 0) {
    const nodeData = nodeHits[0].object.userData;
    const nid = nodeData.nodeId;
    if (edgeMode) {
      if (edgeSource == null) {
        edgeSource = nid;
        mindMap.edgePickHint = nid;
        addEdgeBtn.textContent = 'Hedef Sec...';
      } else if (edgeSource !== nid) {
        const label = window.prompt('Kenar etiketi (bos birakilabilir):', '') || '';
        mindMap.addEdge({ source: edgeSource, target: nid, label: String(label).trim() });
        edgeSource = null;
        mindMap.edgePickHint = null;
        edgeMode = false;
        addEdgeBtn.textContent = '+ Edge';
      }
      return;
    }
    mindMap.selectedNode = nid;
    showNodePopup(nodeData);
  }
});

// ── Node popup ──
const nodePopup = document.getElementById('nodePopup');
const popupTitle = document.getElementById('popupTitle');
const popupContent = document.getElementById('popupContent');
document.getElementById('closePopupBtn').addEventListener('click', () => {
  nodePopup.classList.add('hidden');
  mindMap.selectedNode = null;
});

function showNodePopup(data) {
  popupTitle.textContent = data.label || 'Node';
  popupContent.innerHTML = '';

  const wrap = document.createElement('div');
  wrap.style.cssText = 'padding:12px 16px;font-size:13px;color:#aaa;';

  const typeLine = document.createElement('p');
  typeLine.textContent = 'Tur: ' + (data.type || '-');
  wrap.appendChild(typeLine);

  const idLine = document.createElement('p');
  idLine.textContent = 'ID: ' + (data.nodeId || '-');
  wrap.appendChild(idLine);

  const delBtn = document.createElement('button');
  delBtn.textContent = 'Sil';
  delBtn.style.cssText = 'margin-top:8px;background:rgba(255,107,107,0.08);border:1px solid rgba(255,107,107,0.2);color:#ff6b6b;padding:6px 14px;border-radius:8px;cursor:pointer;font-size:12px;';
  delBtn.addEventListener('click', () => {
    if (data.nodeId) {
      mindMap.removeNode(data.nodeId);
      mindMap.selectedNode = null;
    }
    nodePopup.classList.add('hidden');
  });
  wrap.appendChild(delBtn);

  popupContent.appendChild(wrap);
  nodePopup.classList.remove('hidden');
}

// ── MindMap controls ──
const addNodeBtn = document.getElementById('addNodeBtn');
const addEdgeBtn = document.getElementById('addEdgeBtn');
const nodeLabelInput = document.getElementById('nodeLabel');
const nodeTypeSelect = document.getElementById('nodeTypeSelect');
let edgeMode = false, edgeSource = null;

if (addNodeBtn) {
  addNodeBtn.addEventListener('click', () => {
    const label = nodeLabelInput?.value.trim() || 'Yeni';
    const type = nodeTypeSelect?.value || 'idea';
    if (nodeLabelInput) nodeLabelInput.value = '';
    mindMap.addNode({ id: 'n_' + Date.now(), label, type, x: (Math.random()-0.5)*3, y: 0, z: (Math.random()-0.5)*3 });
  });
}
if (addEdgeBtn) {
  addEdgeBtn.addEventListener('click', () => {
    edgeMode = !edgeMode;
    edgeSource = null;
    mindMap.edgePickHint = null;
    addEdgeBtn.textContent = edgeMode ? 'Kaynak Sec...' : '+ Edge';
  });
}

// ── Animations ──
function animateParticles(t) {
  const pos = particles.geometry.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    pos.setY(i, pos.getY(i) + Math.sin(t + i * 0.1) * 0.002);
  }
  pos.needsUpdate = true;
}
function animateSlowParticles(t) {
  if (!particlesSlow) return;
  const pos = particlesSlow.geometry.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    let y = pos.getY(i) + 0.003;
    if (y > 12) y = 0;
    pos.setY(i, y);
    pos.setX(i, pos.getX(i) + Math.sin(t * 0.2 + i) * 0.001);
  }
  pos.needsUpdate = true;
}
function animateHologram(t) {
  if (!hologram) return;
  hologram.rotation.y += 0.008;
  hologram.rotation.x = Math.sin(t * 0.5) * 0.1;
}

// ── Project panel ──
async function renderProjects() {
  const container = document.getElementById('projectCards');
  if (!container) return;
  container.innerHTML = '';
  let projects = [];
  try {
    const res = await fetch('/api/projects');
    if (res.ok) projects = await res.json();
  } catch (_) {}
  const cur = localStorage.getItem('newbrain_project') || '';
  for (const p of projects) {
    const card = document.createElement('div');
    card.className = 'project-card';
    const active = p.id === cur;
    card.innerHTML = `
      <div class="project-card-header">
        <div>
          <div class="project-card-name" style="color:${p.color || '#88f'};">${p.name}</div>
          <div class="project-card-desc" style="font-size:10px;color:#666;">${p.id}</div>
        </div>
        <button type="button" class="project-del-btn" data-id="${p.id}" style="font-size:10px;padding:2px 6px;">Sil</button>
      </div>`;
    card.style.outline = active ? '1px solid rgba(0,210,255,0.4)' : 'none';
    card.addEventListener('click', (ev) => {
      if (ev.target.closest('.project-del-btn')) return;
      localStorage.setItem('newbrain_project', p.id);
      renderProjects();
      if (typeof hud !== 'undefined' && hud.toast) hud.toast('Aktif proje: ' + p.name, 'success');
    });
    card.querySelector('.project-del-btn')?.addEventListener('click', async (ev) => {
      ev.stopPropagation();
      if (!confirm('Proje silinsin mi?')) return;
      await fetch('/api/projects/' + p.id, { method: 'DELETE' });
      if (localStorage.getItem('newbrain_project') === p.id) localStorage.removeItem('newbrain_project');
      renderProjects();
    });
    container.appendChild(card);
  }
  if (!projects.length) {
    container.innerHTML = '<div style="font-size:11px;color:#555;">Henuz proje yok. Asagidan ekleyin.</div>';
  }
}

const addProjectFab = document.createElement('button');
addProjectFab.textContent = '+ Yeni proje';
addProjectFab.className = 'action-btn';
addProjectFab.style.marginTop = '8px';
addProjectFab.addEventListener('click', async () => {
  const name = window.prompt('Proje adi:', 'Yeni proje');
  if (!name) return;
  await fetch('/api/projects', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, color: '#4fc3f7' }),
  });
  renderProjects();
});
document.getElementById('projectCards')?.parentElement?.appendChild(addProjectFab);

async function loadTasks() {
  const container = document.getElementById('taskListOverlay');
  if (!container) return;
  try {
    const res = await fetch('/api/tasks');
    const tasks = await res.json();
    container.innerHTML = '';
    const statusOrder = { doing: 0, todo: 1, done: 2 };
    tasks.sort((a, b) => (statusOrder[a.status] ?? 1) - (statusOrder[b.status] ?? 1));
    for (const t of tasks) {
      const dotColors = { doing: '#00d2ff', todo: '#ff8c42', done: '#7bed9f' };
      const badgeBg = { doing: 'rgba(0,210,255,0.1)', todo: 'rgba(255,140,66,0.1)', done: 'rgba(123,237,159,0.1)' };
      const isDone = t.status === 'done';
      const el = document.createElement('div');
      el.className = 'task-item-overlay';
      el.innerHTML = `
        <span class="task-dot" style="background:${dotColors[t.status] || '#555'};"></span>
        <span class="task-text ${isDone ? 'done' : ''}">${t.title}</span>
        <span class="task-status-badge" style="background:${badgeBg[t.status] || 'transparent'};color:${dotColors[t.status] || '#555'};">${t.status}</span>
        <button class="task-delete-btn" data-id="${t.id}">x</button>`;
      el.querySelector('.task-text').addEventListener('click', () => cycleTaskStatus(t));
      el.querySelector('.task-delete-btn').addEventListener('click', (e) => { e.stopPropagation(); deleteTask(t.id); });
      container.appendChild(el);
    }
  } catch (_) {
    container.innerHTML = '<div style="font-size:11px;color:#555;">Gorevler yuklenemedi</div>';
  }
}

async function cycleTaskStatus(task) {
  const cycle = { todo: 'doing', doing: 'done', done: 'todo' };
  await fetch(`/api/tasks/${task.id}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ status: cycle[task.status] || 'todo' }),
  });
  loadTasks();
}

async function deleteTask(id) {
  await fetch(`/api/tasks/${id}`, { method: 'DELETE' });
  loadTasks();
}

const addTaskBtnOverlay = document.getElementById('addTaskBtnOverlay');
if (addTaskBtnOverlay) {
  addTaskBtnOverlay.addEventListener('click', () => {
    const taskDialog = document.getElementById('taskDialog');
    if (taskDialog) taskDialog.classList.remove('hidden');
  });
}

// Ensure task dialog save also refreshes overlay list
const origSaveTaskBtn = document.getElementById('saveTaskBtn');
if (origSaveTaskBtn) {
  origSaveTaskBtn.addEventListener('click', () => {
    setTimeout(loadTasks, 300);
  });
}

// ── Chat agent switch (inline) ──
function addAgentSwitchToInput() {
  const existing = document.querySelector('.chat-agent-switch');
  if (existing) return;
  const ctx = document.querySelector('.input-context');
  if (!ctx) return;
  const switchRow = document.createElement('div');
  switchRow.className = 'chat-agent-switch';
  const agents = [
    { brain: 'ollama', label: 'Qwen' },
    { brain: 'claude', label: 'Claude' },
    { brain: 'proto', label: 'Proto' },
  ];
  for (const a of agents) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'chat-agent-btn';
    btn.dataset.brain = a.brain;
    btn.textContent = a.label;
    if (a.brain === (chatSystem.activeBrain || 'ollama')) btn.classList.add('active');
    btn.addEventListener('click', () => {
      document.querySelectorAll('.chat-agent-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      chatSystem.activeBrain = a.brain;
      navItems.forEach(n => n.classList.toggle('active', n.dataset.brain === a.brain));
      updateAgentBadge(a.brain);
    });
    switchRow.appendChild(btn);
  }
  ctx.parentNode.insertBefore(switchRow, ctx.nextSibling);
}
addAgentSwitchToInput();

// ── Tema, export, RAG URL, kisayollar ──
function applyTheme(mode) {
  const next = mode === 'light' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  try { localStorage.setItem('newbrain_theme', next); } catch (_) {}
}
try {
  const saved = localStorage.getItem('newbrain_theme');
  if (saved === 'light' || saved === 'dark') applyTheme(saved);
} catch (_) {}

const themeToggle = document.getElementById('themeToggle');
if (themeToggle) {
  themeToggle.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme') || 'dark';
    applyTheme(cur === 'dark' ? 'light' : 'dark');
  });
}

function buildChatMarkdown() {
  const hist = chatSystem._chatHistory || [];
  const lines = ['# newBrain sohbet', ''];
  for (const m of hist) {
    const who = m.type === 'user' ? 'Kullanici' : (m.agent || 'AI');
    lines.push(`## ${who}`, '', m.text || '', '');
  }
  return lines.join('\n');
}

function downloadText(filename, content, mime) {
  const blob = new Blob([content], { type: mime || 'text/plain;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

const exportChatMd = document.getElementById('exportChatMd');
if (exportChatMd) {
  exportChatMd.addEventListener('click', () => {
    downloadText(`newbrain-chat-${Date.now()}.md`, buildChatMarkdown(), 'text/markdown');
  });
}
const exportChatJson = document.getElementById('exportChatJson');
if (exportChatJson) {
  exportChatJson.addEventListener('click', () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      messages: chatSystem._chatHistory || [],
    };
    downloadText(`newbrain-chat-${Date.now()}.json`, JSON.stringify(payload, null, 2), 'application/json');
  });
}
const importChatJson = document.getElementById('importChatJson');
const importChatFile = document.getElementById('importChatFile');
if (importChatJson && importChatFile) {
  importChatJson.addEventListener('click', () => importChatFile.click());
  importChatFile.addEventListener('change', () => {
    const f = importChatFile.files[0];
    if (!f) return;
    const r = new FileReader();
    r.onload = () => {
      try {
        const data = JSON.parse(r.result);
        const msgs = data.messages || data;
        if (Array.isArray(msgs)) {
          chatSystem._chatHistory = msgs;
          chatSystem._saveHistory();
          document.getElementById('chatMessages').innerHTML = '';
          chatSystem.restoreHistory();
        }
      } catch (e) {
        console.warn(e);
      }
      importChatFile.value = '';
    };
    r.readAsText(f);
  });
}

const ragUrlBtn = document.getElementById('ragUrlBtn');
const ragUrlInput = document.getElementById('ragUrlInput');
if (ragUrlBtn && ragUrlInput) {
  ragUrlBtn.addEventListener('click', async () => {
    const url = ragUrlInput.value.trim();
    if (!url) return;
    ragUrlBtn.textContent = '...';
    try {
      const depth = parseInt(document.getElementById('ragUrlDepth')?.value || '1', 10) || 1;
      const res = await fetch('/api/rag/ingest-url', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url, depth }),
      });
      const data = await res.json();
      ragUrlBtn.textContent = data.status === 'ok' ? 'OK' : (data.message || data.status || 'Hata');
      loadRagStats();
    } catch (e) {
      ragUrlBtn.textContent = 'Hata';
    }
    setTimeout(() => { ragUrlBtn.textContent = 'URL Yukle'; }, 2500);
  });
}

const helpOverlay = document.getElementById('helpOverlay');
const helpShortcutsBtn = document.getElementById('helpShortcutsBtn');
function closeAllOverlays() {
  document.querySelectorAll('.overlay-panel').forEach(p => p.classList.add('hidden'));
  if (sidebarBackdrop) sidebarBackdrop.classList.add('hidden');
  sidebar.classList.remove('open');
}
if (helpShortcutsBtn && helpOverlay) {
  helpShortcutsBtn.addEventListener('click', () => {
    document.querySelectorAll('.overlay-panel').forEach(p => {
      if (p !== helpOverlay) p.classList.add('hidden');
    });
    helpOverlay.classList.remove('hidden');
  });
}
helpOverlay?.querySelector('.close-overlay')?.addEventListener('click', () => {
  helpOverlay.classList.add('hidden');
});

document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    toggleOverlay(ragPanel);
  }
  if ((e.ctrlKey || e.metaKey) && e.key === '/') {
    e.preventDefault();
    helpOverlay?.classList.remove('hidden');
  }
  if (e.key === 'Escape') closeAllOverlays();
});

// ── Animation Loop ──
function animate() {
  requestAnimationFrame(animate);
  const t = performance.now() * 0.001;
  updateDemo(t);
  if (!demoMode) controls.update();
  avatarManager.update();
  mindMap.update();
  animateParticles(t);
  animateSlowParticles(t);
  animateHologram(t);
  hud.updateFPS();
  composer.render();
}
animate();
console.log('newBrain v3 initialized — press D for demo');
