export class HUD {
  constructor() {
    this.taskDialog = document.getElementById('taskDialog');
    this.taskTitleInput = document.getElementById('taskTitleInput');
    this.saveTaskBtn = document.getElementById('saveTaskBtn');
    this.closeTaskDlg = document.getElementById('closeTaskDlg');
    this.modelStatsEl = document.getElementById('modelStats');
    this.fpsEl = document.getElementById('fpsCounter');
    this.toastContainer = document.getElementById('toastContainer');
    this.sidebarModelInfo = document.getElementById('sidebarModelInfo');

    if (this.closeTaskDlg) {
      this.closeTaskDlg.addEventListener('click', () => this.taskDialog.classList.add('hidden'));
    }
    if (this.saveTaskBtn) {
      this.saveTaskBtn.addEventListener('click', () => this._saveTask());
    }
    if (this.taskTitleInput) {
      this.taskTitleInput.addEventListener('keydown', e => { if (e.key === 'Enter') this._saveTask(); });
    }

    this._loadModelStats();
    setInterval(() => this._loadModelStats(), 30000);

    this.frameCount = 0;
    this.lastFpsTime = performance.now();
  }

  toast(message, type = 'info') {
    if (!this.toastContainer) return;
    const el = document.createElement('div');
    el.style.cssText = `
      padding: 10px 18px; border-radius: 10px; font-size: 12px;
      background: rgba(12,12,20,0.95); border: 1px solid rgba(255,255,255,0.08);
      color: #ccc; margin-bottom: 6px; backdrop-filter: blur(12px);
      animation: fadeIn 0.3s ease; pointer-events: auto;
      ${type === 'error' ? 'border-color: rgba(255,107,107,0.3); color: #ff6b6b;' : ''}
      ${type === 'success' ? 'border-color: rgba(123,237,159,0.3); color: #7bed9f;' : ''}
    `;
    el.textContent = message;
    this.toastContainer.appendChild(el);
    setTimeout(() => { el.style.opacity = '0'; setTimeout(() => el.remove(), 300); }, 3000);
  }

  async _saveTask() {
    const title = this.taskTitleInput.value.trim();
    if (!title) return;
    this.taskTitleInput.value = '';
    this.taskDialog.classList.add('hidden');
    try {
      await fetch('/api/tasks', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, status: 'todo' }),
      });
      this.toast('Task eklendi: ' + title, 'success');
    } catch (e) {
      this.toast('Task eklenemedi', 'error');
    }
  }

  async _loadModelStats() {
    try {
      const res = await fetch('/api/model-stats');
      const stats = await res.json();
      if (stats.loaded) {
        const text = `V2 ${(stats.params / 1e6).toFixed(0)}M | loss ${stats.val_loss} | step ${stats.step}`;
        if (this.modelStatsEl) this.modelStatsEl.textContent = text;
        if (this.sidebarModelInfo) this.sidebarModelInfo.textContent = `Model: V2 ${(stats.params / 1e6).toFixed(0)}M`;
      } else {
        if (this.modelStatsEl) this.modelStatsEl.textContent = '';
        if (this.sidebarModelInfo) this.sidebarModelInfo.textContent = 'Model: yuklenmedi';
      }
    } catch (_) {}
  }

  updateFPS() {
    this.frameCount++;
    const now = performance.now();
    if (now - this.lastFpsTime >= 1000) {
      if (this.fpsEl) this.fpsEl.textContent = `FPS: ${this.frameCount}`;
      this.frameCount = 0;
      this.lastFpsTime = now;
    }
  }
}
