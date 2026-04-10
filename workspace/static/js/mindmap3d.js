import * as THREE from 'three';

const NODE_COLORS = {
  idea: { color: 0x00d2ff, emissive: 0x003355 },
  task: { color: 0xff6b6b, emissive: 0x331111 },
  info: { color: 0x7bed9f, emissive: 0x113322 },
  agent: { color: 0xff6b9d, emissive: 0x331133 },
};
const EDGE_COLOR = 0x4444aa;

const HALO_BASE_OPACITY = 0.15;
const HALO_SELECTED_OPACITY = 0.38;
const SCALE_IN_DURATION = 0.5;

export class MindMap3D {
  constructor(scene) {
    this.scene = scene;
    this.group = new THREE.Group();
    this.group.position.set(0, 3, 0);
    scene.add(this.group);

    /** @type {Map<string|number, object>} */
    this.nodes = new Map();
    this.edges = [];
    /** @type {string|number|null} */
    this.selectedNode = null;
    /** Kenar modunda ilk secilen dugum vurgusu */
    this.edgePickHint = null;
    this._pulsePhase = 0;
    this._edgeFlow = 0;
  }

  async load() {
    try {
      const res = await fetch('/api/mindmap');
      const mm = await res.json();
      for (const n of mm.nodes) this.addNode(n, false);
      for (const e of mm.edges) this.addEdge(e, false);
    } catch (e) {
      console.warn('MindMap load failed:', e);
    }
  }

  /**
   * @param {{ id: string|number, type?: string, label?: string, x?: number, y?: number, z?: number }} data
   */
  addNode(data, save = true) {
    const type = data.type || 'idea';
    const style = NODE_COLORS[type] || NODE_COLORS.idea;

    const root = new THREE.Group();
    root.position.set(
      data.x ?? (Math.random() - 0.5) * 4,
      data.y ?? 0,
      data.z ?? (Math.random() - 0.5) * 4
    );
    root.scale.setScalar(0);
    root.userData = { nodeId: data.id, type, label: data.label };

    const haloRadius = this._haloRadiusForType(type);
    const haloGeo = new THREE.SphereGeometry(haloRadius, 24, 24);
    const haloMat = new THREE.MeshBasicMaterial({
      color: style.color,
      transparent: true,
      opacity: HALO_BASE_OPACITY,
      depthWrite: false,
    });
    const halo = new THREE.Mesh(haloGeo, haloMat);
    root.add(halo);

    let body;
    let innerGlow = null;

    if (type === 'task') {
      const geo = new THREE.BoxGeometry(0.35, 0.35, 0.35);
      const mat = new THREE.MeshStandardMaterial({
        color: style.color,
        emissive: style.emissive,
        emissiveIntensity: 0.5,
        roughness: 0.35,
        metalness: 0.45,
      });
      body = new THREE.Mesh(geo, mat);
      body.scale.set(1.06, 0.94, 1.06);
    } else if (type === 'info') {
      const geo = new THREE.OctahedronGeometry(0.28);
      const mat = new THREE.MeshStandardMaterial({
        color: style.color,
        emissive: style.emissive,
        emissiveIntensity: 0.5,
        roughness: 0.3,
        metalness: 0.5,
      });
      body = new THREE.Mesh(geo, mat);
    } else if (type === 'agent') {
      const geo = new THREE.IcosahedronGeometry(0.26, 0);
      const mat = new THREE.MeshStandardMaterial({
        color: 0xff6b9d,
        emissive: 0x331133,
        emissiveIntensity: 0.55,
        roughness: 0.28,
        metalness: 0.55,
      });
      body = new THREE.Mesh(geo, mat);
    } else {
      const outerGeo = new THREE.SphereGeometry(0.25, 20, 20);
      const outerMat = new THREE.MeshStandardMaterial({
        color: style.color,
        emissive: style.emissive,
        emissiveIntensity: 0.45,
        roughness: 0.3,
        metalness: 0.5,
      });
      body = new THREE.Mesh(outerGeo, outerMat);

      const innerGeo = new THREE.SphereGeometry(0.12, 16, 16);
      const innerMat = new THREE.MeshBasicMaterial({
        color: style.color,
        transparent: true,
        opacity: 0.85,
        depthWrite: false,
      });
      innerGlow = new THREE.Mesh(innerGeo, innerMat);
      body.add(innerGlow);
    }

    body.userData = { nodeId: data.id, type, label: data.label };
    root.add(body);

    const ringGeo = new THREE.TorusGeometry(0.42, 0.018, 10, 32);
    const ringMat = new THREE.MeshBasicMaterial({
      color: style.color,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = Math.PI / 2;
    ring.visible = false;
    root.add(ring);

    const label = this._makeLabel(data.label, style.color);
    label.position.y = 0.52;
    root.add(label);

    this.group.add(root);

    this.nodes.set(data.id, {
      mesh: root,
      body,
      halo,
      haloMat,
      ring,
      innerGlow,
      data,
      velocity: new THREE.Vector3(0, 0, 0),
      scaleAnim: { startTime: performance.now(), done: false },
      neighborPulsePhase: Math.random() * Math.PI * 2,
    });

    if (save) {
      fetch('/api/mindmap/node', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data),
      })
        .then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.json();
        })
        .then((saved) => {
          root.userData.nodeId = saved.id;
          body.userData.nodeId = saved.id;
          const entry = this.nodes.get(data.id);
          if (entry) {
            this.nodes.delete(data.id);
            this.nodes.set(saved.id, entry);
            entry.data.id = saved.id;
          }
        })
        .catch(err => console.warn('Node kaydetme hatasi:', err));
    }
    return root;
  }

  _haloRadiusForType(type) {
    if (type === 'task') return 0.38;
    if (type === 'info') return 0.34;
    if (type === 'agent') return 0.34;
    return 0.32;
  }

  /**
   * @param {{ source: string|number, target: string|number, label?: string }} data
   */
  addEdge(data, save = true) {
    const srcNode = this.nodes.get(data.source);
    const tgtNode = this.nodes.get(data.target);
    if (!srcNode || !tgtNode) return;

    const points = [
      srcNode.mesh.position.clone(),
      tgtNode.mesh.position.clone(),
    ];
    const geo = new THREE.BufferGeometry().setFromPoints(points);
    const mat = new THREE.LineDashedMaterial({
      color: EDGE_COLOR,
      transparent: true,
      opacity: 0.55,
      dashSize: 0.2,
      gapSize: 0.1,
    });
    const line = new THREE.Line(geo, mat);
    line.computeLineDistances();
    this.group.add(line);

    let labelSprite = null;
    if (data.label && String(data.label).trim()) {
      labelSprite = this._makeEdgeLabel(data.label);
      this.group.add(labelSprite);
    }

    this.edges.push({
      line,
      labelSprite,
      source: data.source,
      target: data.target,
      data,
    });

    if (save) {
      fetch('/api/mindmap/edge', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data),
      });
    }
  }

  _disposeObject3D(obj) {
    obj.traverse((child) => {
      if (child.geometry) child.geometry.dispose();
      const m = child.material;
      if (m) {
        if (Array.isArray(m)) {
          m.forEach((mm) => {
            if (mm.map) mm.map.dispose();
            mm.dispose();
          });
        } else {
          if (m.map) m.map.dispose();
          m.dispose();
        }
      }
    });
  }

  removeNode(nodeId) {
    const entry = this.nodes.get(nodeId);
    if (!entry) return;
    this.group.remove(entry.mesh);
    this._disposeObject3D(entry.mesh);
    this.nodes.delete(nodeId);

    this.edges = this.edges.filter((e) => {
      if (e.source === nodeId || e.target === nodeId) {
        this.group.remove(e.line);
        e.line.geometry.dispose();
        e.line.material.dispose();
        if (e.labelSprite) {
          this.group.remove(e.labelSprite);
          this._disposeObject3D(e.labelSprite);
        }
        return false;
      }
      return true;
    });

    fetch(`/api/mindmap/node/${nodeId}`, { method: 'DELETE' });
  }

  _neighborIds(nodeId) {
    const set = new Set();
    for (const e of this.edges) {
      if (e.source === nodeId) set.add(e.target);
      else if (e.target === nodeId) set.add(e.source);
    }
    return set;
  }

  update() {
    this._pulsePhase += 0.045;
    this._edgeFlow += 0.04;

    const repulsion = 0.8;
    const attraction = 0.02;
    const damping = 0.92;
    const centerPull = 0.005;
    const entries = Array.from(this.nodes.values());

    for (let i = 0; i < entries.length; i++) {
      const a = entries[i];
      for (let j = i + 1; j < entries.length; j++) {
        const b = entries[j];
        const diff = a.mesh.position.clone().sub(b.mesh.position);
        const dist = Math.max(diff.length(), 0.3);
        const force = diff.normalize().multiplyScalar(repulsion / (dist * dist));
        a.velocity.add(force);
        b.velocity.sub(force);
      }
      const toCenter = a.mesh.position.clone().negate().multiplyScalar(centerPull);
      a.velocity.add(toCenter);
    }

    for (const edge of this.edges) {
      const src = this.nodes.get(edge.source);
      const tgt = this.nodes.get(edge.target);
      if (!src || !tgt) continue;
      const diff = tgt.mesh.position.clone().sub(src.mesh.position);
      const dist = diff.length();
      if (dist > 1.5) {
        const force = diff.normalize().multiplyScalar((dist - 1.5) * attraction);
        src.velocity.add(force);
        tgt.velocity.sub(force);
      }
    }

    for (const entry of entries) {
      entry.velocity.multiplyScalar(damping);
      entry.mesh.position.add(entry.velocity);
      entry.body.rotation.y += 0.005;
    }

    const neighborSet =
      this.selectedNode != null ? this._neighborIds(this.selectedNode) : null;

    for (const entry of entries) {
      if (!entry.scaleAnim.done) {
        const elapsed = (performance.now() - entry.scaleAnim.startTime) / 1000;
        const t = Math.min(1, elapsed / SCALE_IN_DURATION);
        const s = THREE.MathUtils.lerp(0, 1, t);
        entry.mesh.scale.setScalar(s);
        if (t >= 1) entry.scaleAnim.done = true;
      }

      const id = entry.data.id;
      const isSelected = this.selectedNode != null && id === this.selectedNode;
      const isEdgeHint = this.edgePickHint != null && id === this.edgePickHint;
      const isNeighbor =
        neighborSet && neighborSet.has(id) && !isSelected;

      const phase = entry.neighborPulsePhase;
      let haloOpacity = HALO_BASE_OPACITY + 0.06 * Math.sin(this._pulsePhase + phase);
      if (isSelected || isEdgeHint) {
        haloOpacity = HALO_SELECTED_OPACITY + 0.1 * Math.sin(this._pulsePhase * 1.4);
        entry.ring.visible = true;
        entry.ring.rotation.y += 0.04;
      } else {
        entry.ring.visible = false;
      }

      if (isNeighbor) {
        const pulse = 0.12 * Math.sin(this._pulsePhase * 2.2 + phase);
        haloOpacity = HALO_BASE_OPACITY + 0.08 + pulse;
        const haloScale = 1 + 0.06 * Math.sin(this._pulsePhase * 2.2 + phase);
        entry.halo.scale.setScalar(haloScale);
      } else if (!isSelected) {
        entry.halo.scale.setScalar(1 + 0.03 * Math.sin(this._pulsePhase * 1.1 + phase * 0.7));
      } else {
        entry.halo.scale.setScalar(1 + 0.04 * Math.sin(this._pulsePhase * 1.2));
      }

      entry.haloMat.opacity = Math.min(0.95, Math.max(0.05, haloOpacity));
    }

    const mid = new THREE.Vector3();
    for (const edge of this.edges) {
      const src = this.nodes.get(edge.source);
      const tgt = this.nodes.get(edge.target);
      if (!src || !tgt) continue;
      const positions = edge.line.geometry.attributes.position;
      positions.setXYZ(0, src.mesh.position.x, src.mesh.position.y, src.mesh.position.z);
      positions.setXYZ(1, tgt.mesh.position.x, tgt.mesh.position.y, tgt.mesh.position.z);
      positions.needsUpdate = true;
      edge.line.computeLineDistances();

      const mat = edge.line.material;
      if (mat && mat.dashOffset !== undefined) {
        mat.dashOffset = -this._edgeFlow;
      }

      if (edge.labelSprite) {
        mid.lerpVectors(src.mesh.position, tgt.mesh.position, 0.5);
        edge.labelSprite.position.copy(mid);
      }
    }
  }

  getClickableObjects() {
    return Array.from(this.nodes.values()).map((n) => n.body);
  }

  _makeLabel(text, color) {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');
    ctx.font = '22px Segoe UI, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillStyle = '#' + new THREE.Color(color).getHexString();
    ctx.fillText(String(text ?? '').substring(0, 20), 128, 38);
    const texture = new THREE.CanvasTexture(canvas);
    const mat = new THREE.SpriteMaterial({
      map: texture,
      transparent: true,
      depthTest: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.scale.set(1.2, 0.3, 1);
    return sprite;
  }

  _makeEdgeLabel(text) {
    const canvas = document.createElement('canvas');
    canvas.width = 192;
    canvas.height = 48;
    const ctx = canvas.getContext('2d');
    ctx.font = '16px Segoe UI, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillStyle = 'rgba(200,210,255,0.95)';
    ctx.strokeStyle = 'rgba(0,0,0,0.35)';
    ctx.lineWidth = 3;
    const t = String(text).substring(0, 24);
    ctx.strokeText(t, 96, 28);
    ctx.fillText(t, 96, 28);
    const texture = new THREE.CanvasTexture(canvas);
    const mat = new THREE.SpriteMaterial({
      map: texture,
      transparent: true,
      depthTest: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.scale.set(0.65, 0.16, 1);
    return sprite;
  }
}
