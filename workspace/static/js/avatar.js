import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

const AVATAR_DEFS = {
  claude: {
    name: 'Claude',
    role: 'Ana Beyin',
    color: 0x00d2ff,
    emissive: 0x003366,
    position: [-5, 0, -3],
    emblemLetter: 'C',
  },
  ollama: {
    name: 'Qwen',
    role: 'Guclu Yerel AI',
    color: 0xff8c42,
    emissive: 0x4a2800,
    position: [0, 0, -6],
    emblemLetter: 'Q',
  },
  proto: {
    name: 'Proto',
    role: 'Local LLM',
    color: 0x7bed9f,
    emissive: 0x1a4030,
    position: [5, 0, -3],
    emblemLetter: 'P',
  },
};

function setBaseEmissive(mat, intensity) {
  if (mat && mat.emissiveIntensity !== undefined) {
    mat.userData.baseEmissiveIntensity = intensity;
    mat.emissiveIntensity = intensity;
  }
}

function createRingGradientTexture(hexColor) {
  const c = new THREE.Color(hexColor);
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  const cx = 64;
  const cy = 64;
  const g = ctx.createRadialGradient(cx, cy, 8, cx, cy, 62);
  g.addColorStop(0, `rgba(255,255,255,0.95)`);
  g.addColorStop(0.45, `rgba(${c.r * 255 | 0},${c.g * 255 | 0},${c.b * 255 | 0},0.75)`);
  g.addColorStop(0.75, `rgba(${c.r * 255 | 0},${c.g * 255 | 0},${c.b * 255 | 0},0.25)`);
  g.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
  return tex;
}

const AGENT_TO_AVATAR = {
  researcher: 'claude',
  coder: 'ollama',
  analyst: 'ollama',
  creative: 'proto',
  planner: 'proto',
};

export class AvatarManager {
  constructor(scene) {
    this.scene = scene;
    this.avatars = {};
    this.clock = new THREE.Clock();
    this._chainUntil = 0;
    this._chainAvatarId = null;

    for (const [id, def] of Object.entries(AVATAR_DEFS)) {
      this.avatars[id] = this._createAvatar(id, def);
    }
  }

  _createAvatar(id, def) {
    const group = new THREE.Group();
    group.position.set(...def.position);
    group.userData = {
      id,
      ...def,
      speaking: false,
      speechBubbleScale: 0,
    };

    const createRobotMat = () => {
      const m = new THREE.MeshStandardMaterial({
        color: def.color,
        emissive: def.emissive,
        roughness: 0.3,
        metalness: 0.6,
      });
      setBaseEmissive(m, 0.4);
      return m;
    };

    // Body
    const bodyGeo = new THREE.CylinderGeometry(0.35, 0.45, 1.4, 16);
    const body = new THREE.Mesh(bodyGeo, createRobotMat());
    body.position.y = 1.2;
    body.name = 'body';
    body.castShadow = true;
    group.add(body);

    // Chest emblem — glowing disc with letter texture
    const emblemCanvas = document.createElement('canvas');
    emblemCanvas.width = 128;
    emblemCanvas.height = 128;
    const ectx = emblemCanvas.getContext('2d');
    ectx.fillStyle = '#0a0a12';
    ectx.fillRect(0, 0, 128, 128);
    ectx.strokeStyle = `#${new THREE.Color(def.color).getHexString()}`;
    ectx.lineWidth = 6;
    ectx.beginPath();
    ectx.arc(64, 64, 52, 0, Math.PI * 2);
    ectx.stroke();
    ectx.fillStyle = `#${new THREE.Color(def.color).getHexString()}`;
    ectx.font = 'bold 72px Segoe UI, sans-serif';
    ectx.textAlign = 'center';
    ectx.textBaseline = 'middle';
    ectx.fillText(def.emblemLetter, 64, 68);
    const emblemMap = new THREE.CanvasTexture(emblemCanvas);
    emblemMap.colorSpace = THREE.SRGBColorSpace;
    const emblemMat = new THREE.MeshStandardMaterial({
      map: emblemMap,
      emissive: def.color,
      emissiveMap: emblemMap,
      emissiveIntensity: 0.9,
      roughness: 0.35,
      metalness: 0.5,
      transparent: true,
      opacity: 0.98,
    });
    setBaseEmissive(emblemMat, 0.9);
    const emblemGeo = new THREE.CylinderGeometry(0.14, 0.14, 0.04, 32);
    const emblem = new THREE.Mesh(emblemGeo, emblemMat);
    emblem.rotation.x = Math.PI / 2;
    emblem.position.set(0, 1.35, 0.38);
    emblem.name = 'emblem';
    group.add(emblem);

    // Head
    const headGeo = new THREE.SphereGeometry(0.4, 24, 24);
    const head = new THREE.Mesh(headGeo, createRobotMat());
    head.position.y = 2.3;
    head.name = 'head';
    head.castShadow = true;
    group.add(head);

    // Antenna (rod + glowing tip)
    const antennaGroup = new THREE.Group();
    antennaGroup.position.set(0, 2.72, 0);
    antennaGroup.name = 'antenna';
    const rodMat = new THREE.MeshStandardMaterial({
      color: 0x2a2a35,
      metalness: 0.85,
      roughness: 0.25,
    });
    const rodGeo = new THREE.CylinderGeometry(0.022, 0.028, 0.32, 8);
    const rod = new THREE.Mesh(rodGeo, rodMat);
    rod.position.y = 0.16;
    antennaGroup.add(rod);
    const tipMat = new THREE.MeshStandardMaterial({
      color: def.color,
      emissive: def.color,
      emissiveIntensity: 1.1,
      roughness: 0.2,
      metalness: 0.1,
    });
    setBaseEmissive(tipMat, 1.1);
    const tip = new THREE.Mesh(new THREE.SphereGeometry(0.055, 16, 16), tipMat);
    tip.position.y = 0.36;
    tip.name = 'antennaTip';
    antennaGroup.add(tip);
    group.add(antennaGroup);

    // Shoulder pads (hemispheres)
    const padGeo = new THREE.SphereGeometry(0.11, 12, 10, 0, Math.PI * 2, 0, Math.PI / 2);
    for (const side of [-1, 1]) {
      const pad = new THREE.Mesh(padGeo, createRobotMat());
      pad.name = side === -1 ? 'shoulderL' : 'shoulderR';
      pad.position.set(side * 0.42, 1.62, 0.02);
      pad.rotation.z = side * 0.35;
      pad.rotation.y = side * 0.45;
      group.add(pad);
    }

    // Eyes
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const eyeGeo = new THREE.SphereGeometry(0.07, 12, 12);
    for (const side of [-1, 1]) {
      const eye = new THREE.Mesh(eyeGeo, eyeMat);
      eye.position.set(side * 0.15, 2.35, 0.35);
      eye.name = side === -1 ? 'eyeL' : 'eyeR';
      group.add(eye);

      const pupilMat = new THREE.MeshBasicMaterial({ color: def.color });
      const pupil = new THREE.Mesh(new THREE.SphereGeometry(0.04, 8, 8), pupilMat);
      pupil.position.set(side * 0.15, 2.35, 0.39);
      pupil.name = side === -1 ? 'pupilL' : 'pupilR';
      group.add(pupil);
    }

    // Mouth
    const mouthGeo = new THREE.SphereGeometry(0.06, 12, 8);
    const mouthMat = new THREE.MeshBasicMaterial({ color: 0x333333 });
    const mouth = new THREE.Mesh(mouthGeo, mouthMat);
    mouth.position.set(0, 2.18, 0.36);
    mouth.scale.set(1, 0.4, 0.5);
    mouth.name = 'mouth';
    group.add(mouth);

    // Arms
    const armGeo = new THREE.CylinderGeometry(0.08, 0.08, 0.7, 8);
    for (const side of [-1, 1]) {
      const arm = new THREE.Mesh(armGeo, createRobotMat());
      arm.position.set(side * 0.55, 1.2, 0);
      arm.rotation.z = side * 0.15;
      arm.name = side === -1 ? 'armL' : 'armR';
      group.add(arm);
    }

    // Glow ring at feet (gradient map + pulse in update)
    const ringGeo = new THREE.RingGeometry(0.5, 0.66, 48);
    const ringTex = createRingGradientTexture(def.color);
    const ringMat = new THREE.MeshBasicMaterial({
      map: ringTex,
      color: 0xffffff,
      transparent: true,
      opacity: 0.38,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.02;
    ring.name = 'ring';
    group.add(ring);

    // Energy field
    const fieldGeo = new THREE.SphereGeometry(1.15, 32, 24);
    const fieldMat = new THREE.MeshStandardMaterial({
      color: def.color,
      emissive: def.color,
      emissiveIntensity: 0.15,
      transparent: true,
      opacity: 0.03,
      roughness: 1,
      metalness: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    setBaseEmissive(fieldMat, 0.15);
    const energyField = new THREE.Mesh(fieldGeo, fieldMat);
    energyField.position.y = 1.25;
    energyField.name = 'energyField';
    group.add(energyField);

    // 3D speech bubble
    const speechGroup = new THREE.Group();
    speechGroup.position.set(0, 3.35, 0);
    speechGroup.name = 'speechBubble';
    const bubbleGeo = new RoundedBoxGeometry(0.75, 0.34, 0.48, 4, 0.08);
    const bubbleMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      emissive: def.color,
      transparent: true,
      opacity: 0.22,
      roughness: 0.15,
      metalness: 0.2,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    setBaseEmissive(bubbleMat, 0.55);
    const bubbleMesh = new THREE.Mesh(bubbleGeo, bubbleMat);
    bubbleMesh.name = 'speechBubbleMesh';
    speechGroup.add(bubbleMesh);

    const edgeGeo = new THREE.EdgesGeometry(bubbleGeo, 35);
    const edgeMat = new THREE.LineBasicMaterial({
      color: def.color,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
    });
    const edgeLines = new THREE.LineSegments(edgeGeo, edgeMat);
    edgeLines.name = 'speechBubbleEdges';
    speechGroup.add(edgeLines);

    const dotsSprite = this._createDotsSprite(def.color);
    dotsSprite.position.set(0, 0, 0.28);
    dotsSprite.name = 'speechDots';
    speechGroup.add(dotsSprite);

    speechGroup.scale.setScalar(0.001);
    group.add(speechGroup);

    // Thought cloud (3D bubble above head showing current focus)
    const thoughtGroup = new THREE.Group();
    thoughtGroup.position.set(0, 3.7, 0);
    thoughtGroup.name = 'thoughtCloud';

    const cloudParts = [
      { pos: [0, 0, 0], r: 0.35 },
      { pos: [-0.22, 0.08, 0.05], r: 0.22 },
      { pos: [0.24, 0.06, -0.03], r: 0.24 },
      { pos: [0.04, 0.18, 0.08], r: 0.18 },
      { pos: [-0.12, -0.12, 0.04], r: 0.16 },
    ];
    const cloudMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      emissive: def.color,
      emissiveIntensity: 0.4,
      transparent: true,
      opacity: 0.0,
      roughness: 0.4,
      metalness: 0.15,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    setBaseEmissive(cloudMat, 0.4);
    for (const cp of cloudParts) {
      const m = new THREE.Mesh(new THREE.SphereGeometry(cp.r, 12, 10), cloudMat);
      m.position.set(...cp.pos);
      thoughtGroup.add(m);
    }

    // Small trailing puffs connecting cloud to head
    const puffMat = cloudMat.clone();
    puffMat.opacity = 0;
    for (let i = 0; i < 3; i++) {
      const puff = new THREE.Mesh(new THREE.SphereGeometry(0.04 + i * 0.02, 8, 8), puffMat);
      puff.position.set(0, -0.35 - i * 0.18, 0);
      puff.name = `puff${i}`;
      thoughtGroup.add(puff);
    }

    // Text label inside the cloud
    const thoughtTextSprite = this._createThoughtText('', def.color);
    thoughtTextSprite.position.set(0, 0.02, 0.3);
    thoughtTextSprite.name = 'thoughtText';
    thoughtGroup.add(thoughtTextSprite);

    thoughtGroup.scale.setScalar(0.001);
    group.add(thoughtGroup);

    // Name labels
    const label = this._createLabel(def.name, def.color);
    label.position.y = 3.0;
    group.add(label);

    const roleLabel = this._createLabel(def.role, 0x888888, 0.4);
    roleLabel.position.y = 2.75;
    group.add(roleLabel);

    // Focus label (shows current task/role above name)
    const focusLabel = this._createFocusLabel('Bekliyor', def.color);
    focusLabel.position.y = 3.15;
    focusLabel.name = 'focusLabel';
    group.add(focusLabel);

    this.scene.add(group);
    return group;
  }

  _createThoughtText(text, color) {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 128;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, 512, 128);
    if (text) {
      ctx.shadowColor = `#${new THREE.Color(color).getHexString()}`;
      ctx.shadowBlur = 8;
      ctx.font = 'bold 26px Segoe UI, sans-serif';
      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const maxLen = 30;
      const display = text.length > maxLen ? text.substring(0, maxLen) + '...' : text;
      ctx.fillText(display, 256, 64);
    }
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false });
    const sprite = new THREE.Sprite(mat);
    sprite.scale.set(1.6, 0.4, 1);
    return sprite;
  }

  _createFocusLabel(text, color) {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, 512, 64);
    ctx.font = 'bold 20px Segoe UI, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillStyle = `#${new THREE.Color(color).getHexString()}88`;
    ctx.fillText(text, 256, 38);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false });
    const sprite = new THREE.Sprite(mat);
    sprite.scale.set(1.4, 0.35, 1);
    return sprite;
  }

  _createDotsSprite(color) {
    const canvas = document.createElement('canvas');
    canvas.width = 128;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');
    ctx.font = 'bold 42px Segoe UI, sans-serif';
    ctx.fillStyle = `#${new THREE.Color(color).getHexString()}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('...', 64, 34);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.SpriteMaterial({
      map: texture,
      transparent: true,
      depthTest: true,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.scale.set(0.45, 0.22, 1);
    return sprite;
  }

  _createLabel(text, color, scale = 0.6) {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');
    ctx.font = 'bold 28px Segoe UI, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillStyle = `#${new THREE.Color(color).getHexString()}`;
    ctx.fillText(text, 128, 40);

    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.SpriteMaterial({
      map: texture,
      transparent: true,
      depthTest: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.scale.set(scale * 2, scale * 0.5, 1);
    return sprite;
  }

  setSpeaking(avatarId, speaking) {
    const avatar = this.avatars[avatarId];
    if (avatar) {
      avatar.userData.speaking = speaking;
    }
  }

  /** Ajan zinciri: ilgili 3D avatar halkasini gecici olarak hizlandir */
  setChainAgent(agentId, phase) {
    const aid = AGENT_TO_AVATAR[agentId] || 'ollama';
    if (phase === 'start') {
      this._chainAvatarId = aid;
      this._chainUntil = performance.now() + 4000;
    }
  }

  setThought(avatarId, text) {
    const avatar = this.avatars[avatarId];
    if (!avatar) return;
    avatar.userData.thoughtText = text || '';
    avatar.userData.thoughtVisible = !!text;
    const def = AVATAR_DEFS[avatarId];
    const cloud = avatar.getObjectByName('thoughtCloud');
    if (!cloud) return;
    const oldSprite = cloud.getObjectByName('thoughtText');
    if (oldSprite) {
      if (oldSprite.material?.map) oldSprite.material.map.dispose();
      if (oldSprite.material) oldSprite.material.dispose();
      cloud.remove(oldSprite);
    }
    const newSprite = this._createThoughtText(text, def.color);
    newSprite.position.set(0, 0.02, 0.3);
    newSprite.name = 'thoughtText';
    cloud.add(newSprite);
  }

  setFocus(avatarId, text) {
    const avatar = this.avatars[avatarId];
    if (!avatar) return;
    const def = AVATAR_DEFS[avatarId];
    const old = avatar.getObjectByName('focusLabel');
    if (old) {
      if (old.material?.map) old.material.map.dispose();
      if (old.material) old.material.dispose();
      avatar.remove(old);
    }
    const label = this._createFocusLabel(text, def.color);
    label.position.y = 3.15;
    label.name = 'focusLabel';
    avatar.add(label);
  }

  _finalizeMeshEmissive(mesh) {
    if (!mesh.isMesh) return;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    const ho = mesh.userData.hovered === true ? 2.4 : 1;
    for (const m of mats) {
      if (!m || m.userData.baseEmissiveIntensity === undefined) continue;
      const v = m.userData.animatedEmissive ?? m.userData.baseEmissiveIntensity;
      m.emissiveIntensity = v * ho;
      delete m.userData.animatedEmissive;
    }
  }

  update() {
    const t = this.clock.getElapsedTime();

    for (const [id, avatar] of Object.entries(this.avatars)) {
      const phase = id === 'proto' ? Math.PI : 0;
      const speaking = avatar.userData.speaking;

      const body = avatar.getObjectByName('body');
      const head = avatar.getObjectByName('head');
      const armL = avatar.getObjectByName('armL');
      const armR = avatar.getObjectByName('armR');
      const ring = avatar.getObjectByName('ring');
      const chainBoost = (this._chainUntil > performance.now() && this._chainAvatarId === id) ? 2.8 : 1;
      const mouth = avatar.getObjectByName('mouth');
      const speechBubble = avatar.getObjectByName('speechBubble');
      const energyField = avatar.getObjectByName('energyField');
      const antennaTip = avatar.getObjectByName('antennaTip');
      const bubbleEdges = speechBubble?.getObjectByName('speechBubbleEdges');
      const dots = speechBubble?.getObjectByName('speechDots');

      // Base float
      avatar.position.y = Math.sin(t * 1.2 + phase) * 0.05;

      // Idle breathing (body scale pulse)
      if (body) {
        const breath = 1 + Math.sin(t * 1.8 + phase) * 0.018;
        body.scale.set(1, breath, 1);
      }

      if (speaking && body) {
        body.rotation.z = Math.sin(t * 2.2 + phase) * 0.06;
        body.rotation.x = Math.sin(t * 1.7 + phase) * 0.025;
      } else if (body) {
        body.rotation.z = THREE.MathUtils.lerp(body.rotation.z, 0, 0.08);
        body.rotation.x = THREE.MathUtils.lerp(body.rotation.x, 0, 0.08);
      }

      if (head) {
        if (speaking) {
          head.rotation.y = Math.sin(t * 0.9 + phase) * 0.12;
          head.rotation.x = Math.sin(t * 5.5 + phase) * 0.14;
        } else {
          head.rotation.y =
            Math.sin(t * 0.35 + phase) * 0.22 + Math.sin(t * 0.11 + phase * 0.5) * 0.12;
          head.rotation.x = Math.sin(t * 0.9 + phase) * 0.04;
        }
      }

      if (armL && armR) {
        if (speaking) {
          const wave = Math.sin(t * 4 + phase);
          armL.rotation.x = -0.35 * Math.max(0, wave);
          armR.rotation.x = 0.35 * Math.max(0, -wave);
          armL.rotation.z = -0.15 + Math.sin(t * 3 + phase) * 0.12;
          armR.rotation.z = 0.15 - Math.sin(t * 3 + phase + Math.PI) * 0.12;
        } else {
          armL.rotation.x = THREE.MathUtils.lerp(armL.rotation.x, 0, 0.1);
          armR.rotation.x = THREE.MathUtils.lerp(armR.rotation.x, 0, 0.1);
          armL.rotation.z = -0.15 + Math.sin(t * 1.5 + phase) * 0.08;
          armR.rotation.z = 0.15 - Math.sin(t * 1.5 + phase) * 0.08;
        }
      }

      if (ring) {
        ring.rotation.z = t * 0.65 * chainBoost + phase;
        const pulse = 0.5 + Math.sin(t * 2.4 + phase) * 0.5;
        ring.material.opacity = 0.22 + pulse * 0.22 + (chainBoost > 1 ? 0.12 : 0);
        const s = 1 + Math.sin(t * 1.9 + phase) * 0.07;
        ring.scale.set(s, s, 1);
      }

      if (mouth) {
        if (speaking) {
          const s = 0.4 + Math.abs(Math.sin(t * 10 + phase)) * 1.15;
          mouth.scale.y = s;
        } else {
          mouth.scale.y = 0.4;
        }
      }

      // Speech bubble scale
      if (speechBubble) {
        const target = speaking ? 1 : 0;
        avatar.userData.speechBubbleScale = THREE.MathUtils.lerp(
          avatar.userData.speechBubbleScale,
          target,
          0.1,
        );
        const sc = Math.max(0.001, avatar.userData.speechBubbleScale);
        speechBubble.scale.setScalar(sc);
        speechBubble.position.y = 3.35 + Math.sin(t * 2 + phase) * 0.02 * sc;
        if (dots && speaking) {
          dots.material.opacity = 0.4 + Math.sin(t * 5) * 0.35;
        } else if (dots) {
          dots.material.opacity = 1;
        }
        const bubbleMesh = speechBubble.getObjectByName('speechBubbleMesh');
        if (bubbleMesh && bubbleMesh.material.userData.baseEmissiveIntensity !== undefined) {
          const bump = speaking ? 1 + Math.sin(t * 4 + phase) * 0.2 : 1;
          bubbleMesh.material.userData.animatedEmissive =
            bubbleMesh.material.userData.baseEmissiveIntensity * bump;
        }
        if (bubbleEdges && speaking) {
          bubbleEdges.material.opacity = 0.55 + Math.sin(t * 3.5 + phase) * 0.3;
        } else if (bubbleEdges) {
          bubbleEdges.material.opacity = 0.85 * avatar.userData.speechBubbleScale;
        }
      }

      if (energyField) {
        const pulse = 1 + Math.sin(t * 1.35 + phase) * 0.045;
        energyField.scale.setScalar(pulse);
        if (energyField.material.userData.baseEmissiveIntensity !== undefined) {
          const eb = energyField.material.userData.baseEmissiveIntensity;
          energyField.material.userData.animatedEmissive = eb * (1 + Math.sin(t * 2 + phase) * 0.25);
        }
      }

      // Thought cloud animation
      const thoughtCloud = avatar.getObjectByName('thoughtCloud');
      if (thoughtCloud) {
        const showThought = avatar.userData.thoughtVisible === true;
        const targetScale = showThought ? 1 : 0;
        const curScale = thoughtCloud.scale.x;
        const newScale = THREE.MathUtils.lerp(curScale, targetScale, 0.06);
        thoughtCloud.scale.setScalar(Math.max(0.001, newScale));
        thoughtCloud.position.y = 3.7 + Math.sin(t * 0.8 + phase) * 0.08;
        thoughtCloud.rotation.y = Math.sin(t * 0.3 + phase) * 0.06;
        thoughtCloud.traverse(child => {
          if (child.isMesh && child.material.transparent) {
            child.material.opacity = newScale * 0.75;
          }
        });
      }

      if (antennaTip && antennaTip.material.userData.baseEmissiveIntensity !== undefined) {
        const base = antennaTip.material.userData.baseEmissiveIntensity;
        antennaTip.material.userData.animatedEmissive =
          base +
          (speaking ? Math.sin(t * 5 + phase) * 0.45 + 0.35 : Math.sin(t * 1.5 + phase) * 0.12);
      }

      avatar.traverse((child) => this._finalizeMeshEmissive(child));
    }
  }

  getClickableObjects() {
    if (this._clickableCache) return this._clickableCache;
    const objs = [];
    for (const avatar of Object.values(this.avatars)) {
      avatar.traverse((child) => {
        if (child.isMesh) {
          child.userData.avatarId = avatar.userData.id;
          objs.push(child);
        }
      });
    }
    this._clickableCache = objs;
    return objs;
  }
}
