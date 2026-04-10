import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';

function makeTextSprite(text, color = '#00ffff') {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  canvas.width = 512;
  canvas.height = 128;
  ctx.fillStyle = 'rgba(0,0,0,0)';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = color;
  ctx.font = 'bold 44px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 256, 64);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: true });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(3.2, 0.8, 1);
  sprite.userData.canvas = canvas;
  sprite.userData.ctx = ctx;
  sprite.userData.texture = tex;
  return sprite;
}

function createHolographicScreen(scene, x, y, z, labelText) {
  const w = 2;
  const h = 1.5;

  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 384;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = 'rgba(6,10,28,0.65)';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = 'rgba(0,210,255,0.25)';
  ctx.strokeRect(2, 2, canvas.width - 4, canvas.height - 4);
  ctx.fillStyle = 'rgba(160,200,255,0.5)';
  ctx.font = '24px monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('—', canvas.width / 2, canvas.height / 2);

  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;

  const group = new THREE.Group();
  group.position.set(x, y, z);

  const planeGeo = new THREE.PlaneGeometry(w, h);
  const planeMat = new THREE.MeshBasicMaterial({
    map: tex,
    transparent: true,
    opacity: 0.92,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const screen = new THREE.Mesh(planeGeo, planeMat);
  group.add(screen);

  const edgeGeo = new THREE.EdgesGeometry(planeGeo);
  const border = new THREE.LineSegments(
    edgeGeo,
    new THREE.LineBasicMaterial({ color: 0x00ffff, transparent: true, opacity: 1 })
  );
  border.position.z = 0.002;
  group.add(border);

  const label = makeTextSprite(labelText);
  label.position.set(0, h * 0.5 + 0.45, 0);
  group.add(label);

  scene.add(group);

  return {
    group,
    screen,
    plane: screen,
    border,
    label,
    canvas,
    ctx,
    texture: tex,
    /** @param {string} text */
    setContent(text) {
      ctx.fillStyle = 'rgba(6,10,28,0.7)';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = 'rgba(0,210,255,0.35)';
      ctx.strokeRect(2, 2, canvas.width - 4, canvas.height - 4);
      ctx.fillStyle = 'rgba(180,220,255,0.85)';
      ctx.font = '22px monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const lines = String(text).split('\n');
      const lh = 26;
      const startY = canvas.height / 2 - ((lines.length - 1) * lh) / 2;
      lines.forEach((line, i) => {
        ctx.fillText(line.slice(0, 80), canvas.width / 2, startY + i * lh);
      });
      tex.needsUpdate = true;
    },
  };
}

export function createScene() {
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x0a0a1a, 0.015);

  const canvasContainer = document.getElementById('canvasArea') || document.body;
  const cw = canvasContainer.clientWidth || window.innerWidth;
  const ch = canvasContainer.clientHeight || window.innerHeight;

  const camera = new THREE.PerspectiveCamera(60, cw / ch, 0.1, 200);
  camera.position.set(0, 8, 14);
  camera.lookAt(0, 2, 0);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setSize(cw, ch);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.2;
  canvasContainer.prepend(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.05;
  controls.maxPolarAngle = Math.PI / 2.1;
  controls.minDistance = 5;
  controls.maxDistance = 40;
  controls.target.set(0, 2, 0);

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(cw, ch), 0.6, 0.4, 0.8);
  composer.addPass(bloom);

  // Ambient nebula (inside-out space backdrop)
  const nebulaGeo = new THREE.SphereGeometry(50, 48, 48);
  const nebulaMat = new THREE.MeshBasicMaterial({
    color: 0x12081e,
    transparent: true,
    opacity: 0.22,
    side: THREE.BackSide,
    depthWrite: false,
  });
  const nebula = new THREE.Mesh(nebulaGeo, nebulaMat);
  nebula.position.set(0, 4, 0);
  scene.add(nebula);

  const ambient = new THREE.AmbientLight(0x1a1a3e, 0.6);
  scene.add(ambient);

  const mainLight = new THREE.DirectionalLight(0x8888ff, 0.5);
  mainLight.position.set(5, 10, 5);
  scene.add(mainLight);

  const spotBlue = new THREE.SpotLight(0x00d2ff, 8, 30, Math.PI / 6, 0.5);
  spotBlue.position.set(-6, 8, -2);
  spotBlue.target.position.set(-4, 0, 0);
  scene.add(spotBlue, spotBlue.target);

  const spotPurple = new THREE.SpotLight(0x7b68ee, 8, 30, Math.PI / 6, 0.5);
  spotPurple.position.set(6, 8, -2);
  spotPurple.target.position.set(4, 0, 0);
  scene.add(spotPurple, spotPurple.target);

  // Ground + grid
  const gridHelper = new THREE.GridHelper(40, 40, 0x1a1a4e, 0x0d0d2a);
  scene.add(gridHelper);

  const groundGeo = new THREE.PlaneGeometry(40, 40);
  const groundMat = new THREE.MeshPhysicalMaterial({
    color: 0x080818,
    roughness: 0.7,
    metalness: 0.2,
    transparent: false,
  });
  const ground = new THREE.Mesh(groundGeo, groundMat);
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -0.01;
  scene.add(ground);

  // Ceiling cap
  const ceilingGeo = new THREE.PlaneGeometry(22, 22);
  const ceilingMat = new THREE.MeshBasicMaterial({
    color: 0x030308,
    transparent: true,
    opacity: 0.45,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const ceiling = new THREE.Mesh(ceilingGeo, ceilingMat);
  ceiling.rotation.x = Math.PI / 2;
  ceiling.position.y = 6;
  scene.add(ceiling);

  // Volumetric-style light beams (very transparent cones)
  const beamMat = new THREE.MeshBasicMaterial({
    color: 0x66ccff,
    transparent: true,
    opacity: 0.032,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
  });
  const beamSpecs = [
    { x: -6, z: -2, color: 0x00d2ff, opacity: 0.038 },
    { x: 6, z: -2, color: 0x7b68ee, opacity: 0.034 },
    { x: 0, z: 3, color: 0x5599ff, opacity: 0.028 },
  ];
  for (const spec of beamSpecs) {
    const beamGeo = new THREE.ConeGeometry(1.4, 5.5, 32, 1, true);
    const mat = beamMat.clone();
    mat.color.setHex(spec.color);
    mat.opacity = spec.opacity;
    const beam = new THREE.Mesh(beamGeo, mat);
    beam.rotation.x = Math.PI;
    beam.position.set(spec.x, 5.75, spec.z);
    scene.add(beam);
  }

  // Glass walls
  const wallMat = new THREE.MeshPhysicalMaterial({
    color: 0x1a1a4e,
    transparent: true,
    opacity: 0.08,
    roughness: 0.1,
    metalness: 0.3,
    transmission: 0.9,
  });
  const wallGeo = new THREE.BoxGeometry(0.05, 6, 20);
  for (const xPos of [-10, 10]) {
    const wall = new THREE.Mesh(wallGeo, wallMat);
    wall.position.set(xPos, 3, 0);
    scene.add(wall);
  }
  const backWallGeo = new THREE.BoxGeometry(20, 6, 0.05);
  const backWall = new THREE.Mesh(backWallGeo, wallMat);
  backWall.position.set(0, 3, -10);
  scene.add(backWall);

  // Holographic wall screens (back wall, slightly inside room)
  const screenZ = -9.88;
  const holographicScreens = [
    createHolographicScreen(scene, -4.2, 2.6, screenZ, 'SYSTEM STATUS'),
    createHolographicScreen(scene, 0, 2.6, screenZ, 'NEURAL NETWORK'),
    createHolographicScreen(scene, 4.2, 2.6, screenZ, 'KNOWLEDGE BASE'),
  ];

  // Glow strips
  const stripGeo = new THREE.BoxGeometry(20, 0.02, 0.05);
  const stripMat = new THREE.MeshBasicMaterial({ color: 0x00d2ff, transparent: true, opacity: 0.3 });
  for (const z of [-10, 10]) {
    const strip = new THREE.Mesh(stripGeo, stripMat);
    strip.position.set(0, 0.01, z);
    scene.add(strip);
  }

  // Central hologram pedestal + ring + wireframe brain
  const pedestalGeo = new THREE.CylinderGeometry(0.75, 0.85, 0.2, 40);
  const pedestalMat = new THREE.MeshStandardMaterial({
    color: 0x0a0a18,
    metalness: 0.85,
    roughness: 0.25,
    emissive: 0x001018,
    emissiveIntensity: 0.15,
  });
  const pedestal = new THREE.Mesh(pedestalGeo, pedestalMat);
  pedestal.position.y = 0.1;
  scene.add(pedestal);

  const ringGeo = new THREE.TorusGeometry(0.78, 0.04, 12, 48);
  const ringMat = new THREE.MeshBasicMaterial({ color: 0x00e5ff, transparent: true, opacity: 0.95 });
  const holoRing = new THREE.Mesh(ringGeo, ringMat);
  holoRing.rotation.x = Math.PI / 2;
  holoRing.position.y = 0.22;
  scene.add(holoRing);

  const brainGeo = new THREE.IcosahedronGeometry(0.75, 0);
  const brainMat = new THREE.MeshStandardMaterial({
    color: 0x020814,
    emissive: 0x00ddff,
    emissiveIntensity: 0.55,
    wireframe: true,
    transparent: true,
    opacity: 0.95,
  });
  const hologram = new THREE.Mesh(brainGeo, brainMat);
  hologram.position.y = 1.15;
  scene.add(hologram);

  // Particles (400 + 100 slower / larger)
  const particleCount = 400;
  const positions = new Float32Array(particleCount * 3);
  for (let i = 0; i < particleCount; i++) {
    positions[i * 3] = (Math.random() - 0.5) * 30;
    positions[i * 3 + 1] = Math.random() * 10;
    positions[i * 3 + 2] = (Math.random() - 0.5) * 30;
  }
  const particleGeo = new THREE.BufferGeometry();
  particleGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  const particleMat = new THREE.PointsMaterial({ color: 0x6666cc, size: 0.05, transparent: true, opacity: 0.7 });
  const particles = new THREE.Points(particleGeo, particleMat);
  scene.add(particles);

  const slowCount = 100;
  const slowPos = new Float32Array(slowCount * 3);
  for (let i = 0; i < slowCount; i++) {
    slowPos[i * 3] = (Math.random() - 0.5) * 28;
    slowPos[i * 3 + 1] = Math.random() * 9;
    slowPos[i * 3 + 2] = (Math.random() - 0.5) * 28;
  }
  const particleSlowGeo = new THREE.BufferGeometry();
  particleSlowGeo.setAttribute('position', new THREE.BufferAttribute(slowPos, 3));
  const particleSlowMat = new THREE.PointsMaterial({
    color: 0xaaccff,
    size: 0.12,
    transparent: true,
    opacity: 0.88,
    sizeAttenuation: true,
  });
  const particlesSlow = new THREE.Points(particleSlowGeo, particleSlowMat);
  scene.add(particlesSlow);

  window.addEventListener('resize', () => {
    const w = canvasContainer.clientWidth || window.innerWidth;
    const h = canvasContainer.clientHeight || window.innerHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    composer.setSize(w, h);
    bloom.resolution.set(w, h);
  });

  try {
    window.__newBrainHoloScreens = holographicScreens;
  } catch (_) {}

  return {
    scene,
    camera,
    renderer,
    controls,
    composer,
    particles,
    particlesSlow,
    hologram,
    holographicScreens,
  };
}
