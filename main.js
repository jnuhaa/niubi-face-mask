import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import {
  FaceLandmarker,
  HandLandmarker,
  FilesetResolver,
} from "@mediapipe/tasks-vision";

const FACE_LANDMARKER_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const HAND_LANDMARKER_MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const VISION_WASM_URL = "/node_modules/@mediapipe/tasks-vision/wasm";
const INDEX_FINGER_TIP = 8;

const video = document.querySelector("#webcam");
const canvas = document.querySelector("#threeCanvas");
const debugCanvas = document.querySelector("#debugCanvas");
const debugContext = debugCanvas.getContext("2d");
const stage = document.querySelector("#stage");
const startButton = document.querySelector("#startButton");
const resetButton = document.querySelector("#resetButton");
const statusText = document.querySelector("#statusText");
const modelSelect = document.querySelector("#modelSelect");
const contextText = document.querySelector("#contextText");
const permissionText = document.querySelector("#permissionText");
const maskStateText = document.querySelector("#maskStateText");
const anchorStateText = document.querySelector("#anchorStateText");
const anchorPositionText = document.querySelector("#anchorPositionText");
const anchorScaleText = document.querySelector("#anchorScaleText");
const anchorRotationText = document.querySelector("#anchorRotationText");
const errorLog = document.querySelector("#errorLog");
const scaleInput = document.querySelector("#scaleInput");
const offsetXInput = document.querySelector("#offsetXInput");
const offsetYInput = document.querySelector("#offsetYInput");
const offsetZInput = document.querySelector("#offsetZInput");
const rotateXInput = document.querySelector("#rotateXInput");
const rotateYInput = document.querySelector("#rotateYInput");
const scaleValue = document.querySelector("#scaleValue");
const offsetXValue = document.querySelector("#offsetXValue");
const offsetYValue = document.querySelector("#offsetYValue");
const offsetZValue = document.querySelector("#offsetZValue");
const rotateXValue = document.querySelector("#rotateXValue");
const rotateYValue = document.querySelector("#rotateYValue");
const showModelInput = document.querySelector("#showModelInput");
const wireframeInput = document.querySelector("#wireframeInput");
const showAxesInput = document.querySelector("#showAxesInput");
const showProbeInput = document.querySelector("#showProbeInput");
const showLandmarksInput = document.querySelector("#showLandmarksInput");
const lockModelInput = document.querySelector("#lockModelInput");
const scenePreviewInput = document.querySelector("#scenePreviewInput");
const wingFlapInput = document.querySelector("#wingFlapInput");

let animationFrameId = 0;
let videoStream = null;
let faceLandmarker = null;
let handLandmarker = null;
let lastVideoTime = -1;
let trackingReady = false;
let modelRoot = null;
let currentStatus = "";
let smoothedPosition = new THREE.Vector3();
let smoothedQuaternion = new THREE.Quaternion();
let smoothedScale = new THREE.Vector3(1, 1, 1);
let hasSmoothedPose = false;
let cachedPoints = null;
let cachedFaceBlendshapes = null;
let cachedHandLandmarks = null;
let trackingSource = null;

const FLY_IN = {
  state: "idle",
  startTime: 0,
  durationMs: 1800,
  startScaleFactor: 0.18,
  cornerX: 0.1,
  cornerY: 0.1,
  startDepth: 520,
  startPosition: new THREE.Vector3(),
  startScale: new THREE.Vector3(),
  startQuaternion: new THREE.Quaternion(),
};

function easeOutCubic(t) {
  return 1 - (1 - t) ** 3;
}

function getFlyInStartPosition() {
  const sx = stage.clientWidth * FLY_IN.cornerX;
  const sy = stage.clientHeight * FLY_IN.cornerY;
  return screenToWorld(sx, sy, FLY_IN.startDepth);
}

const modelFiles = import.meta.glob("./masks/*.{glb,gltf}", {
  eager: true,
  query: "?url",
  import: "default",
});

const glbKeys = Object.keys(modelFiles);
const defaultModelKey = glbKeys.length > 0 ? glbKeys[0] : "debug-cube";

let currentModelKey = defaultModelKey;

const availableModels = [
  { key: "debug-cube", label: "debug cube", type: "debug" },
  ...Object.entries(modelFiles).map(([path, url]) => ({
    key: path,
    label: path.split("/").pop(),
    type: "gltf",
    url,
  })),
];

const defaultTweaks = {
  scale: 5.5,
  offsetX: 0,
  offsetY: -0.1,
  offsetZ: 0,
  rotateX: 0,
  rotateY: 0,
};

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 1, 5000);
camera.position.set(0, 0, 900);
camera.lookAt(0, 0, 0);

const ambientLight = new THREE.AmbientLight(0xffffff, 1.8);
scene.add(ambientLight);

const keyLight = new THREE.DirectionalLight(0xffffff, 1.2);
keyLight.position.set(0, 0, 1);
scene.add(keyLight);

const anchor = new THREE.Group();
anchor.visible = false;
scene.add(anchor);

const loader = new GLTFLoader();

const axesHelper = new THREE.AxesHelper(80);
axesHelper.visible = false;
anchor.add(axesHelper);

const probe = new THREE.Mesh(
  new THREE.SphereGeometry(16, 16, 16),
  new THREE.MeshNormalMaterial(),
);
probe.visible = false;
anchor.add(probe);

function setStatus(text) {
  if (text === currentStatus) {
    return;
  }

  currentStatus = text;
  statusText.textContent = text;
}

function setError(error) {
  if (!error) {
    errorLog.textContent = "No errors.";
    return;
  }

  if (error instanceof Error) {
    errorLog.textContent = `${error.name}: ${error.message}`;
    return;
  }

  errorLog.textContent = String(error);
}

function updateValueLabels() {
  scaleValue.textContent = Number(scaleInput.value).toFixed(2);
  offsetXValue.textContent = Number(offsetXInput.value).toFixed(2);
  offsetYValue.textContent = Number(offsetYInput.value).toFixed(2);
  offsetZValue.textContent = Number(offsetZInput.value).toFixed(2);
  rotateXValue.textContent = Number(rotateXInput.value).toFixed(2);
  rotateYValue.textContent = Number(rotateYInput.value).toFixed(2);
}

function getVideoCoverMetrics() {
  const stageWidth = stage.clientWidth;
  const stageHeight = stage.clientHeight;
  const videoWidth = video.videoWidth || 1;
  const videoHeight = video.videoHeight || 1;
  const scale = Math.max(stageWidth / videoWidth, stageHeight / videoHeight);
  const drawWidth = videoWidth * scale;
  const drawHeight = videoHeight * scale;

  return {
    stageWidth,
    stageHeight,
    drawWidth,
    drawHeight,
    offsetX: (stageWidth - drawWidth) / 2,
    offsetY: (stageHeight - drawHeight) / 2,
  };
}

function landmarkToScreen(point) {
  const metrics = getVideoCoverMetrics();

  return {
    x: metrics.offsetX + (1 - point.x) * metrics.drawWidth,
    y: metrics.offsetY + point.y * metrics.drawHeight,
  };
}

function drawLandmarks(points) {
  debugContext.clearRect(0, 0, debugCanvas.width, debugCanvas.height);

  if (!showLandmarksInput.checked || !points) {
    return;
  }

  debugContext.fillStyle = "#00ff88";
  for (const point of points) {
    const screen = landmarkToScreen(point);
    debugContext.beginPath();
    debugContext.arc(screen.x, screen.y, 2.5, 0, Math.PI * 2);
    debugContext.fill();
  }
}

function updateMaterialDebug() {
  if (modelRoot) {
    modelRoot.visible = showModelInput.checked;
    modelRoot.traverse((child) => {
      if (!child.isMesh || !child.material) {
        return;
      }

      child.material.wireframe = wireframeInput.checked;
      child.material.needsUpdate = true;
    });
  }

  axesHelper.visible = showAxesInput.checked;
  probe.visible = showProbeInput.checked;
  const label = availableModels.find((item) => item.key === currentModelKey)?.label ?? currentModelKey;
  maskStateText.textContent = modelRoot
    ? `${label}${showModelInput.checked ? "" : " hidden"}`
    : "not loaded";
}

function applyTweaks() {
  updateValueLabels();
  updateMaterialDebug();
}

function resetTweaks() {
  scaleInput.value = String(defaultTweaks.scale);
  offsetXInput.value = String(defaultTweaks.offsetX);
  offsetYInput.value = String(defaultTweaks.offsetY);
  offsetZInput.value = String(defaultTweaks.offsetZ);
  rotateXInput.value = String(defaultTweaks.rotateX);
  rotateYInput.value = String(defaultTweaks.rotateY);
  applyTweaks();
}

function createDebugCube() {
  return new THREE.Mesh(
    new THREE.BoxGeometry(1, 1, 1),
    new THREE.MeshNormalMaterial(),
  );
}

async function loadSelectedModel() {
  const selected = availableModels.find((item) => item.key === modelSelect.value) ?? availableModels[0];
  currentModelKey = selected.key;

  if (modelRoot) {
    anchor.remove(modelRoot);
    modelRoot.traverse?.((child) => {
      if (child.isMesh) {
        child.geometry?.dispose?.();
        if (Array.isArray(child.material)) {
          child.material.forEach((material) => material.dispose?.());
        } else {
          child.material?.dispose?.();
        }
      }
    });
  }

  if (selected.type === "debug") {
    modelRoot = createDebugCube();
  } else {
    const gltf = await loader.loadAsync(selected.url);
    modelRoot = new THREE.Group();
    gltf.scene.rotation.z = Math.PI;
    modelRoot.add(gltf.scene);
  }

  anchor.add(modelRoot);
  initMaskVertexDeformation();
  updateMaterialDebug();
}

function resizeStage() {
  const width = stage.clientWidth;
  const height = stage.clientHeight;

  renderer.setSize(width, height, false);
  debugCanvas.width = width;
  debugCanvas.height = height;
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}

function updateDebugReadout() {
  anchorPositionText.textContent = `${anchor.position.x.toFixed(1)}, ${anchor.position.y.toFixed(1)}, ${anchor.position.z.toFixed(1)}`;
  anchorScaleText.textContent = `${anchor.scale.x.toFixed(1)}, ${anchor.scale.y.toFixed(1)}, ${anchor.scale.z.toFixed(1)}`;
  anchorRotationText.textContent = `${anchor.rotation.x.toFixed(2)}, ${anchor.rotation.y.toFixed(2)}, ${anchor.rotation.z.toFixed(2)}`;
}

function getFocalLengthPx() {
  return (stage.clientHeight / 2) / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
}

function screenToWorld(screenX, screenY, depthZ) {
  const focalLengthPx = getFocalLengthPx();
  const cameraToObject = camera.position.z - depthZ;

  return new THREE.Vector3(
    ((screenX - stage.clientWidth / 2) * cameraToObject) / focalLengthPx,
    ((stage.clientHeight / 2 - screenY) * cameraToObject) / focalLengthPx,
    depthZ,
  );
}

function landmarkToMetric(point) {
  const screen = landmarkToScreen(point);

  return new THREE.Vector3(
    screen.x - stage.clientWidth / 2,
    stage.clientHeight / 2 - screen.y,
    -point.z * stage.clientWidth,
  );
}

function applyFacialParamsToMask() {
  if (modelRoot) modelRoot.scale.set(1, 1, 1);
}

// Wing flap: back-and-forth (Z) motion using cos(abs(x)-t) - cos(abs(x)+t)
// Ref: https://realtimevfx.com/t/butterfly-wings-flap-materials-help/6753/2
const WING_FLAP_FREQ = 1.2;
const WING_FLAP_FLYING_FREQ = 15;
const WING_FLAP_AMPLITUDE = 0.11;
const PULSE_AMPLITUDE = 0.012;
const PULSE_FREQ = 0.7;

function initMaskVertexDeformation() {
  if (!modelRoot) return;
  modelRoot.traverse((child) => {
    if (!child.isMesh || !child.geometry) return;
    const geo = child.geometry;
    if (!geo.attributes.position) return;
    const pos = geo.attributes.position;
    if (pos.array && !child.userData._basePositions) {
      const base = new Float32Array(pos.count * 3);
      base.set(pos.array, 0);
      child.userData._basePositions = base;
      const posArray = pos.array;
      const n = posArray.length / 3;
      const bounds = { minX: Infinity, maxX: -Infinity, minY: Infinity, maxY: -Infinity };
      for (let i = 0; i < n; i++) {
        const x = posArray[i * 3];
        const y = posArray[i * 3 + 1];
        if (x < bounds.minX) bounds.minX = x;
        if (x > bounds.maxX) bounds.maxX = x;
        if (y < bounds.minY) bounds.minY = y;
        if (y > bounds.maxY) bounds.maxY = y;
      }
      child.userData._bounds = bounds;
    }
  });
}

function applyVertexDeformation(time) {
  if (!modelRoot) return;
  const doFlap = wingFlapInput?.checked;
  const tSec = time ?? performance.now() / 1000;
  const effectiveFreq =
    FLY_IN.state === "flying" ? WING_FLAP_FLYING_FREQ : WING_FLAP_FREQ;
  const t = tSec * effectiveFreq;

  if (!doFlap) {
    resetVertexDeformation();
  } else {
  modelRoot.traverse((child) => {
    if (!child.isMesh || !child.userData._basePositions) return;
    const geo = child.geometry;
    const pos = geo.attributes.position;
    const base = child.userData._basePositions;
    const bounds = child.userData._bounds;
    if (!pos || !base || pos.count !== base.length / 3) return;

    const posArray = pos.array;
    const n = pos.count;
    const spanX = (bounds?.maxX ?? 1) - (bounds?.minX ?? -1) || 1;

    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      posArray[i3] = base[i3];
      posArray[i3 + 1] = base[i3 + 1];
      posArray[i3 + 2] = base[i3 + 2];

      const x = base[i3];
      const distNorm = Math.min(Math.abs(x) / (spanX * 0.5 + 0.01), 1);
      const wingAmount = Math.pow(distNorm, 1.4);
      const lift = Math.pow(Math.sin(t), 2);
      const zFlap = WING_FLAP_AMPLITUDE * wingAmount * lift;
      posArray[i3 + 2] += zFlap;
    }
    pos.needsUpdate = true;
    if (geo.attributes.normal) geo.computeVertexNormals();
  });
  }

  if (anchor.visible && modelRoot.scale.x > 0) {
    const pulse = PULSE_AMPLITUDE * Math.sin(tSec * PULSE_FREQ);
    const sx = modelRoot.scale.x;
    const sy = modelRoot.scale.y;
    const sz = modelRoot.scale.z;
    const m = 1 + pulse;
    modelRoot.scale.set(sx * m, sy * m, sz * m);
  }
}

function resetVertexDeformation() {
  if (!modelRoot) return;
  modelRoot.traverse((child) => {
    if (!child.isMesh || !child.userData._basePositions) return;
    const pos = child.geometry.attributes.position;
    const base = child.userData._basePositions;
    if (pos?.array && base) pos.array.set(base);
    if (pos) pos.needsUpdate = true;
    if (child.geometry?.attributes?.normal) child.geometry.computeVertexNormals();
  });
}

function setAnchorPose(position, quaternion, scale) {
  if (!hasSmoothedPose) {
    smoothedPosition.copy(position);
    smoothedQuaternion.copy(quaternion);
    smoothedScale.copy(scale);
    hasSmoothedPose = true;
  } else {
    smoothedPosition.lerp(position, 0.35);
    smoothedQuaternion.slerp(quaternion, 0.35);
    smoothedScale.lerp(scale, 0.35);
  }

  anchor.position.copy(smoothedPosition);
  anchor.quaternion.copy(smoothedQuaternion);
  anchor.scale.copy(smoothedScale);
}

async function setupFaceLandmarker() {
  if (faceLandmarker) {
    return faceLandmarker;
  }

  const vision = await FilesetResolver.forVisionTasks(VISION_WASM_URL);
  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: FACE_LANDMARKER_MODEL,
    },
    runningMode: "VIDEO",
    numFaces: 1,
    outputFaceBlendshapes: false,
    outputFacialTransformationMatrixes: false,
  });

  return faceLandmarker;
}

async function setupHandLandmarker() {
  if (handLandmarker) return handLandmarker;
  const vision = await FilesetResolver.forVisionTasks(VISION_WASM_URL);
  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: HAND_LANDMARKER_MODEL },
    runningMode: "VIDEO",
    numHands: 1,
  });
  return handLandmarker;
}

async function startVideoStream() {
  if (videoStream) {
    return;
  }

  if (!window.isSecureContext) {
    throw new Error("Camera requires a secure context.");
  }

  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("navigator.mediaDevices.getUserMedia is not available.");
  }

  videoStream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: "user",
      width: { ideal: 1280 },
      height: { ideal: 960 },
    },
    audio: false,
  });

  video.srcObject = videoStream;
  await video.play();
  resizeStage();
}

async function checkBrowserSupport() {
  contextText.textContent = window.isSecureContext ? "secure" : "not secure";

  if (!navigator.mediaDevices?.getUserMedia) {
    permissionText.textContent = "media unavailable";
    return;
  }

  if (!navigator.permissions?.query) {
    permissionText.textContent = "permission api unavailable";
    return;
  }

  try {
    const result = await navigator.permissions.query({ name: "camera" });
    permissionText.textContent = result.state;
    result.onchange = () => {
      permissionText.textContent = result.state;
    };
  } catch {
    permissionText.textContent = "cannot query";
  }
}

async function enableTracking() {
  if (trackingReady) {
    return;
  }

  setStatus("Loading tracker...");
  await setupFaceLandmarker();
  await setupHandLandmarker();
  await loadSelectedModel();
  trackingReady = true;
}

function placeCubeFromFace(points, faceBlendshapes = null) {
  const leftEye2D = landmarkToScreen(points[33]);
  const rightEye2D = landmarkToScreen(points[263]);
  const nose2D = landmarkToScreen(points[1]);
  const eyeDistance = Math.max(
    40,
    Math.hypot(rightEye2D.x - leftEye2D.x, rightEye2D.y - leftEye2D.y),
  );

  if (scenePreviewInput.checked) {
    anchor.position.set(0, 0, Number(offsetZInput.value) * 200);
    anchor.rotation.set(Number(rotateXInput.value), Number(rotateYInput.value), 0);
    anchor.scale.setScalar(120 * Number(scaleInput.value));
    if (modelRoot) modelRoot.scale.set(1, 1, 1);
    anchor.visible = true;
    anchorStateText.textContent = "scene preview";
    updateDebugReadout();
    return;
  }

  const nose = points[1];
  const forehead = points[10];
  const chin = points[152];
  const leftTemple = points[234];
  const rightTemple = points[454];

  const leftEye = landmarkToMetric(points[33]);
  const rightEye = landmarkToMetric(points[263]);
  const foreheadMetric = landmarkToMetric(forehead);
  const chinMetric = landmarkToMetric(chin);
  const noseMetric = landmarkToMetric(nose);
  const leftTempleMetric = landmarkToMetric(leftTemple);
  const rightTempleMetric = landmarkToMetric(rightTemple);

  const xAxis = rightEye.clone().sub(leftEye).normalize();
  const vertical = chinMetric.clone().sub(foreheadMetric).normalize();
  const zAxis = new THREE.Vector3().crossVectors(xAxis, vertical).normalize();
  const yAxis = new THREE.Vector3().crossVectors(zAxis, xAxis).normalize();

  const basis = new THREE.Matrix4().makeBasis(xAxis, yAxis, zAxis);
  const landmarkQuaternion = new THREE.Quaternion().setFromRotationMatrix(basis);
  const tweakQuaternion = new THREE.Quaternion().setFromEuler(
    new THREE.Euler(
      Number(rotateXInput.value),
      Number(rotateYInput.value),
      0,
      "XYZ",
    ),
  );
  const finalQuaternion = landmarkQuaternion.multiply(tweakQuaternion);

  const templeDistance = rightTempleMetric.distanceTo(leftTempleMetric);
  const depthFromSize = THREE.MathUtils.clamp(900 - eyeDistance * 2.2, 250, 1100);
  const depthFromLandmark = THREE.MathUtils.clamp(
    500 + nose.z * 900 + Number(offsetZInput.value) * 300,
    150,
    1400,
  );
  const depthZ = (depthFromSize + depthFromLandmark) / 2;

  const centerX = lockModelInput.checked ? stage.clientWidth / 2 : nose2D.x;
  const centerY = lockModelInput.checked ? stage.clientHeight / 2 : nose2D.y;
  const offsetXPx = Number(offsetXInput.value) * stage.clientWidth;
  const offsetYPx = Number(offsetYInput.value) * stage.clientHeight;
  const worldPosition = screenToWorld(centerX + offsetXPx, centerY + offsetYPx, depthZ);
  const faceForwardOffset = new THREE.Vector3(0, 0, Number(offsetZInput.value) * 120)
    .applyQuaternion(finalQuaternion);
  worldPosition.add(faceForwardOffset);

  const worldScale = new THREE.Vector3().setScalar(
    Math.max(40, templeDistance * 0.55) * Number(scaleInput.value),
  );

  if (FLY_IN.state === "idle") {
    FLY_IN.state = "flying";
    FLY_IN.startTime = performance.now();
    FLY_IN.startPosition.copy(getFlyInStartPosition());
    FLY_IN.startScale.copy(worldScale).multiplyScalar(FLY_IN.startScaleFactor);
    FLY_IN.startQuaternion.copy(finalQuaternion);
  }

  if (FLY_IN.state === "flying") {
    const elapsed = performance.now() - FLY_IN.startTime;
    const progress = THREE.MathUtils.clamp(elapsed / FLY_IN.durationMs, 0, 1);
    const eased = easeOutCubic(progress);

    anchor.position.lerpVectors(FLY_IN.startPosition, worldPosition, eased);
    anchor.scale.lerpVectors(FLY_IN.startScale, worldScale, eased);
    anchor.quaternion.slerpQuaternions(
      FLY_IN.startQuaternion,
      finalQuaternion,
      eased,
    );

    if (progress >= 1) {
      FLY_IN.state = "landed";
      hasSmoothedPose = false;
    }
  } else {
    setAnchorPose(worldPosition, finalQuaternion, worldScale);
  }

  applyFacialParamsToMask();

  anchor.visible = true;
  anchorStateText.textContent =
    FLY_IN.state === "flying"
      ? "flying in…"
      : lockModelInput.checked
        ? "camera lock"
        : "3d landmark pose";
  updateDebugReadout();
}

const FINGER_SCALE_FACTOR = 0.35;
const FINGER_TILT_RAD = 0.15;
const FINGER_PAD_OFFSET = 0.02;

function placeOnFinger(handLandmarks) {
  const tip = handLandmarks[INDEX_FINGER_TIP];
  const wrist = handLandmarks[0];
  const tipMetric = landmarkToMetric(tip);
  const wristMetric = landmarkToMetric(wrist);

  const fingerDir = new THREE.Vector3()
    .subVectors(tipMetric, wristMetric)
    .normalize();

  const tip2D = landmarkToScreen(tip);
  const depthZ = THREE.MathUtils.clamp(
    400 + tip.z * 800 + Number(offsetZInput.value) * 200,
    200,
    1000,
  );

  let centerX = tip2D.x + Number(offsetXInput.value) * stage.clientWidth;
  let centerY = tip2D.y + Number(offsetYInput.value) * stage.clientHeight;

  const padOffset = FINGER_PAD_OFFSET * stage.clientWidth;
  centerX -= fingerDir.x * padOffset;
  centerY -= fingerDir.y * padOffset;

  const worldPosition = screenToWorld(centerX, centerY, depthZ);

  const fingerLength = Math.hypot(
    tip.x - wrist.x,
    tip.y - wrist.y,
    (tip.z - wrist.z) || 0.01,
  );
  const worldScale = new THREE.Vector3().setScalar(
    Math.max(25, fingerLength * 1200) * Number(scaleInput.value) * FINGER_SCALE_FACTOR,
  );

  const forward = new THREE.Vector3(0, 0, -1);
  const alignQuat = new THREE.Quaternion().setFromUnitVectors(
    forward,
    fingerDir.clone().negate(),
  );
  const tiltQuat = new THREE.Quaternion().setFromAxisAngle(
    fingerDir,
    FINGER_TILT_RAD,
  );
  const tweakQuat = new THREE.Quaternion().setFromEuler(
    new THREE.Euler(
      Number(rotateXInput.value),
      Number(rotateYInput.value),
      0,
      "XYZ",
    ),
  );
  const finalQuaternion = alignQuat.multiply(tiltQuat).multiply(tweakQuat);

  if (FLY_IN.state === "idle") {
    FLY_IN.state = "flying";
    FLY_IN.startTime = performance.now();
    FLY_IN.startPosition.copy(getFlyInStartPosition());
    FLY_IN.startScale.copy(worldScale).multiplyScalar(FLY_IN.startScaleFactor);
    FLY_IN.startQuaternion.copy(finalQuaternion);
  }

  if (FLY_IN.state === "flying") {
    const elapsed = performance.now() - FLY_IN.startTime;
    const progress = THREE.MathUtils.clamp(elapsed / FLY_IN.durationMs, 0, 1);
    const eased = easeOutCubic(progress);

    anchor.position.lerpVectors(FLY_IN.startPosition, worldPosition, eased);
    anchor.scale.lerpVectors(FLY_IN.startScale, worldScale, eased);
    anchor.quaternion.slerpQuaternions(
      FLY_IN.startQuaternion,
      finalQuaternion,
      eased,
    );

    if (progress >= 1) {
      FLY_IN.state = "landed";
      hasSmoothedPose = false;
    }
  } else {
    setAnchorPose(worldPosition, finalQuaternion, worldScale);
  }

  applyFacialParamsToMask();
  anchor.visible = true;
  anchorStateText.textContent =
    FLY_IN.state === "flying"
      ? "flying to finger…"
      : "on finger";
  updateDebugReadout();
}

function updateTracking() {
  if (
    !trackingReady ||
    !faceLandmarker ||
    !handLandmarker ||
    video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA
  ) {
    return;
  }

  const isNewFrame = video.currentTime !== lastVideoTime;
  const timestamp = performance.now();

  if (isNewFrame) {
    lastVideoTime = video.currentTime;
    const faceResult = faceLandmarker.detectForVideo(video, timestamp);
    const handResult = handLandmarker.detectForVideo(video, timestamp);
    cachedPoints = faceResult.faceLandmarks?.[0] ?? null;
    cachedFaceBlendshapes = faceResult.faceBlendshapes?.[0] ?? null;
    cachedHandLandmarks = handResult.landmarks?.[0] ?? null;
  }

  const handLandmarks = cachedHandLandmarks;
  const points = cachedPoints;
  const faceBlendshapes = cachedFaceBlendshapes;

  if (isNewFrame) drawLandmarks(points);

  if (handLandmarks) {
    if (trackingSource !== "hand") {
      trackingSource = "hand";
      FLY_IN.state = "idle";
    }
    placeOnFinger(handLandmarks);
    if (isNewFrame) setStatus("On finger");
    return;
  }

  if (points) {
    if (trackingSource !== "face") {
      trackingSource = "face";
      FLY_IN.state = "idle";
    }
    placeCubeFromFace(points, faceBlendshapes);
    if (isNewFrame) setStatus("Tracking face");
    return;
  }

  cachedPoints = null;
  cachedFaceBlendshapes = null;
  cachedHandLandmarks = null;
  trackingSource = null;
  anchor.visible = false;
  hasSmoothedPose = false;
  FLY_IN.state = "idle";
  if (modelRoot) modelRoot.scale.set(1, 1, 1);
  anchorStateText.textContent = "no hand or face";
  setStatus("Show face or hand");
}

async function enableCamera() {
  startButton.disabled = true;
  setError(null);

  await startVideoStream();
  setStatus("Camera on");
  startButton.textContent = "Camera Running";

  try {
    await enableTracking();
    setStatus("Tracking face");
  } catch (error) {
    setStatus("Camera on, tracking failed");
    setError(error);
  }

  renderFrame();
}

function renderFrame() {
  updateTracking();
  applyVertexDeformation(performance.now() / 1000);
  renderer.render(scene, camera);
  animationFrameId = window.requestAnimationFrame(renderFrame);
}

function handleVisibilityChange() {
  if (document.hidden && animationFrameId) {
    cancelAnimationFrame(animationFrameId);
    animationFrameId = 0;
  } else if (!document.hidden && videoStream && !animationFrameId) {
    renderFrame();
  }
}

window.addEventListener("resize", resizeStage);
window.addEventListener("orientationchange", resizeStage);
document.addEventListener("visibilitychange", handleVisibilityChange);

for (const input of [
  scaleInput,
  offsetXInput,
  offsetYInput,
  offsetZInput,
  rotateXInput,
  rotateYInput,
  showModelInput,
  wireframeInput,
  showAxesInput,
  showProbeInput,
  showLandmarksInput,
  lockModelInput,
  scenePreviewInput,
  wingFlapInput,
]) {
  input.addEventListener("input", applyTweaks);
  input.addEventListener("change", applyTweaks);
}

resetButton.addEventListener("click", resetTweaks);

modelSelect.addEventListener("change", async () => {
  try {
    await loadSelectedModel();
    applyTweaks();
  } catch (error) {
    setError(error);
  }
});

startButton.addEventListener("click", async () => {
  try {
    await enableCamera();
  } catch (error) {
    setStatus("Startup failed");
    setError(error);
    startButton.disabled = false;
    startButton.textContent = "Retry Camera";
  }
});

resetTweaks();
resizeStage();
for (const model of availableModels) {
  const option = document.createElement("option");
  option.value = model.key;
  option.textContent = model.label;
  modelSelect.append(option);
}
modelSelect.value = currentModelKey;
loadSelectedModel().catch(setError);
applyTweaks();
setStatus("Idle");
checkBrowserSupport();
