import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { FaceLandmarker, HandLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import {
  initPostProcess,
  setEnabled,
  setPixelSize,
  setPostProcessOptions,
  renderPostProcess,
  resizePostProcess,
} from "./postprocess.js";

const FACE_LANDMARKER_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const HAND_LANDMARKER_MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const INDEX_FINGER_TIP = 8;
const VISION_WASM_URL = "/node_modules/@mediapipe/tasks-vision/wasm";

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

const smoothingInput = document.querySelector("#smoothingInput");
const smoothingValue = document.querySelector("#smoothingValue");
const asciiToggleInput = document.querySelector("#asciiToggleInput");
const pixelSizeInput = document.querySelector("#pixelSizeInput");
const pixelSizeValue = document.querySelector("#pixelSizeValue");
const charSpacingXInput = document.querySelector("#charSpacingXInput");
const charSpacingXValue = document.querySelector("#charSpacingXValue");
const charSpacingYInput = document.querySelector("#charSpacingYInput");
const charSpacingYValue = document.querySelector("#charSpacingYValue");
const charsetInput = document.querySelector("#charsetInput");
const charsetValue = document.querySelector("#charsetValue");
const customCharsetRow = document.querySelector("#customCharsetRow");
const customCharsetInput = document.querySelector("#customCharsetInput");
const customCharsetValue = document.querySelector("#customCharsetValue");
const brightnessInput = document.querySelector("#brightnessInput");
const brightnessValue = document.querySelector("#brightnessValue");
const contrastInput = document.querySelector("#contrastInput");
const contrastValue = document.querySelector("#contrastValue");
const invertInput = document.querySelector("#invertInput");
const colorModeInput = document.querySelector("#colorModeInput");
const colorModeValue = document.querySelector("#colorModeValue");
const customColorRow = document.querySelector("#customColorRow");
const customColorInput = document.querySelector("#customColorInput");
const customColorValue = document.querySelector("#customColorValue");
const asciiOpacityInput = document.querySelector("#asciiOpacityInput");
const asciiOpacityValue = document.querySelector("#asciiOpacityValue");
const maskAsciiInput = document.querySelector("#maskAsciiInput");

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
let currentModelKey = null;
let lastFaceDetectedAt = 0;
let hasLockedAnchorPosition = false;
let isStartingCamera = false;
const lockedAnchorPosition = new THREE.Vector3();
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

const trackingConfig = {
  worldUnitsPerCm: 10,
  scenePreviewDepthUnitsPerCm: 0.5,
  scaleReferenceMeters: 1,
  anchorBaseScale: 120,
  lostFaceHoldMs: 120,
  minAnchorZ: -1500,
  maxAnchorCameraPadding: 20,
};

const modelFiles = import.meta.glob("./masks/*.{glb,gltf}", {
  eager: true,
  query: "?url",
  import: "default",
});

const availableModels = [
  { key: "debug-cube", label: "debug cube", type: "debug" },
  ...Object.entries(modelFiles).map(([path, url]) => ({
    key: path,
    label: path.split("/").pop(),
    type: "gltf",
    url,
  })),
];
currentModelKey = availableModels.find((model) => model.type === "gltf")?.key ?? "debug-cube";

const defaultTweaks = {
  scale: 7,
  offsetX: 0,
  offsetY: 0.0012,
  offsetZ: 0,
  rotateX: 0,
  rotateY: 0,
};

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

const CROP_SIZE = 480;
const cropCanvas = document.createElement("canvas");
cropCanvas.width = CROP_SIZE;
cropCanvas.height = CROP_SIZE;
const cropCtx = cropCanvas.getContext("2d");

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

const modelOffsetGroup = new THREE.Group();
anchor.add(modelOffsetGroup);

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

function cmToWorldUnits(valueCm) {
  return valueCm * trackingConfig.worldUnitsPerCm;
}

function cmToWorldUnitsZ(valueCm) {
  return valueCm * trackingConfig.scenePreviewDepthUnitsPerCm;
}

function metersToScaleMultiplier(valueMeters) {
  return valueMeters / trackingConfig.scaleReferenceMeters;
}

function updateValueLabels() {
  scaleValue.textContent = Number(scaleInput.value).toFixed(2);
  offsetXValue.textContent = Number(offsetXInput.value).toFixed(2);
  offsetYValue.textContent = Number(offsetYInput.value).toFixed(2);
  offsetZValue.textContent = Number(offsetZInput.value).toFixed(2);
  rotateXValue.textContent = Number(rotateXInput.value).toFixed(2);
  rotateYValue.textContent = Number(rotateYInput.value).toFixed(2);
}

function updatePostProcessControls() {
  const pixelSize = Number(pixelSizeInput?.value ?? 12);
  const charSpacingX = Number(charSpacingXInput?.value ?? 1);
  const charSpacingY = Number(charSpacingYInput?.value ?? 1);
  const charOpacity = Number(asciiOpacityInput?.value ?? 0.9);
  const charsetLabel = charsetInput.options[charsetInput.selectedIndex]?.textContent ?? charsetInput.value;
  const colorModeLabel = colorModeInput.options[colorModeInput.selectedIndex]?.textContent ?? colorModeInput.value;

  pixelSizeValue.textContent = String(pixelSize);
  charSpacingXValue.textContent = charSpacingX.toFixed(2);
  charSpacingYValue.textContent = charSpacingY.toFixed(2);
  charsetValue.textContent = charsetLabel;
  customCharsetValue.textContent = String(Array.from(customCharsetInput.value || "").length);
  brightnessValue.textContent = String(Number(brightnessInput.value));
  contrastValue.textContent = Number(contrastInput.value).toFixed(2);
  colorModeValue.textContent = colorModeLabel;
  customColorValue.textContent = customColorInput.value;
  asciiOpacityValue.textContent = charOpacity.toFixed(2);

  customCharsetRow.hidden = charsetInput.value !== "custom";
  customColorRow.hidden = colorModeInput.value !== "custom";

  setPixelSize(pixelSize);
  setPostProcessOptions({
    brightness: Number(brightnessInput.value),
    contrast: Number(contrastInput.value),
    invert: invertInput.checked,
    charset: charsetInput.value,
    customCharset: customCharsetInput.value,
    colorMode: colorModeInput.value,
    customColor: customColorInput.value,
    charOpacity,
    charSpacingX,
    charSpacingY,
    maskAsAscii: maskAsciiInput.checked,
  });
}

function getVideoCoverMetrics() {
  const stageWidth = stage.clientWidth;
  const stageHeight = stage.clientHeight;
  const videoWidth = cropCanvas.width || 1;
  const videoHeight = cropCanvas.height || 1;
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

function screenToWorldAtDepth(screenX, screenY, worldZ) {
  const ndcX = (screenX / stage.clientWidth) * 2 - 1;
  const ndcY = -(screenY / stage.clientHeight) * 2 + 1;
  const pointOnRay = new THREE.Vector3(ndcX, ndcY, 0.5).unproject(camera);
  const rayDirection = pointOnRay.sub(camera.position);

  if (Math.abs(rayDirection.z) < 1e-6) {
    return null;
  }

  const t = (worldZ - camera.position.z) / rayDirection.z;
  return camera.position.clone().add(rayDirection.multiplyScalar(t));
}

function screenToWorld(screenX, screenY, depthZ) {
  return screenToWorldAtDepth(screenX, screenY, depthZ);
}

function landmarkToMetric(point) {
  const screen = landmarkToScreen(point);
  return new THREE.Vector3(
    screen.x - stage.clientWidth / 2,
    stage.clientHeight / 2 - screen.y,
    -point.z * stage.clientWidth,
  );
}

function easeOutCubic(t) {
  return 1 - (1 - t) ** 3;
}

function getFlyInStartPosition() {
  const sx = stage.clientWidth * FLY_IN.cornerX;
  const sy = stage.clientHeight * FLY_IN.cornerY;
  return screenToWorld(sx, sy, FLY_IN.startDepth);
}

function drawLandmarks(points) {
  const w = stage.clientWidth;
  const h = stage.clientHeight;
  debugContext.clearRect(0, 0, w, h);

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

      if (!child.userData.whiteWireMaterial) {
        child.userData.whiteWireMaterial = new THREE.MeshBasicMaterial({
          color: 0xffffff,
          transparent: true,
          opacity: 1,
          depthWrite: false,
        });
      }

      child.material = child.userData.whiteWireMaterial;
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
  if (!lockModelInput.checked) {
    hasLockedAnchorPosition = false;
  }

  if (!scenePreviewInput.checked) {
    updateModelOffset();
  }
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
    modelOffsetGroup.remove(modelRoot);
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
    gltf.scene.rotation.x = Math.PI;
    gltf.scene.rotation.y = Math.PI;
    gltf.scene.rotation.z = Math.PI;
    modelRoot.add(gltf.scene);
  }

  modelOffsetGroup.add(modelRoot);
  updateMaterialDebug();
  initMaskVertexDeformation();
}

function resizeStage() {
  const width = stage.clientWidth;
  const height = stage.clientHeight;
  const dpr = Math.min(window.devicePixelRatio, 2);

  renderer.setSize(width, height, false);
  debugCanvas.width = width * dpr;
  debugCanvas.height = height * dpr;
  debugContext.setTransform(dpr, 0, 0, dpr, 0, 0);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  resizePostProcess(width, height);
}

function updateDebugReadout() {
  anchorPositionText.textContent = `${anchor.position.x.toFixed(1)}, ${anchor.position.y.toFixed(1)}, ${anchor.position.z.toFixed(1)}`;
  anchorScaleText.textContent = `${anchor.scale.x.toFixed(1)}, ${anchor.scale.y.toFixed(1)}, ${anchor.scale.z.toFixed(1)}`;
  anchorRotationText.textContent = `${anchor.rotation.x.toFixed(2)}, ${anchor.rotation.y.toFixed(2)}, ${anchor.rotation.z.toFixed(2)}`;
}

function parseFacePoseMatrix(facialMatrix) {
  const values = facialMatrix?.data;
  if (
    facialMatrix?.rows !== 4 ||
    facialMatrix?.columns !== 4 ||
    !Array.isArray(values) ||
    values.length !== 16 ||
    values.some((value) => !Number.isFinite(value))
  ) {
    return null;
  }

  const matrix = new THREE.Matrix4().fromArray(values);
  const position = new THREE.Vector3();
  const quaternion = new THREE.Quaternion();
  const scale = new THREE.Vector3();
  matrix.decompose(position, quaternion, scale);

  if (
    !Number.isFinite(position.x) ||
    !Number.isFinite(position.y) ||
    !Number.isFinite(position.z) ||
    !Number.isFinite(quaternion.x) ||
    !Number.isFinite(quaternion.y) ||
    !Number.isFinite(quaternion.z) ||
    !Number.isFinite(quaternion.w) ||
    !Number.isFinite(scale.x) ||
    !Number.isFinite(scale.y) ||
    !Number.isFinite(scale.z) ||
    scale.lengthSq() === 0
  ) {
    return null;
  }

  return { matrix, position, quaternion, scale };
}

function convertFacePoseToScene(facePose, anchorLandmark) {
  if (!facePose) {
    return null;
  }

  const matrixPosition = facePose.position.clone().multiplyScalar(trackingConfig.worldUnitsPerCm);
  matrixPosition.x *= -1;
  matrixPosition.add(camera.position);
  const targetZ = THREE.MathUtils.clamp(
    matrixPosition.z,
    trackingConfig.minAnchorZ,
    camera.position.z - trackingConfig.maxAnchorCameraPadding,
  );
  let scenePosition = matrixPosition;
  if (anchorLandmark) {
    const anchor2D = landmarkToScreen(anchorLandmark);
    const anchorWorld = screenToWorldAtDepth(anchor2D.x, anchor2D.y, targetZ);
    if (anchorWorld) {
      scenePosition = anchorWorld;
    }
  }
  scenePosition.z = targetZ;

  const sceneQuaternion = facePose.quaternion.clone();
  sceneQuaternion.y *= -1;
  sceneQuaternion.z *= -1;
  const uniformScale = (Math.abs(facePose.scale.x) + Math.abs(facePose.scale.y) + Math.abs(facePose.scale.z)) / 3;
  const sceneScale = new THREE.Vector3().setScalar(uniformScale * trackingConfig.anchorBaseScale);

  if (
    !Number.isFinite(scenePosition.x) ||
    !Number.isFinite(scenePosition.y) ||
    !Number.isFinite(scenePosition.z) ||
    !Number.isFinite(sceneScale.x) ||
    sceneScale.lengthSq() === 0
  ) {
    return null;
  }

  return {
    position: scenePosition,
    quaternion: sceneQuaternion,
    scale: sceneScale,
  };
}

function getSmoothingAlpha() {
  // slider 0 = instant (alpha 1.0), slider 0.98 = very smooth (alpha ~0.02)
  return 1.0 - Number(smoothingInput.value);
}

function updateModelOffset() {
  modelOffsetGroup.position.set(
    cmToWorldUnits(Number(offsetXInput.value)),
    -cmToWorldUnits(Number(offsetYInput.value)),
    cmToWorldUnits(Number(offsetZInput.value)),
  );
}

function setAnchorPose(position, quaternion, scale) {
  const targetQuaternion = quaternion.clone();
  if (hasSmoothedPose && smoothedQuaternion.dot(targetQuaternion) < 0) {
    targetQuaternion.set(
      -targetQuaternion.x,
      -targetQuaternion.y,
      -targetQuaternion.z,
      -targetQuaternion.w,
    );
  }

  if (!hasSmoothedPose) {
    smoothedPosition.copy(position);
    smoothedQuaternion.copy(targetQuaternion);
    smoothedScale.copy(scale);
    hasSmoothedPose = true;
  } else {
    const alpha = getSmoothingAlpha();
    smoothedPosition.lerp(position, alpha);
    smoothedQuaternion.slerp(targetQuaternion, alpha);
    smoothedScale.lerp(scale, alpha);
  }

  anchor.position.copy(smoothedPosition);
  anchor.quaternion.copy(smoothedQuaternion);
  anchor.scale.copy(smoothedScale);
}

const WING_FLAP_FREQ = 1.2;
const WING_FLAP_FLYING_FREQ = 15;
const WING_FLAP_AMPLITUDE = 0.11;
const PULSE_AMPLITUDE = 0.012;
const PULSE_FREQ = 0.7;
const FINGER_SCALE_FACTOR = 0.35;
const FINGER_TILT_RAD = 0.15;
const FINGER_PAD_OFFSET = 0.02;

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

function applyVertexDeformation(timeMs) {
  if (!modelRoot) return;
  modelRoot.scale.set(1, 1, 1);
  const doFlap = wingFlapInput?.checked;
  const tSec = timeMs / 1000;
  const effectiveFreq = FLY_IN.state === "flying" ? WING_FLAP_FLYING_FREQ : WING_FLAP_FREQ;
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
    const m = 1 + pulse;
    modelRoot.scale.set(m, m, m);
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
  const tiltQuat = new THREE.Quaternion().setFromAxisAngle(fingerDir, FINGER_TILT_RAD);
  const tweakQuat = new THREE.Quaternion().setFromEuler(
    new THREE.Euler(Number(rotateXInput.value), Number(rotateYInput.value), 0, "XYZ"),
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
    anchor.quaternion.slerpQuaternions(FLY_IN.startQuaternion, finalQuaternion, eased);

    if (progress >= 1) {
      FLY_IN.state = "landed";
      hasSmoothedPose = false;
    }
  } else {
    setAnchorPose(worldPosition, finalQuaternion, worldScale);
  }

  anchor.visible = true;
  anchorStateText.textContent = FLY_IN.state === "flying" ? "flying to finger…" : "on finger";
  updateDebugReadout();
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
    outputFacialTransformationMatrixes: true,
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
      width: { ideal: 1280, min: 640 },
      height: { ideal: 960, min: 480 },
      aspectRatio: { ideal: 4 / 3 },
    },
    audio: false,
  });

  video.srcObject = videoStream;
  video.addEventListener(
    "loadedmetadata",
    () => {
      console.log(
        `[face-mask] Video actual: ${video.videoWidth}x${video.videoHeight}, DPR: ${window.devicePixelRatio}, stage: ${stage.clientWidth}x${stage.clientHeight}`,
      );
    },
    { once: true },
  );
  // Some browsers may reject autoplay without a gesture; keep the stream alive
  // and let the render loop start once frames are available.
  await video.play().catch(() => {});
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
  await Promise.all([setupFaceLandmarker(), setupHandLandmarker()]);
  await loadSelectedModel();
  trackingReady = true;
}

function placeCubeFromFace(measurement) {
  if (scenePreviewInput.checked) {
    anchor.position.set(0, 0, cmToWorldUnitsZ(Number(offsetZInput.value)));
    anchor.rotation.set(Number(rotateXInput.value), Number(rotateYInput.value), 0);
    anchor.scale.setScalar(120 * metersToScaleMultiplier(Number(scaleInput.value)));
    modelOffsetGroup.position.set(0, 0, 0);
    anchor.visible = true;
    anchorStateText.textContent = "scene preview";
    updateDebugReadout();
    return;
  }

  const tweakQuaternion = new THREE.Quaternion().setFromEuler(
    new THREE.Euler(
      Number(rotateXInput.value),
      Number(rotateYInput.value),
      0,
      "XYZ",
    ),
  );
  const finalQuaternion = measurement.quaternion.clone().multiply(tweakQuaternion);
  const worldScale = measurement.scale.clone().multiplyScalar(
    metersToScaleMultiplier(Number(scaleInput.value)),
  );
  const worldPosition = measurement.position.clone();

  if (lockModelInput.checked) {
    if (!hasLockedAnchorPosition) {
      lockedAnchorPosition.set(0, 0, worldPosition.z);
      hasLockedAnchorPosition = true;
    }
    worldPosition.copy(lockedAnchorPosition);
  } else {
    hasLockedAnchorPosition = false;
  }

  updateModelOffset();
  setAnchorPose(worldPosition, finalQuaternion, worldScale);
  anchor.visible = true;
  anchorStateText.textContent = lockModelInput.checked ? "camera lock" : "matrix pose";
  updateDebugReadout();
}

function updateFaceTracking() {
  if (
    !trackingReady ||
    !faceLandmarker ||
    video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA
  ) {
    return;
  }

  if (video.currentTime === lastVideoTime) {
    return;
  }

  const now = performance.now();
  lastVideoTime = video.currentTime;

  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const cropSize = Math.min(vw, vh);
  cropCtx.drawImage(video, (vw - cropSize) / 2, (vh - cropSize) / 2, cropSize, cropSize, 0, 0, CROP_SIZE, CROP_SIZE);

  const result = faceLandmarker.detectForVideo(cropCanvas, now);
  const points = result.faceLandmarks?.[0] ?? null;
  const facialMatrix = result.facialTransformationMatrixes?.[0] ?? null;

  if (handLandmarker) {
    const handResult = handLandmarker.detectForVideo(cropCanvas, now);
    cachedHandLandmarks = handResult.landmarks?.[0] ?? null;
  }

  drawLandmarks(points);

  if (scenePreviewInput.checked) {
    placeCubeFromFace(null);
    setStatus("Scene preview");
    return;
  }

  // Hand takes priority: butterfly flies to finger when hand is visible
  if (cachedHandLandmarks) {
    if (trackingSource !== "finger") {
      trackingSource = "finger";
      FLY_IN.state = "idle";
    }
    placeOnFinger(cachedHandLandmarks);
    setStatus("On finger");
    return;
  }

  if (points) {
    if (trackingSource !== "face") {
      trackingSource = "face";
      FLY_IN.state = "idle";
    }
    const matrixPose = parseFacePoseMatrix(facialMatrix);
    const anchor168 = points[168] ?? null;
    const measurement = convertFacePoseToScene(matrixPose, anchor168);
    if (!measurement) {
      if (anchor.visible && now - lastFaceDetectedAt <= trackingConfig.lostFaceHoldMs) {
        anchorStateText.textContent = "holding pose";
        setStatus("Holding pose");
        updateDebugReadout();
        return;
      }
      anchor.visible = false;
      hasSmoothedPose = false;
      hasLockedAnchorPosition = false;
      anchorStateText.textContent = "pose unavailable";
      setStatus("Pose unavailable");
      return;
    }

    lastFaceDetectedAt = now;
    placeCubeFromFace(measurement);
    setStatus("Tracking face");
    return;
  }

  if (anchor.visible && trackingSource === "face" && now - lastFaceDetectedAt <= trackingConfig.lostFaceHoldMs) {
    anchorStateText.textContent = "holding pose";
    setStatus("Holding pose");
    updateDebugReadout();
    return;
  }

  anchor.visible = false;
  hasSmoothedPose = false;
  hasLockedAnchorPosition = false;
  trackingSource = null;
  FLY_IN.state = "idle";
  anchorStateText.textContent = "no face";
  setStatus("Face lost");
}

async function enableCamera() {
  if (isStartingCamera || videoStream) {
    return;
  }

  isStartingCamera = true;
  startButton.disabled = true;
  setError(null);

  try {
    await startVideoStream();
    setStatus("Camera on");
    startButton.textContent = "Camera Running";

    await enableTracking();
    setStatus("Tracking face");
    renderFrame();
  } catch (error) {
    setStatus("Camera on, tracking failed");
    setError(error);
    startButton.disabled = false;
    startButton.textContent = "Retry Camera";
    throw error;
  } finally {
    isStartingCamera = false;
  }
}

function renderFrame() {
  updateFaceTracking();
  applyVertexDeformation(performance.now());
  renderer.render(scene, camera);
  renderPostProcess();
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
]) {
  input.addEventListener("input", applyTweaks);
  input.addEventListener("change", applyTweaks);
}

smoothingInput.addEventListener("input", () => {
  smoothingValue.textContent = Number(smoothingInput.value).toFixed(2);
});
smoothingValue.textContent = Number(smoothingInput.value).toFixed(2);

wingFlapInput?.addEventListener("change", () => {
  if (!wingFlapInput.checked) resetVertexDeformation();
});

resetButton.addEventListener("click", resetTweaks);
resetButton.addEventListener("click", () => {
  hasSmoothedPose = false;
  hasLockedAnchorPosition = false;
  lastFaceDetectedAt = 0;
  anchor.visible = false;
  setStatus(videoStream ? "Camera on" : "Idle");
});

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
initPostProcess(video, stage, canvas);
if (asciiToggleInput) {
  asciiToggleInput.addEventListener("change", () => setEnabled(asciiToggleInput.checked));
  setEnabled(asciiToggleInput.checked);
}

for (const input of [
  pixelSizeInput,
  charSpacingXInput,
  charSpacingYInput,
  charsetInput,
  customCharsetInput,
  brightnessInput,
  contrastInput,
  invertInput,
  colorModeInput,
  customColorInput,
  asciiOpacityInput,
  maskAsciiInput,
]) {
  input.addEventListener("input", updatePostProcessControls);
  input.addEventListener("change", updatePostProcessControls);
}
updatePostProcessControls();
window.addEventListener("pointerdown", () => {
  enableCamera().catch((error) => {
    setStatus("Startup failed");
    setError(error);
    startButton.disabled = false;
    startButton.textContent = "Retry Camera";
  });
}, { once: true });
