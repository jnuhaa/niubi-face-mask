import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

const FACE_LANDMARKER_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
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

const smoothingInput = document.querySelector("#smoothingInput");
const smoothingValue = document.querySelector("#smoothingValue");

let animationFrameId = 0;
let videoStream = null;
let faceLandmarker = null;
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
  await setupFaceLandmarker();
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

  drawLandmarks(points);

  if (scenePreviewInput.checked) {
    placeCubeFromFace(null);
    setStatus("Scene preview");
    return;
  }

  if (!points) {
    if (anchor.visible && now - lastFaceDetectedAt <= trackingConfig.lostFaceHoldMs) {
      anchorStateText.textContent = "holding pose";
      setStatus("Holding pose");
      updateDebugReadout();
      return;
    }

    anchor.visible = false;
    hasSmoothedPose = false;
    hasLockedAnchorPosition = false;
    anchorStateText.textContent = "no face";
    setStatus("Face lost");
    return;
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
]) {
  input.addEventListener("input", applyTweaks);
  input.addEventListener("change", applyTweaks);
}

smoothingInput.addEventListener("input", () => {
  smoothingValue.textContent = Number(smoothingInput.value).toFixed(2);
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
window.addEventListener("pointerdown", () => {
  enableCamera().catch((error) => {
    setStatus("Startup failed");
    setError(error);
    startButton.disabled = false;
    startButton.textContent = "Retry Camera";
  });
}, { once: true });
