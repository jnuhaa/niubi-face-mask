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
let currentModelKey = "debug-cube";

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
  await loadSelectedModel();
  trackingReady = true;
}

function placeCubeFromFace(points) {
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

  setAnchorPose(worldPosition, finalQuaternion, worldScale);
  anchor.visible = true;
  anchorStateText.textContent = lockModelInput.checked ? "camera lock" : "3d landmark pose";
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

  lastVideoTime = video.currentTime;
  const result = faceLandmarker.detectForVideo(video, performance.now());
  const points = result.faceLandmarks?.[0] ?? null;

  drawLandmarks(points);

  if (!points) {
    anchor.visible = false;
    hasSmoothedPose = false;
    anchorStateText.textContent = "no face";
    setStatus("Face lost");
    return;
  }

  placeCubeFromFace(points);
  setStatus("Tracking face");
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
