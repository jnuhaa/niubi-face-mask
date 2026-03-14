# SOF WebXR

Small browser-based face mask test app built with Vite, Three.js, and MediaPipe Face Landmarker. It opens the webcam, tracks a face in real time, and attaches a 3D mask model from the `masks/` folder.

## Requirements

- Node.js 18 or newer
- npm
- A webcam
- A modern browser with camera support

## Setup

1. Open a terminal in the project folder:

```bash
cd /Users/elusyia/Workspace/Projects/SOF-WebXR
```

2. Install dependencies:

```bash
npm install
```

Note: `node_modules/` is already present in this workspace, but running `npm install` is still the safest way to ensure dependencies match `package-lock.json`.

## Run The Project

Start the Vite development server:

```bash
npm run dev
```

Vite will print a local URL, usually:

```text
http://localhost:5173/
```

Open that URL in your browser.

## How To Use

1. Open the app in the browser.
2. Click `Start camera`.
3. Allow camera access when the browser asks.
4. Choose a model from the `Model` dropdown.
5. Use the sliders and checkboxes to adjust scale, position, rotation, and debug overlays.

## Important Notes

- Camera access requires a secure context. Vite local development works for this in modern browsers when served from `localhost`.
- The face tracking model is loaded from Google MediaPipe at runtime, so internet access is required the first time that asset is requested.
- `.glb` or `.gltf` files placed in `masks/` are automatically added to the model selector.

## Project Files

- `index.html`: App shell and control panel UI
- `main.js`: Webcam, tracking, Three.js scene, and model placement logic
- `styles.css`: App styling
- `masks/`: 3D mask models loaded into the selector
- `assets/`: Source asset files and working files

## Available Scripts

- `npm run dev`: Start the local development server

At the moment, `package.json` only defines the dev server script. There is no production build or preview script yet.
