# AquMonitor Video Studio

**https://rafiqhakim90.github.io/aqumonitor-studio/**

A web page for the marketing team: choose a video, see boxes around the fish, save the video. Works on
phones and laptops in a recent Chrome, Edge or Safari. The video is processed in the browser and is never
uploaded.

- Boxes come from the Community Fish Detector (RF-DETR Nano), an open model.
- The first visit downloads about 85 MB, which the browser keeps.
- It uses the graphics chip if it gives the same answer as the CPU. Add `#cpu` to the link to force the CPU.
- Videos in the older MPEG-4 Part 2 format cannot be opened by most browsers. Use H.264.

## Build and publish

```bash
uv run build.py                       # downloads the pinned model and libraries, writes dist/
python3 -m http.server -d dist 8080   # then open http://localhost:8080
node --test tracks.test.mjs
```

`.github/workflows/pages.yml` builds the page and publishes it on each push to `main`
(Settings > Pages > Source: GitHub Actions). Never commit model weights or videos here.

## Licences

RF-DETR is Apache-2.0, ONNX Runtime MIT, Mediabunny MPL-2.0. The fish model was trained on datasets with
mixed licences, so check them before commercial use.
