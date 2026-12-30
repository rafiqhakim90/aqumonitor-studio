# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["rfdetr==1.14.0", "torch==2.8.0", "torchvision==0.23.0", "onnx==1.24.0", "onnxruntime==1.32.0", "onnxslim==0.1.101", "onnxscript==0.7.2"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchvision = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Build the Video Studio site into dist/: uv run build.py [--checkpoint cfd_rfdetr_nano.pth]

Downloads the pinned fish model and browser libraries, checks their checksums, and converts the model
to ONNX. Weights go only into dist/, never into git.
"""

import argparse
import base64
import hashlib
import io
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "dist"
PAGE = ["index.html", "app.js", "tracks.js", "detector.js", "logo.png", "icon.png"]

# Community Fish Detector, RF-DETR Nano.
MODEL_URL = (
    "https://github.com/WildHackers/community-fish-detector/releases/download/2026.07.06-release/"
    "cfd-rf-detr-nano-640-2026.02.02.cp-011.20260706-release.pth"
)
MODEL_SHA256 = "e3eac301b778e251c3826eae247cc783e1f2dab3fd71a18de92bf3e8999c6f10"

LIBRARIES = [
    (
        "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz",
        "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw==",
        [
            "ort.webgpu.min.mjs",
            "ort.wasm.min.mjs",
            "ort-wasm-simd-threaded.mjs",
            "ort-wasm-simd-threaded.wasm",
            "ort-wasm-simd-threaded.asyncify.mjs",
            "ort-wasm-simd-threaded.asyncify.wasm",
        ],
    ),
    (
        "https://registry.npmjs.org/mediabunny/-/mediabunny-1.66.8.tgz",
        "/1FZuI/nWLOxvDSNTyTh5dYaVenQvAzfBm3c+jkVCiaPeuR1rSoEKS5plM8l8cJxp2TLD3BhNNtYVp4lHkh4Og==",
        ["mediabunny.min.mjs"],
    ),
]


def get(url: str) -> bytes:
    print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def add_libraries(target: Path) -> None:
    target.mkdir()
    for url, sha512, names in LIBRARIES:
        data = get(url)
        if hashlib.sha512(data).digest() != base64.b64decode(sha512):
            raise SystemExit(f"Wrong checksum: {url}")
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            members = {Path(m.name).name: m for m in tar if m.isfile() and m.name.startswith("package/dist/")}
            for name in names:
                (target / name).write_bytes(tar.extractfile(members[name]).read())
            licence = next((m for m in tar if m.name == "package/LICENSE"), None)
            if licence:
                (target / f"LICENSE-{Path(url).stem}.txt").write_bytes(tar.extractfile(licence).read())


def add_model(target: Path, checkpoint: Path) -> None:
    import numpy as np
    import onnx
    import onnxruntime
    from onnx import TensorProto, helper, numpy_helper
    from rfdetr import from_checkpoint

    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != MODEL_SHA256:
        raise SystemExit(f"Wrong checksum: {checkpoint}")
    # Loads tensors only. The resolution (640) comes from the checkpoint, not from the Nano default of 384.
    detector = from_checkpoint(checkpoint, device="cpu")
    assert detector.model.resolution == 640
    with tempfile.TemporaryDirectory() as folder:
        detector.export(output_dir=folder, verbose=False)
        model = onnx.load(next(Path(folder).glob("*.onnx")))

    # Half-size numbers in the file, full-size when it runs: half the download with the same results.
    casts = []
    for tensor in model.graph.initializer:
        if tensor.data_type == TensorProto.FLOAT and np.prod(tensor.dims) > 1024:
            name = tensor.name
            values = numpy_helper.to_array(tensor).astype(np.float16)
            tensor.CopyFrom(numpy_helper.from_array(values, f"{name}_f16"))
            casts.append(helper.make_node("Cast", [f"{name}_f16"], [name], to=TensorProto.FLOAT))
    nodes = casts + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    target.mkdir()
    onnx.save(model, target / "fish.onnx")

    # The right answer for a fixed input. detector.js uses it to spot a graphics chip that calculates wrongly.
    pattern = (2 * np.sin(np.arange(3 * 640 * 640) * 0.001)).astype(np.float32).reshape(1, 3, 640, 640)
    session = onnxruntime.InferenceSession(target / "fish.onnx", providers=["CPUExecutionProvider"])
    labels = session.run(["labels"], {session.get_inputs()[0].name: pattern})[0]
    (target / "check.json").write_text(json.dumps(np.sort(labels.ravel())[::-1].round(4).tolist()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, help="use this copy of the model instead of downloading it")
    args = parser.parse_args()
    shutil.rmtree(DIST, ignore_errors=True)
    DIST.mkdir()
    for name in PAGE:
        shutil.copy(HERE / name, DIST)
    add_libraries(DIST / "vendor")
    with tempfile.TemporaryDirectory() as folder:
        checkpoint = args.checkpoint
        if checkpoint is None:
            checkpoint = Path(folder) / "model.pth"
            checkpoint.write_bytes(get(MODEL_URL))
        add_model(DIST / "model", checkpoint)
    version = hashlib.sha256()
    for path in sorted(p for d in ("vendor", "model") for p in (DIST / d).iterdir()):
        version.update(path.read_bytes())
    worker = (HERE / "sw.js").read_text().replace("VERSION", version.hexdigest()[:12])
    (DIST / "sw.js").write_text(worker)
    print(f"Done: {sum(p.stat().st_size for p in DIST.rglob('*') if p.is_file()) / 1e6:.0f} MB in {DIST}")


if __name__ == "__main__":
    main()
