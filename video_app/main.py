"""Run with the existing vlm Python environment."""
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pipeline import spans
from preview import make_preview
from ranking import Ranker
from qwen_archive import CHECKPOINT

app = FastAPI(docs_url=None, redoc_url=None)
lock = Lock()
engine = None
state = {"status": "idle"}
preview_store = TemporaryDirectory(prefix="endoscopy-preview-")


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/status")
def status():
    with lock:
        return state.copy()


@app.get("/preview/{key}.mp4")
def preview(key: str):
    with lock:
        path = Path(preview_store.name) / f"{key}.mp4"
        if key != state.get("preview_key") or not path.is_file():
            raise HTTPException(404, "Preview unavailable.")
    return FileResponse(path, media_type="video/mp4")


@app.post("/run")
def run(video: UploadFile = File(...), fps: float = Form(1.0)):
    if fps not in (0.5, 1.0, 2.0):
        raise HTTPException(422, "Sampling rate must be 0.5, 1, or 2 fps.")
    with lock:
        if state["status"] == "running":
            raise HTTPException(409, "A video is already being processed.")
        previous_key = state.get("preview_key")
        state.clear()
        state.update(status="running", phase="Preparing upload", done=0, total=0)
    directory = None
    try:
        if previous_key:
            try:
                (Path(preview_store.name) / f"{previous_key}.mp4").unlink(missing_ok=True)
            except PermissionError:
                pass
        directory = TemporaryDirectory(prefix="endoscopy-video-")
        source = Path(directory.name) / "input.video"
        with source.open("wb") as handle:
            shutil.copyfileobj(video.file, handle)
        worker = Thread(target=process, args=(directory, source, fps, Path(video.filename or "").suffix.lower() != ".mp4"), daemon=True)
        worker.start()
    except Exception as error:
        if directory is not None:
            directory.cleanup()
        with lock:
            state.update(status="error", error=str(error))
        raise HTTPException(500, str(error)) from error
    return {"status": "running"}


def process(directory, source, fps, needs_preview):
    global engine

    def progress(phase, done, total):
        with lock:
            state.update(phase=phase, done=done, total=total)

    try:
        with directory:
            key = uuid4().hex
            path = Path(preview_store.name) / f"{key}.mp4"
            if needs_preview:
                progress("Preparing browser playback", 0, 0)
                try:
                    make_preview(source, path)
                except Exception:
                    path.unlink(missing_ok=True)
                    raise
            else:
                shutil.move(source, path)
                source = path
            with lock:
                state.update(preview_key=key, preview_url=f"/preview/{key}.mp4")
            progress("Loading the local Qwen checkpoint", 0, 0)
            if engine is None:
                engine = Ranker()
            result = spans(source, engine, fps, progress)
        with lock:
            state.update(status="complete", result=dict(result, checkpoint=CHECKPOINT))
    except Exception as error:
        import traceback
        traceback.print_exc()
        with lock:
            state.update(status="error", error=str(error))


if __name__ == "__main__":
    import uvicorn

    if "--open" in sys.argv:
        from time import sleep
        from urllib.request import urlopen
        import webbrowser

        def open_when_ready():
            for _ in range(40):
                try:
                    with urlopen("http://127.0.0.1:7861/status", timeout=0.5):
                        pass
                except OSError:
                    sleep(0.25)
                    continue
                webbrowser.open("http://127.0.0.1:7861/")
                return

        Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=7861)
