"""FastAPI endpoints for the original RoadCare evaluator."""

import importlib.util
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .project import Project, ROOT, default_archive


app = FastAPI(title="RoadCare AI", version="3.0")

lock = threading.RLock()
project = None
error = None


def open_project(path):
    global project, error

    with lock:
        if project is not None and project.job["status"] == "running":
            raise RuntimeError("Wait for the original evaluation to finish.")

        try:
            candidate = Project(path)
        except Exception as exc:
            error = str(exc)
            raise

        project = candidate
        error = None

        return project


try:
    open_project(default_archive())
except Exception:
    pass


def current():
    if project is None:
        raise HTTPException(
            409,
            "Original model could not be loaded. "
            "Check the original_model directory."
        )

    return project


class ProjectPath(BaseModel):
    path: str


@app.get("/api/health")
def health():
    missing = [
        s for s in (
            "torch",
            "torchvision",
            "transformers",
            "cv2",
            "tqdm",
            "matplotlib"
        )
        if importlib.util.find_spec(s) is None
    ]

    return {
        "ready": project is not None,
        "archive": str(project.path) if project else default_archive(),
        "error": error,
        "inference_dependencies_present": not missing,
        "missing_dependencies": missing,
        "project": project.metadata() if project else None
    }


@app.post("/api/project")
def attach(body: ProjectPath):
    try:
        return open_project(body.path).metadata()
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/dataset")
def dataset(
    query: str = "",
    split: str = "all",
    page: int = 1,
    limit: int = 16
):
    p = current()

    limit = max(1, min(48, limit))
    page = max(1, page)

    rows = [
        {
            "key": s["key"],
            "filename": Path(s["img"]).name,
            "split": s["split"]
        }
        for s in p.samples.values()
        if (split == "all" or s["split"] == split)
        and query.lower() in (
            s["key"] + Path(s["img"]).name
        ).lower()
    ]

    return {
        "total": len(rows),
        "page": page,
        "limit": limit,
        "items": rows[(page - 1) * limit:page * limit]
    }


@app.get("/api/dataset/{key}/image")
def dataset_image(key: str):
    s = current().samples.get(key)

    if not s:
        raise HTTPException(404, "Unknown dataset sample.")

    return FileResponse(s["img"])


@app.get("/api/metrics")
def metrics():
    p = current()

    return {
        **p.metrics(),
        "source": (
            "fresh_original_evaluation"
            if p.fresh_tables is not None
            else "archived"
        )
    }


@app.get("/api/evaluation")
def evaluation_status():
    return current().job


@app.post("/api/evaluation")
def evaluate():

    from .engine import evaluate_all

    p = current()

    if not p.dataset_available or not p.test_map:
        raise HTTPException(
            409,
            "Original test dataset is not installed. "
            "Uploaded-image inference remains available."
        )

    with lock:

        if p.job["status"] == "running":
            return p.job

        p.job = {"status": "running"}

        def work():

            try:

                p.fresh_tables = evaluate_all(p)

                p.job = {
                    "status": "complete",
                    "samples": len(p.test_map),
                }

            except Exception as exc:

                p.job = {
                    "status": "error",
                    "error": str(exc),
                }

        threading.Thread(
            target=work,
            daemon=True,
        ).start()

        return p.job


async def read_upload(f, limit):

    if f is None:
        return None

    data = await f.read(limit + 1)

    if len(data) > limit:
        raise HTTPException(413, "File too large.")

    return data


@app.post("/api/predict")
async def predict(
    mode: str = Form("combined"),
    sample: str = Form(""),
    file: UploadFile | None = File(None),
    gt_depth: UploadFile | None = File(None),
    gt_label: UploadFile | None = File(None)
):

    from .engine import predict_item, predict_upload

    p = current()

    if mode != "combined":
        raise HTTPException(
            400,
            "Only the original combined evaluation is supported."
        )

    if p.job["status"] == "running":
        raise HTTPException(
            409,
            "Wait for the original test-set evaluation to finish."
        )

    try:

        if sample:

            s = p.samples.get(sample)

            if not s:
                raise HTTPException(
                    404,
                    "Unknown dataset sample."
                )

            result = await run_in_threadpool(
                predict_item,
                p,
                s,
                True,
                p.test_index.get(sample, 0)
            )

            return {
                **result,
                "filename": Path(s["img"]).name,
                "sample": sample
            }

        if file is None:
            raise HTTPException(
                400,
                "Upload an image or select a dataset sample."
            )

        data = await read_upload(file, 30 * 1024 * 1024)
        depth = await read_upload(gt_depth, 64 * 1024 * 1024)
        label = await read_upload(gt_label, 1024 * 1024)

        result = await run_in_threadpool(
            predict_upload,
            p,
            data,
            depth,
            label,
            file.filename
        )

        return {
            **result,
            "filename": file.filename,
            "sample": None
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            422,
            f"Original inference failed: {exc}"
        )


# ==========================================================
# FRONTEND AND STATIC FILE SERVING
# ==========================================================

dist = ROOT / "frontend" / "dist"

if (dist / "index.html").is_file():

    # Serve compiled React JavaScript and CSS
    if (dist / "assets").is_dir():
        app.mount(
            "/assets",
            StaticFiles(directory=dist / "assets"),
            name="assets"
        )

    # Serve MTSFC research images, figures and PDF
    if (dist / "research").is_dir():
        app.mount(
            "/research",
            StaticFiles(directory=dist / "research"),
            name="research"
        )

    # Serve the React application
    @app.get("/")
    def index():
        return FileResponse(dist / "index.html")

else:

    @app.get("/")
    def index():
        return {
            "message": (
                "Build React with npm run build "
                "or use the Vite dev server."
            )
        }