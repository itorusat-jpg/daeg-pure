"""
web/observatory.py — DAEG PURE Observatory.
Serves the documentation and demo web UI.

Run standalone:
    uvicorn web.observatory:app --port 8080

Or mount on the main API:
    from web.observatory import app as obs_app
    main_app.mount("/observatory", obs_app)
"""
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

BASE = Path(__file__).parent
app  = FastAPI(title="DAEG Observatory", docs_url=None)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
templates = Jinja2Templates(directory=BASE / "templates")

# Set your deployment URL here
API_URL = os.getenv("API_URL", "https://your-deployment-url")

# Benchmark data from README (hardcoded — these are validated results)
BENCHMARK_DATA = [
    {"noise": "0%",  "baseline": 96.39, "daeg": 96.39, "delta": 0.00},
    {"noise": "20%", "baseline": 95.83, "daeg": 96.39, "delta": +0.56},
    {"noise": "40%", "baseline": 95.00, "daeg": 95.28, "delta": +0.28},
    {"noise": "60%", "baseline": 90.00, "daeg": 90.83, "delta": +0.83},
]

STATE_TABLE = {
    "INIT":     {"mult": 0.8, "role": "Probing, initialisation"},
    "LEARN":    {"mult": 1.2, "role": "Active learning"},
    "CONF":     {"mult": 1.1, "role": "Consolidating"},
    "PRIDE":    {"mult": 1.3, "role": "High confidence + L2"},
    "OVER":     {"mult": 0.7, "role": "Over-extended"},
    "UNCERT":   {"mult": 0.9, "role": "High uncertainty"},
    "FOOL":     {"mult": 0.5, "role": "Stagnant"},
    "CURIOUS":  {"mult": 1.4, "role": "Exploratory"},
    "SURPRISE": {"mult": 1.5, "role": "Novel pattern"},
    "BALANCE":  {"mult": 1.0, "role": "Equilibrium"},
}


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "phi": "1.61803…",
        "n_states": 10,
        "n_stages": 13,
        "grad_std_ratio": 40,
    })


@app.get("/benchmarks", response_class=HTMLResponse)
async def benchmarks(request: Request):
    return templates.TemplateResponse("benchmarks.html", {
        "request": request,
        "data": BENCHMARK_DATA,
        "states": STATE_TABLE,
    })


@app.get("/philosophy", response_class=HTMLResponse)
async def philosophy(request: Request):
    return templates.TemplateResponse("philosophy.html", {"request": request})


@app.get("/telemetry", response_class=HTMLResponse)
async def telemetry(request: Request):
    return templates.TemplateResponse("telemetry.html", {
        "request": request,
        "api_url": API_URL,
    })


@app.get("/portal", response_class=HTMLResponse)
async def portal(request: Request):
    return templates.TemplateResponse("portal.html", {
        "request": request,
        "api_url": API_URL,
    })
