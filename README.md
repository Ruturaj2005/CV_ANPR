# CV + CNN + Transformer Number Plate Recognition System

This repository implements an end-to-end ANPR (Automatic Number Plate Recognition) pipeline for Indian vehicle plates using:

- Classical computer vision localization (segmentation + corner detection)
- CNN feature extraction
- Transformer-based sequence recognition
- FastAPI serving
- Parking analytics and dashboard
- CI/CD and cloud deployment artifacts

## 0. Quick Start (Clone + Run)

```bash
git clone https://github.com/Ruturaj2005/CV_ANPR.git
cd CV_ANPR
python -m venv .venv
```

Windows PowerShell:

```powershell
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

Start API:

```powershell
uvicorn anpr.api.main:app --reload
```

Start dashboard (new terminal):

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"
streamlit run dashboard/app.py
```

Open:

- API docs: `http://127.0.0.1:8000/docs`
- Dashboard: `http://localhost:8501`

## 1. Project Structure

- `Dataset/`: Dataset folder 
- `src/anpr/`: Core package code
- `scripts/`: CLI scripts for dataset prep, training, evaluation, inference
- `dashboard/`: Streamlit dashboard for monitoring and analytics
- `deploy/`: Docker and Kubernetes deployment files
- `.github/workflows/`: CI/CD pipeline definition

## 2. Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Windows PowerShell command to expose source package:

```powershell
$env:PYTHONPATH = "src"
```

## 3. Data Preparation

Current dataset layout is expected under `Dataset/` with three folders:

- `in/in`: real plate image samples
- `Indian Plates/positive`: real plate image samples
- `Indian Number Plate/Indian Number Plate`: white-background synthetic plate text images

The preparation pipeline auto-detects folder-based datasets and uses filename labels when present (for example `KA 00 AA 5036.png`).
If XML annotations are present in `ANPR_ANNOTATION_DIR`, it will still use the XML flow.

Run:

```bash
python scripts/prepare_dataset.py
```

This will:

- Verify dataset samples (XML or folder-based)
- Build `artifacts/metadata.csv`
- Create `artifacts/splits/{train,val,test}.csv` with 70/15/15

## 4. Train

```bash
python scripts/train.py
```

Outputs:

- Best checkpoint at `artifacts/checkpoints/best_model.pt`
- Metrics logs at `artifacts/logs/train_metrics.jsonl`

## 5. Evaluate

```bash
python scripts/evaluate.py
```

Reports:

- Character accuracy
- Full plate accuracy
- Duplicate detection statistics (edit-distance based)

## 6. Real-time Inference

Single image:

```bash
python scripts/infer_image.py --image path/to/image.jpg
```

Video/stream:

```bash
python scripts/infer_video.py --source 0
```

## 7. API

```bash
uvicorn anpr.api.main:app --host 0.0.0.0 --port 8000
```

Endpoints include:

- `GET /health`
- `POST /predict`
- `POST /predict/batch`
- `GET /analytics/occupancy`
- `GET /analytics/latency`
- `GET /analytics/drift`

## 8. Dashboard

```bash
streamlit run dashboard/app.py
```

## 9. Deployment

- Docker: `deploy/Dockerfile`
- Kubernetes manifests: `deploy/kubernetes/`
- CI/CD: `.github/workflows/ci-cd.yml`

## 10. Notes

- Region localization uses thresholding + region growing + edges/contours + Harris corners.
- Transformer decoder supports sequence modeling with cross-entropy objective.
- The training pipeline can be extended to CTC loss by switching `loss_type` in config.
- Add unseen parking-lot images under a separate folder and evaluate with `scripts/evaluate.py --csv <file>`.

## 11. Documentation

- Cloud architecture: `docs/cloud_architecture.md`
- Execution guide: `docs/execution_guide.md`
- Final report: `docs/final_report.md`
- Presentation: `docs/presentation.md`
- Branch strategy: `docs/version_control_strategy.md`
