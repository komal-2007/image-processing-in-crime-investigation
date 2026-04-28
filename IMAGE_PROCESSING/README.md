# CrimeLens: Image Processing in Crime Investigation

CrimeLens is a beginner-friendly Flask web application for reviewing crime-related images. It supports:

- Image upload and preview
- Image enhancement
- Face detection
- Basic object detection
- Image similarity comparison
- Metadata extraction
- PDF report generation

## Project Structure

```text
project/
├── app.py
├── requirements.txt
├── README.md
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── main.js
│   └── uploads/
│       ├── originals/
│       ├── processed/
│       └── reports/
└── templates/
    ├── index.html
    └── result.html
```

## Python Version

Use Python `3.10` or newer.

## Setup Instructions

1. Open a terminal in the project folder.
2. Create a virtual environment:

```powershell
python -m venv .venv
```

3. Activate the virtual environment:

```powershell
.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```powershell
pip install -r requirements.txt
```

5. Run the Flask app:

```powershell
python app.py
```

6. Open your browser and go to:

```text
http://127.0.0.1:5000
```

## Notes

- The object-detection module uses OpenCV's built-in person detector and heuristic candidate detection for vehicle-like and weapon-like shapes.
- Vehicle and weapon-like detections should be treated as review aids, not final evidence classifications.
- Generated reports are saved automatically in `static/uploads/reports/`.
