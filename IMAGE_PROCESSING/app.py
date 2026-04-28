import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import cv2
import numpy as np
from flask import Flask, flash, redirect, render_template, request, send_file, session, url_for
from PIL import ExifTags, Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as ReportImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from skimage.metrics import structural_similarity
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename


# Base paths used across the Flask app.
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"
ORIGINAL_DIR = UPLOAD_DIR / "originals"
PROCESSED_DIR = UPLOAD_DIR / "processed"
REPORT_DIR = UPLOAD_DIR / "reports"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024

app = Flask(__name__)
# In a real deployment, set FLASK_SECRET_KEY in your environment instead of using the fallback below.
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "change-this-secret-key")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH


def ensure_directories() -> None:
    """Create folders used by the application if they do not exist yet."""
    for folder in (UPLOAD_DIR, ORIGINAL_DIR, PROCESSED_DIR, REPORT_DIR):
        folder.mkdir(parents=True, exist_ok=True)


# Create upload/report folders at startup so the app can save files immediately.
ensure_directories()

FACE_CASCADE = cv2.CascadeClassifier(
    str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
)
PERSON_DETECTOR = cv2.HOGDescriptor()
PERSON_DETECTOR.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_uploaded_file(file_storage: Any) -> Path:
    """Validate and save an uploaded image to the originals folder."""
    if not file_storage or not file_storage.filename:
        raise ValueError("Please select an image file before submitting the form.")

    if not allowed_file(file_storage.filename):
        raise ValueError("Only PNG, JPG, and JPEG files are allowed.")

    safe_name = secure_filename(file_storage.filename)
    unique_name = f"{uuid.uuid4().hex}_{safe_name}"
    output_path = ORIGINAL_DIR / unique_name
    file_storage.save(output_path)
    return output_path


def load_image(image_path: Path) -> np.ndarray:
    """Read an image from disk using OpenCV."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("The uploaded file could not be opened as an image.")
    return image


def save_processed_image(image: np.ndarray, prefix: str) -> Path:
    """Save a generated image to the processed folder and return its path."""
    filename = f"{prefix}_{uuid.uuid4().hex[:12]}.png"
    output_path = PROCESSED_DIR / filename
    cv2.imwrite(str(output_path), image)
    return output_path


def to_static_path(file_path: Path) -> str:
    """Convert an absolute path inside /static to a URL-friendly relative path."""
    return file_path.relative_to(STATIC_DIR).as_posix()


def from_static_path(relative_path: str | None) -> Path | None:
    if not relative_path:
        return None
    return STATIC_DIR / relative_path


def clamp_int(value: str, minimum: int, maximum: int, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, number))


def clamp_float(value: str, minimum: float, maximum: float, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, number))


def apply_low_light_enhancement(image: np.ndarray) -> np.ndarray:
    """Brighten dark areas using CLAHE in LAB color space."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def enhance_image(
    image: np.ndarray,
    brightness: int,
    contrast: float,
    denoise: bool,
    sharpen: bool,
    low_light: bool,
) -> np.ndarray:
    """Apply the selected enhancement operations in a predictable order."""
    processed = image.copy()

    if low_light:
        processed = apply_low_light_enhancement(processed)

    processed = cv2.convertScaleAbs(processed, alpha=contrast, beta=brightness)

    if denoise:
        processed = cv2.fastNlMeansDenoisingColored(processed, None, 10, 10, 7, 21)

    if sharpen:
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        processed = cv2.filter2D(processed, -1, kernel)

    return processed


def draw_label(image: np.ndarray, box: tuple[int, int, int, int], label: str, color: tuple[int, int, int]) -> None:
    """Draw a box and a readable label on an OpenCV image."""
    x, y, w, h = box
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)

    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    text_width, text_height = text_size
    label_top = max(y - text_height - 12, 0)
    label_bottom = label_top + text_height + 10
    label_right = x + text_width + 12

    cv2.rectangle(image, (x, label_top), (label_right, label_bottom), color, -1)
    cv2.putText(
        image,
        label,
        (x + 6, label_bottom - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def detect_faces(image: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Detect faces with OpenCV's built-in frontal-face cascade."""
    if FACE_CASCADE.empty():
        raise RuntimeError("Face detection model could not be loaded from OpenCV.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(35, 35),
    )

    annotated = image.copy()
    face_boxes: list[tuple[int, int, int, int]] = []

    for (x, y, w, h) in faces:
        box = (int(x), int(y), int(w), int(h))
        face_boxes.append(box)
        draw_label(annotated, box, "Face", (8, 122, 48))

    return annotated, face_boxes


def non_max_suppression(
    candidates: list[dict[str, Any]],
    overlap_threshold: float = 0.35,
) -> list[dict[str, Any]]:
    """Merge heavily overlapping boxes to reduce duplicate detections."""
    if not candidates:
        return []

    boxes = np.array([candidate["box"] for candidate in candidates], dtype=float)
    scores = np.array(
        [float(candidate.get("score", candidate["box"][2] * candidate["box"][3])) for candidate in candidates],
        dtype=float,
    )

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = x1 + boxes[:, 2]
    y2 = y1 + boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()
    picked_indices: list[int] = []

    while order.size > 0:
        index = order[-1]
        picked_indices.append(int(index))
        order = order[:-1]

        if order.size == 0:
            break

        xx1 = np.maximum(x1[index], x1[order])
        yy1 = np.maximum(y1[index], y1[order])
        xx2 = np.minimum(x2[index], x2[order])
        yy2 = np.minimum(y2[index], y2[order])

        width = np.maximum(0, xx2 - xx1 + 1)
        height = np.maximum(0, yy2 - yy1 + 1)
        overlap = (width * height) / areas[order]
        order = order[overlap <= overlap_threshold]

    return [candidates[index] for index in picked_indices]


def detect_persons(image: np.ndarray) -> list[dict[str, Any]]:
    """Detect standing people using OpenCV's built-in HOG detector."""
    boxes, weights = PERSON_DETECTOR.detectMultiScale(
        image,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05,
    )

    candidates: list[dict[str, Any]] = []
    for (x, y, w, h), weight in zip(boxes, weights):
        confidence = float(weight)
        if confidence < 0.2:
            continue
        candidates.append(
            {
                "label": "Person",
                "box": (int(x), int(y), int(w), int(h)),
                "score": confidence,
            }
        )

    return non_max_suppression(candidates, overlap_threshold=0.3)


def find_contours(binary_image: np.ndarray) -> list[np.ndarray]:
    contours_result = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours_result[0] if len(contours_result) == 2 else contours_result[1]


def detect_vehicle_candidates(image: np.ndarray) -> list[dict[str, Any]]:
    """
    Detect vehicle-like rectangular regions.
    This is a heuristic and should be treated as a visual aid, not a confirmed classification.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lower_half = gray[gray.shape[0] // 2 :, :]
    blurred = cv2.GaussianBlur(lower_half, (5, 5), 0)
    edges = cv2.Canny(blurred, 60, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    merged_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours = find_contours(merged_edges)
    image_area = image.shape[0] * image.shape[1]
    y_offset = gray.shape[0] // 2

    candidates: list[dict[str, Any]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspect_ratio = w / max(h, 1)

        if area < image_area * 0.01 or area > image_area * 0.30:
            continue
        if w < 60 or h < 25:
            continue
        if not 1.2 <= aspect_ratio <= 4.8:
            continue

        candidates.append(
            {
                "label": "Vehicle candidate",
                "box": (int(x), int(y + y_offset), int(w), int(h)),
                "score": float(area),
            }
        )

    suppressed = non_max_suppression(candidates, overlap_threshold=0.25)
    return suppressed[:3]


def detect_weapon_candidates(image: np.ndarray) -> list[dict[str, Any]]:
    """
    Highlight elongated high-contrast regions that may deserve manual review.
    This is heuristic only and is intentionally labeled as a candidate.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 90, 200)
    dilated = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    contours = find_contours(dilated)
    image_area = image.shape[0] * image.shape[1]
    candidates: list[dict[str, Any]] = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        long_side = max(w, h)
        short_side = max(1, min(w, h))
        aspect_ratio = long_side / short_side

        if area < image_area * 0.0015 or area > image_area * 0.05:
            continue
        if aspect_ratio < 2.5:
            continue
        if long_side < 45:
            continue
        if short_side > image.shape[0] * 0.18:
            continue

        candidates.append(
            {
                "label": "Weapon-like candidate",
                "box": (int(x), int(y), int(w), int(h)),
                "score": float(area * aspect_ratio),
            }
        )

    suppressed = non_max_suppression(candidates, overlap_threshold=0.20)
    return suppressed[:2]


def detect_basic_objects(image: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Run the basic object-detection pipeline and draw all detections."""
    annotated = image.copy()

    persons = detect_persons(image)
    vehicles = detect_vehicle_candidates(image)
    weapons = detect_weapon_candidates(image)

    for detection in persons:
        draw_label(annotated, detection["box"], detection["label"], (0, 98, 255))

    for detection in vehicles:
        draw_label(annotated, detection["box"], detection["label"], (184, 115, 0))

    for detection in weapons:
        draw_label(annotated, detection["box"], detection["label"], (0, 0, 200))

    summary = {
        "persons": len(persons),
        "vehicle_candidates": len(vehicles),
        "weapon_candidates": len(weapons),
    }
    return annotated, summary


def compare_images(image_a: np.ndarray, image_b: np.ndarray) -> tuple[float, np.ndarray, int]:
    """Compare two images with structural similarity and highlight differing areas."""
    target_width = min(image_a.shape[1], image_b.shape[1], 900)
    target_height = min(image_a.shape[0], image_b.shape[0], 900)

    if target_width <= 0 or target_height <= 0:
        raise ValueError("One of the uploaded images is empty or invalid.")

    resized_a = cv2.resize(image_a, (target_width, target_height))
    resized_b = cv2.resize(image_b, (target_width, target_height))

    gray_a = cv2.cvtColor(resized_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(resized_b, cv2.COLOR_BGR2GRAY)

    score, diff_map = structural_similarity(gray_a, gray_b, full=True)
    diff_map = (diff_map * 255).astype("uint8")
    threshold = cv2.threshold(diff_map, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    highlighted = resized_b.copy()
    contours = find_contours(threshold)
    difference_count = 0
    minimum_area = target_width * target_height * 0.003

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < minimum_area:
            continue
        difference_count += 1
        cv2.rectangle(highlighted, (x, y), (x + w, y + h), (0, 0, 255), 2)

    return round(max(0.0, min(100.0, score * 100)), 2), highlighted, difference_count


def to_decimal_degrees(value: Any) -> float:
    degrees = float(value[0])
    minutes = float(value[1])
    seconds = float(value[2])
    return degrees + (minutes / 60.0) + (seconds / 3600.0)


def parse_gps_coordinates(gps_info: Any) -> str | None:
    if not gps_info:
        return None

    gps_data = {ExifTags.GPSTAGS.get(key, key): value for key, value in gps_info.items()}

    latitude = gps_data.get("GPSLatitude")
    latitude_ref = gps_data.get("GPSLatitudeRef")
    longitude = gps_data.get("GPSLongitude")
    longitude_ref = gps_data.get("GPSLongitudeRef")

    if not all([latitude, latitude_ref, longitude, longitude_ref]):
        return None

    lat_value = to_decimal_degrees(latitude)
    lon_value = to_decimal_degrees(longitude)

    if latitude_ref in {"S", "s"}:
        lat_value = -lat_value
    if longitude_ref in {"W", "w"}:
        lon_value = -lon_value

    return f"{lat_value:.6f}, {lon_value:.6f}"


def extract_metadata(image_path: Path) -> dict[str, str]:
    """Extract user-friendly metadata from EXIF and basic file properties."""
    metadata: dict[str, str] = {
        "File name": image_path.name,
        "File size": f"{image_path.stat().st_size / 1024:.2f} KB",
    }

    with Image.open(image_path) as image_file:
        metadata["Image format"] = image_file.format or "Unknown"
        metadata["Resolution"] = f"{image_file.width} x {image_file.height}"
        metadata["Color mode"] = image_file.mode

        exif_data = image_file.getexif()
        if exif_data:
            readable_exif = {ExifTags.TAGS.get(tag, tag): value for tag, value in exif_data.items()}

            captured_at = readable_exif.get("DateTimeOriginal") or readable_exif.get("DateTime")
            if captured_at:
                metadata["Captured at"] = str(captured_at)

            camera_make = readable_exif.get("Make")
            camera_model = readable_exif.get("Model")
            if camera_make or camera_model:
                metadata["Camera"] = f"{camera_make or ''} {camera_model or ''}".strip()

            software = readable_exif.get("Software")
            if software:
                metadata["Software"] = str(software)

            gps_location = parse_gps_coordinates(readable_exif.get("GPSInfo"))
            if gps_location:
                metadata["GPS location"] = gps_location
        else:
            metadata["EXIF"] = "No EXIF metadata found in this file."

    return metadata


def build_report_context(
    operation_title: str,
    findings: list[str],
    metadata_items: list[tuple[str, str]],
    image_panels: list[dict[str, str]],
    analysis_note: str | None = None,
    comparison_score: float | None = None,
) -> dict[str, Any]:
    """Store only simple serializable values so Flask can keep them in session."""
    return {
        "operation_title": operation_title,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "findings": findings,
        "metadata_items": metadata_items,
        "image_panels": image_panels,
        "analysis_note": analysis_note,
        "comparison_score": comparison_score,
    }


def remember_report(report_context: dict[str, Any]) -> None:
    session["latest_report"] = report_context


def create_report_image(image_path: Path) -> ReportImage:
    """Create a scaled reportlab image that fits nicely on the page."""
    with Image.open(image_path) as image_file:
        width, height = image_file.size

    max_width = 5.8 * inch
    max_height = 3.8 * inch
    scale = min(max_width / width, max_height / height, 1.0)
    report_image = ReportImage(str(image_path), width=width * scale, height=height * scale)
    return report_image


def generate_pdf_report(report_context: dict[str, Any]) -> Path:
    """Generate a downloadable PDF report from the latest analysis result."""
    report_filename = f"crime_report_{uuid.uuid4().hex[:10]}.pdf"
    report_path = REPORT_DIR / report_filename

    styles = getSampleStyleSheet()
    story: list[Any] = []

    story.append(Paragraph("Crime Investigation Image Analysis Report", styles["Title"]))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(f"Analysis Type: {escape(report_context['operation_title'])}", styles["Heading2"]))
    story.append(Paragraph(f"Generated At: {escape(report_context['generated_at'])}", styles["Normal"]))
    story.append(Spacer(1, 0.2 * inch))

    if report_context.get("comparison_score") is not None:
        story.append(
            Paragraph(
                f"Similarity Score: {report_context['comparison_score']:.2f}%",
                styles["Heading3"],
            )
        )
        story.append(Spacer(1, 0.1 * inch))

    story.append(Paragraph("Findings", styles["Heading3"]))
    for finding in report_context.get("findings", []):
        story.append(Paragraph(f"- {escape(str(finding))}", styles["BodyText"]))
    story.append(Spacer(1, 0.2 * inch))

    analysis_note = report_context.get("analysis_note")
    if analysis_note:
        story.append(Paragraph("Investigator Note", styles["Heading3"]))
        story.append(Paragraph(escape(analysis_note), styles["BodyText"]))
        story.append(Spacer(1, 0.2 * inch))

    metadata_items = report_context.get("metadata_items", [])
    if metadata_items:
        story.append(Paragraph("Metadata", styles["Heading3"]))
        metadata_table = Table([["Field", "Value"], *metadata_items], colWidths=[2.0 * inch, 4.0 * inch])
        metadata_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e5f")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#8aa4b0")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f5f7f8")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ]
            )
        )
        story.append(metadata_table)
        story.append(Spacer(1, 0.2 * inch))

    for panel in report_context.get("image_panels", []):
        image_path = from_static_path(panel.get("static_path"))
        if not image_path or not image_path.exists():
            continue

        story.append(Paragraph(escape(panel.get("title", "Image")), styles["Heading3"]))
        story.append(create_report_image(image_path))
        caption = panel.get("caption")
        if caption:
            story.append(Paragraph(escape(caption), styles["Italic"]))
        story.append(Spacer(1, 0.18 * inch))

    document = SimpleDocTemplate(
        str(report_path),
        pagesize=A4,
        rightMargin=30,
        leftMargin=30,
        topMargin=30,
        bottomMargin=30,
    )
    document.build(story)
    return report_path


def prepare_result_page(
    operation_title: str,
    operation_description: str,
    image_panels: list[dict[str, str]],
    findings: list[str],
    summary_items: list[tuple[str, str]] | None = None,
    metadata_items: list[tuple[str, str]] | None = None,
    analysis_note: str | None = None,
    comparison_score: float | None = None,
):
    summary_items = summary_items or []
    metadata_items = metadata_items or []

    report_context = build_report_context(
        operation_title=operation_title,
        findings=findings,
        metadata_items=metadata_items,
        image_panels=image_panels,
        analysis_note=analysis_note,
        comparison_score=comparison_score,
    )
    remember_report(report_context)

    return render_template(
        "result.html",
        operation_title=operation_title,
        operation_description=operation_description,
        image_panels=image_panels,
        findings=findings,
        summary_items=summary_items,
        metadata_items=metadata_items,
        analysis_note=analysis_note,
        comparison_score=comparison_score,
    )


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/enhance")
def enhance_route():
    try:
        image_path = save_uploaded_file(request.files.get("image"))
        image = load_image(image_path)

        brightness = clamp_int(request.form.get("brightness", "0"), -100, 100, 0)
        contrast = clamp_float(request.form.get("contrast", "1.0"), 0.5, 2.5, 1.0)
        denoise = request.form.get("denoise") == "on"
        sharpen = request.form.get("sharpen") == "on"
        low_light = request.form.get("low_light") == "on"

        enhanced = enhance_image(image, brightness, contrast, denoise, sharpen, low_light)
        processed_path = save_processed_image(enhanced, "enhanced")
        metadata = extract_metadata(image_path)

        findings = [
            f"Brightness offset applied: {brightness}.",
            f"Contrast multiplier applied: {contrast:.1f}.",
            f"Noise reduction: {'enabled' if denoise else 'disabled'}.",
            f"Sharpening: {'enabled' if sharpen else 'disabled'}.",
            f"Low-light enhancement: {'enabled' if low_light else 'disabled'}.",
        ]

        image_panels = [
            {
                "title": "Uploaded Image",
                "caption": "Original uploaded evidence image.",
                "url": url_for("static", filename=to_static_path(image_path)),
                "static_path": to_static_path(image_path),
            },
            {
                "title": "Enhanced Image",
                "caption": "Output after enhancement filters were applied.",
                "url": url_for("static", filename=to_static_path(processed_path)),
                "static_path": to_static_path(processed_path),
            },
        ]

        summary_items = [
            ("Brightness", str(brightness)),
            ("Contrast", f"{contrast:.1f}"),
            ("Noise Reduction", "On" if denoise else "Off"),
            ("Sharpening", "On" if sharpen else "Off"),
            ("Low-Light Boost", "On" if low_light else "Off"),
        ]

        return prepare_result_page(
            operation_title="Image Enhancement",
            operation_description="The uploaded image was enhanced using the processing options you selected.",
            image_panels=image_panels,
            findings=findings,
            summary_items=summary_items,
            metadata_items=list(metadata.items()),
        )

    except ValueError as error:
        flash(str(error))
        return redirect(url_for("index"))
    except Exception as error:
        app.logger.exception("Enhancement failed: %s", error)
        flash("Image enhancement failed. Please try a different image.")
        return redirect(url_for("index"))


@app.post("/detect-faces")
def detect_faces_route():
    try:
        image_path = save_uploaded_file(request.files.get("image"))
        image = load_image(image_path)
        annotated, faces = detect_faces(image)
        output_path = save_processed_image(annotated, "faces")
        metadata = extract_metadata(image_path)

        findings = [f"{len(faces)} face(s) detected in the uploaded image."]
        if not faces:
            findings.append("No frontal faces were detected with the current OpenCV model.")

        image_panels = [
            {
                "title": "Uploaded Image",
                "caption": "Original uploaded evidence image.",
                "url": url_for("static", filename=to_static_path(image_path)),
                "static_path": to_static_path(image_path),
            },
            {
                "title": "Face Detection Output",
                "caption": "Faces are highlighted with green bounding boxes.",
                "url": url_for("static", filename=to_static_path(output_path)),
                "static_path": to_static_path(output_path),
            },
        ]

        return prepare_result_page(
            operation_title="Face Detection",
            operation_description="Frontal faces were searched using OpenCV's built-in cascade classifier.",
            image_panels=image_panels,
            findings=findings,
            summary_items=[("Faces Detected", str(len(faces)))],
            metadata_items=list(metadata.items()),
        )

    except ValueError as error:
        flash(str(error))
        return redirect(url_for("index"))
    except Exception as error:
        app.logger.exception("Face detection failed: %s", error)
        flash("Face detection failed. Please try a different image.")
        return redirect(url_for("index"))


@app.post("/detect-objects")
def detect_objects_route():
    try:
        image_path = save_uploaded_file(request.files.get("image"))
        image = load_image(image_path)
        annotated, summary = detect_basic_objects(image)
        output_path = save_processed_image(annotated, "objects")
        metadata = extract_metadata(image_path)

        findings = [
            f"Person detections: {summary['persons']}.",
            f"Vehicle candidates: {summary['vehicle_candidates']}.",
            f"Weapon-like candidates: {summary['weapon_candidates']}.",
        ]

        if summary["persons"] == 0 and summary["vehicle_candidates"] == 0 and summary["weapon_candidates"] == 0:
            findings.append("No strong object candidates were found in the uploaded image.")

        analysis_note = (
            "Person detection uses OpenCV's built-in HOG detector. "
            "Vehicle and weapon-like boxes are heuristic candidates only and must be verified manually."
        )

        image_panels = [
            {
                "title": "Uploaded Image",
                "caption": "Original uploaded evidence image.",
                "url": url_for("static", filename=to_static_path(image_path)),
                "static_path": to_static_path(image_path),
            },
            {
                "title": "Object Detection Output",
                "caption": "Detected people and heuristic review candidates are boxed for quick review.",
                "url": url_for("static", filename=to_static_path(output_path)),
                "static_path": to_static_path(output_path),
            },
        ]

        summary_items = [
            ("Persons", str(summary["persons"])),
            ("Vehicle Candidates", str(summary["vehicle_candidates"])),
            ("Weapon-Like Candidates", str(summary["weapon_candidates"])),
        ]

        return prepare_result_page(
            operation_title="Basic Object Detection",
            operation_description="The system searched for people and also highlighted vehicle and weapon-like shapes for manual review.",
            image_panels=image_panels,
            findings=findings,
            summary_items=summary_items,
            metadata_items=list(metadata.items()),
            analysis_note=analysis_note,
        )

    except ValueError as error:
        flash(str(error))
        return redirect(url_for("index"))
    except Exception as error:
        app.logger.exception("Object detection failed: %s", error)
        flash("Object detection failed. Please try a different image.")
        return redirect(url_for("index"))


@app.post("/extract-metadata")
def metadata_route():
    try:
        image_path = save_uploaded_file(request.files.get("image"))
        metadata = extract_metadata(image_path)

        findings = [
            "Metadata extraction completed successfully.",
            "Location and capture time are shown only when they exist in the source file.",
        ]

        image_panels = [
            {
                "title": "Uploaded Image",
                "caption": "Metadata was extracted from this image file.",
                "url": url_for("static", filename=to_static_path(image_path)),
                "static_path": to_static_path(image_path),
            }
        ]

        return prepare_result_page(
            operation_title="Metadata Extraction",
            operation_description="The system extracted available EXIF and file-level metadata from the uploaded image.",
            image_panels=image_panels,
            findings=findings,
            summary_items=[
                ("Image Format", metadata.get("Image format", "Unknown")),
                ("Resolution", metadata.get("Resolution", "Unknown")),
            ],
            metadata_items=list(metadata.items()),
        )

    except ValueError as error:
        flash(str(error))
        return redirect(url_for("index"))
    except Exception as error:
        app.logger.exception("Metadata extraction failed: %s", error)
        flash("Metadata extraction failed. Please try a different image.")
        return redirect(url_for("index"))


@app.post("/compare-images")
def compare_route():
    try:
        image_path_a = save_uploaded_file(request.files.get("image_a"))
        image_path_b = save_uploaded_file(request.files.get("image_b"))
        image_a = load_image(image_path_a)
        image_b = load_image(image_path_b)

        similarity_score, highlighted_diff, difference_count = compare_images(image_a, image_b)
        diff_path = save_processed_image(highlighted_diff, "comparison")

        findings = [
            f"Similarity score: {similarity_score:.2f}%.",
            f"Highlighted difference regions: {difference_count}.",
        ]

        if image_a.shape[:2] != image_b.shape[:2]:
            findings.append("The images had different resolutions, so both were resized before comparison.")

        image_panels = [
            {
                "title": "Image A",
                "caption": "First image submitted for comparison.",
                "url": url_for("static", filename=to_static_path(image_path_a)),
                "static_path": to_static_path(image_path_a),
            },
            {
                "title": "Image B",
                "caption": "Second image submitted for comparison.",
                "url": url_for("static", filename=to_static_path(image_path_b)),
                "static_path": to_static_path(image_path_b),
            },
            {
                "title": "Difference Highlights",
                "caption": "Areas marked in red show visible structural differences.",
                "url": url_for("static", filename=to_static_path(diff_path)),
                "static_path": to_static_path(diff_path),
            },
        ]

        return prepare_result_page(
            operation_title="Image Comparison",
            operation_description="The two uploaded images were compared using structural similarity scoring.",
            image_panels=image_panels,
            findings=findings,
            summary_items=[
                ("Similarity Score", f"{similarity_score:.2f}%"),
                ("Difference Regions", str(difference_count)),
            ],
            comparison_score=similarity_score,
        )

    except ValueError as error:
        flash(str(error))
        return redirect(url_for("index"))
    except Exception as error:
        app.logger.exception("Image comparison failed: %s", error)
        flash("Image comparison failed. Please try again with two valid images.")
        return redirect(url_for("index"))


@app.post("/generate-report")
def generate_report_route():
    report_context = session.get("latest_report")
    if not report_context:
        flash("Run an analysis first so the system has data to include in the report.")
        return redirect(url_for("index"))

    try:
        report_path = generate_pdf_report(report_context)
        return send_file(report_path, as_attachment=True, download_name=report_path.name)
    except Exception as error:
        app.logger.exception("Report generation failed: %s", error)
        flash("The report could not be generated right now. Please try again.")
        return redirect(url_for("index"))


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error):
    flash("The uploaded file is too large. Please use an image smaller than 16 MB.")
    return redirect(url_for("index"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
