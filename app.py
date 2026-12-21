import gradio as gr
from ultralytics import YOLO
import pandas as pd
import cv2
from pathlib import Path

# Load trained model
BASE_DIR = Path(__file__).resolve().parent
model = YOLO(str(BASE_DIR / "best.pt"))


# Image Enhancement
def enhance_image(image):

    img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # CLAHE
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l)

    enhanced_lab = cv2.merge(
        (enhanced_l, a, b)
    )

    clahe_img = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR
    )

    # Unsharp Masking
    blurred = cv2.GaussianBlur(
        clahe_img,
        (0, 0),
        sigmaX=3
    )

    sharpened = cv2.addWeighted(
        clahe_img,
        1.5,
        blurred,
        -0.5,
        0
    )

    return cv2.cvtColor(
        sharpened,
        cv2.COLOR_BGR2RGB
    )


# YOLO Detection
def detect_debris(image):

    if image is None:
        return None, None, pd.DataFrame(
            columns=["Object", "Confidence"]
        )

    enhanced = enhance_image(image)

    # Convert to BGR for YOLO
    enhanced_bgr = cv2.cvtColor(
        enhanced,
        cv2.COLOR_RGB2BGR
    )

    results = model.predict(
        source=enhanced_bgr,
        conf=0.25,
        verbose=False
    )

    detection_image = cv2.cvtColor(
        results[0].plot(),
        cv2.COLOR_BGR2RGB
    )

    detections = []

    for box in results[0].boxes:

        cls = int(box.cls[0])
        confidence = float(box.conf[0])

        detections.append([
            model.names[cls],
            f"{confidence * 100:.2f}%"
        ])

    if not detections:
        detections.append([
            "No debris detected above threshold",
            "N/A"
        ])

    detection_df = pd.DataFrame(
        detections,
        columns=["Object", "Confidence"]
    )

    return enhanced, detection_image, detection_df


# Web Interface
with gr.Blocks(
    theme=gr.themes.Soft(),
    title="Underwater Debris Detection System"
) as demo:

    # Landing Page
    with gr.Column(visible=True) as landing:

        gr.Markdown("""
        # 🌊 Underwater Debris Detection System

        ### CLAHE + Unsharp Masking + YOLOv8n

        Welcome to the underwater debris detection platform.

        Upload an underwater image to detect plastic
        pollution and other marine debris.
        """)

        start_btn = gr.Button(
            "Get Started",
            variant="primary",
            size="lg"
        )

    # Main Application
    with gr.Column(visible=False) as app:

        gr.Markdown("## Upload Underwater Image")

        image_input = gr.Image(
            sources=["upload"],
            type="numpy",
            label="Upload Image"
        )

        detect_btn = gr.Button(
            "Enhance & Detect Debris",
            variant="primary"
        )

        with gr.Row():

            enhanced_output = gr.Image(
                label="CLAHE + Unsharp Enhanced"
            )

            detection_output = gr.Image(
                label="YOLOv8n Detection Result"
            )

        output_table = gr.Dataframe(
            label="Detection Report"
        )

        detect_btn.click(
            detect_debris,
            inputs=image_input,
            outputs=[
                enhanced_output,
                detection_output,
                output_table
            ]
        )

    # Page Navigation
    start_btn.click(
        lambda: (
            gr.update(visible=False),
            gr.update(visible=True)
        ),
        outputs=[landing, app]
    )


import os

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=False
    )