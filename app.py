import gradio as gr
from ultralytics import YOLO
import pandas as pd
import cv2
from pathlib import Path

# --------------------------------
# LOAD TRAINED YOLO MODEL
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

model = YOLO(str(BASE_DIR / "best.pt"))


# --------------------------------
# IMAGE ENHANCEMENT
# --------------------------------

def enhance_image(image):

    # Convert RGB to BGR
    img = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    # Apply CLAHE
    lab = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2LAB
    )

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

    # Apply Unsharp Masking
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

    # Convert back to RGB
    enhanced_rgb = cv2.cvtColor(
        sharpened,
        cv2.COLOR_BGR2RGB
    )

    return enhanced_rgb


# --------------------------------
# YOLO DETECTION
# --------------------------------

def detect_debris(image):

    if image is None:
        empty_table = pd.DataFrame(
            columns=["Object Detected", "Confidence (%)"]
        )

        return None, None, empty_table, "Please upload an image."

    # Enhance uploaded image
    enhanced = enhance_image(image)

    # Convert RGB to BGR for YOLO
    enhanced_bgr = cv2.cvtColor(
        enhanced,
        cv2.COLOR_RGB2BGR
    )

    # Run YOLO prediction
    results = model.predict(
        source=enhanced_bgr,
        conf=0.25,
        verbose=False
    )

    result = results[0]

    # YOLO plot returns BGR
    detection_image = cv2.cvtColor(
        result.plot(),
        cv2.COLOR_BGR2RGB
    )

    detections = []

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        detections.append({
            "Object Detected": model.names[class_id],
            "Confidence (%)": round(confidence * 100, 2)
        })

    detection_df = pd.DataFrame(
        detections,
        columns=["Object Detected", "Confidence (%)"]
    )

    # Detection status
    if len(detections) > 0:

        status = (
            f"Debris Detected: "
            f"{len(detections)} object(s) found."
        )

    else:

        status = (
            "No debris detected above the "
            "25% confidence threshold."
        )

    return enhanced, detection_image, detection_df, status


# --------------------------------
# WEB INTERFACE
# --------------------------------

with gr.Blocks(
    theme=gr.themes.Soft(),
    title="Underwater Debris Detection System"
) as demo:

    # LANDING PAGE
    with gr.Column(visible=True) as landing:

        gr.Markdown("""
        # 🌊 Underwater Debris Detection System

        ### Underwater Image Debris Detection Enhancement Using Machine Learning

        Welcome to the underwater debris detection platform.

        This system uses:

        - CLAHE Image Enhancement
        - Unsharp Masking
        - YOLOv8n Object Detection
        - Confidence Analysis

        Upload an underwater image to identify potential
        plastic pollution and other debris.
        """)

        start_btn = gr.Button(
            "Get Started",
            variant="primary",
            size="lg"
        )

    # MAIN APPLICATION
    with gr.Column(visible=False) as app:

        gr.Markdown("""
        # Underwater Debris Detection

        Upload an underwater image to begin.
        """)

        image_input = gr.Image(
            sources=["upload"],
            type="numpy",
            label="Upload Underwater Image"
        )

        detect_btn = gr.Button(
            "Enhance & Detect Debris",
            variant="primary"
        )

        gr.Markdown("## Image Enhancement Results")

        with gr.Row():

            enhanced_output = gr.Image(
                label="CLAHE + Unsharp Enhanced Image"
            )

            detection_output = gr.Image(
                label="YOLOv8n Detection Result"
            )

        gr.Markdown("## Detection Status")

        status_output = gr.Textbox(
            label="Detection Status",
            interactive=False
        )

        gr.Markdown("## Detection Report")

        output_table = gr.Dataframe(
            label="Detected Underwater Objects",
            interactive=False
        )

        detect_btn.click(
            fn=detect_debris,
            inputs=image_input,
            outputs=[
                enhanced_output,
                detection_output,
                output_table,
                status_output
            ]
        )

        back_btn = gr.Button("Back to Home")

    # PAGE NAVIGATION
    start_btn.click(
        lambda: (
            gr.update(visible=False),
            gr.update(visible=True)
        ),
        outputs=[landing, app]
    )

    back_btn.click(
        lambda: (
            gr.update(visible=True),
            gr.update(visible=False)
        ),
        outputs=[landing, app]
    )


# --------------------------------
# RUN WEBSITE
# --------------------------------

import os
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=False
    )
