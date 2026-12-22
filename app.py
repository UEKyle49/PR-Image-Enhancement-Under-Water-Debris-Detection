import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import gradio as gr
from ultralytics import YOLO
import cv2
from pathlib import Path

# --------------------------------
# LOAD TRAINED YOLO MODEL
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

model = YOLO(str(BASE_DIR / "best.pt"))


# --------------------------------
# RESIZE IMAGE 
# --------------------------------

def resize_image(image, max_size=1024):

    height, width = image.shape[:2]

    scale = min(
        max_size / max(height, width),
        1.0
    )

    if scale < 1.0:

        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        image = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

    return image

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

    # Check if image is uploaded
    if image is None:
        return None, None, [], "Please upload an image."

    # Resize uploaded image
    image = resize_image(
        image,
        max_size=1024
    )

    # Apply CLAHE + Unsharp Masking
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
        imgsz=416,
        device="cpu",
        verbose=False
    )

    result = results[0]

    # Convert detection result to RGB
    detection_image = cv2.cvtColor(
        result.plot(),
        cv2.COLOR_BGR2RGB
    )

    # Store detected objects
    detections = []

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        detections.append([
            model.names[class_id],
            round(confidence * 100, 2)
        ])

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

    return (
        enhanced,
        detection_image,
        detections,
        status
    )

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
            headers=[
                "Object Detected",
                "Confidence (%)"
            ],
            datatype=["str", "number"],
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
            ],
            concurrency_limit=1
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
# RUN WEBSITE LOCALLY OR ON RENDER
# --------------------------------

if __name__ == "__main__":

    if os.environ.get("RENDER") == "true":

        # Running on Render
        demo.launch(
            server_name="0.0.0.0",
            server_port=int(os.environ.get("PORT", 10000)),
            share=False,
            inbrowser=False
        )

    else:

        # Running locally in VS Code
        demo.launch(
            server_name="127.0.0.1",
            server_port=8080,
            share=False,
            inbrowser=True
        )
