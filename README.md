# Underwater Image Debris Detection Enhancement Using Pattern Recognition Techniques

A machine learning-based underwater debris detection system integrating CNN-based pattern recognition using YOLOv8n, CLAHE, and Unsharp Masking to enhance underwater images and identify marine pollution.

The project aims to improve underwater image visibility and support automated marine debris detection through image enhancement and machine learning through its pattern recognition basis. 

## 1. Project Overview

Underwater pollution is an environmental concern that affects marine ecosystems. Detecting underwater debris can be challenging because underwater images often suffer from poor lighting, low contrast, blurry objects, and reduced visibility.

This project implements an underwater debris detection system using YOLOv8n, a CNN-based object detection model, combined with image enhancement techniques.

The system allows users to upload underwater images through a web-based interface and receive detection results, including object classifications, bounding boxes, and confidence scores.

## 2. Project Objectives

The main objectives of this project are:

1. Develop an underwater debris detection system using YOLOv8n.
2. Enhance underwater images using CLAHE and Unsharp Masking.
3. Apply CNN-based pattern recognition to identify underwater debris.
4. Evaluate model performance using Precision, Recall, and mean Average Precision (mAP).
5. Develop a web-based platform for underwater image uploads and debris detection.
6. Display detected objects and their corresponding confidence percentages.

## 3. Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Main programming language |
| YOLOv8n | CNN-based object detection |
| Ultralytics | YOLO model implementation |
| OpenCV | Image processing and enhancement |
| CLAHE | Local contrast enhancement |
| Unsharp Masking | Image sharpening |
| NumPy | Image array processing |
| Gradio | Web-based user interface |
| Kaggle | Dataset preparation and model training |
| Visual Studio Code | Website development |
| GitHub | Source code management |
| Render | Cloud website deployment |

## 4. Image Enhancement Techniques

The project implements two image enhancement techniques.

### 4.1 CLAHE

CLAHE stands for Contrast Limited Adaptive Histogram Equalization.

It is used to improve local contrast in underwater images, helping make objects more distinguishable from their surroundings.

### 4.2 Unsharp Masking

Unsharp Masking is an image sharpening technique used to enhance edges and object boundaries.

It works by subtracting a blurred version of an image from the original image to emphasize fine details.

### 4.3 Combined Enhancement

The image preprocessing pipeline follows this sequence:

1. Load the original underwater image.
2. Apply CLAHE.
3. Apply Unsharp Masking.
4. Generate the enhanced image.
5. Perform object detection using YOLOv8n.

These techniques aim to improve image visibility. Their effect on detection performance must be evaluated using model metrics.

## 5. Dataset

The dataset used in this project is the Underwater Plastic Pollution Detection dataset available on Kaggle.

**Dataset Link:**

https://www.kaggle.com/datasets/arnavs19/underwater-plastic-pollution-detection

The dataset is organized into three subsets:

| Dataset | Purpose |
|---------|---------|
| Training | Used to train the YOLOv8n model |
| Validation | Used to evaluate performance during training |
| Testing | Used for final evaluation and prediction testing |

The project utilizes the predefined dataset split without performing additional manual partitioning.

### Dataset Structure

```text
underwater_plastics/
|
|-- train/
|   |-- images/
|   |-- labels/
|
|-- valid/
|   |-- images/
|   |-- labels/
|
|-- test/
|   |-- images/
|   |-- labels/
|
|-- data.yaml
```

The `data.yaml` file defines the dataset paths and object class information required by YOLOv8n.

The dataset is primarily used during model training and evaluation. It is not required for ordinary website predictions after the trained model has been saved.

## 6. CNN-Based Model Development

The project utilizes YOLOv8 Nano (YOLOv8n), a CNN-based object detection model.

The model was initialized using pretrained weights and fine-tuned using the underwater debris dataset.

### Model Training Configuration

| Parameter | Configuration |
|-----------|---------------|
| Model | YOLOv8n |
| Pretrained Weights | yolov8n.pt |
| Maximum Epochs | 50 |
| Image Size | 800 |
| Batch Size | 16 |
| Random Seed | 42 |
| Early Stopping Patience | 20 |
| Image Enhancement | CLAHE + Unsharp Masking |

The trained model is saved as `best.pt` and used for underwater debris prediction.

## 7. Model Evaluation

The YOLOv8n model is evaluated using the following metrics:

- Precision
- Recall
- mAP@50
- mAP@50-95
- Confusion Matrix
- Training and Validation Loss Curves
- Class-Wise Detection Performance

These evaluation methods help assess the model's ability to identify and locate underwater debris.

## 8. Requirements to Run the Program

The following Python libraries are required:

1. ultralytics
2. gradio
3. opencv-python-headless
4. numpy

### Installing the Libraries

Open a terminal in Visual Studio Code.

Run:

```bash
python -m pip install -r requirements.txt
```

Alternatively, install the libraries manually:

```bash
python -m pip install ultralytics gradio opencv-python-headless numpy
```

Ensure that Python and the required libraries are installed before running the application.

## 9. Project File Structure

The website requires the following files:

```text
Underwater-Debris-Detection/
|
|-- app.py
|-- best.pt
|-- requirements.txt
|-- README.md
```

### File Descriptions

| File | Description |
|------|-------------|
| app.py | Main web application |
| best.pt | Trained YOLOv8n model |
| requirements.txt | Python dependencies |
| README.md | Project documentation |

The `best.pt` model must be available at the location expected by `app.py`.

## 10. How to Run the Website Locally

### Step 1: Download the Project

Clone the GitHub repository or download the project files.

### Step 2: Open Visual Studio Code

Open the project folder in Visual Studio Code.

### Step 3: Verify the Model

Ensure that `best.pt` and `app.py` are located in the same folder.

### Step 4: Install Dependencies

Run:

```bash
python -m pip install -r requirements.txt
```

### Step 5: Start the Application

Run:

```bash
python app.py
```

### Step 6: Open the Website

Open the local URL displayed in the terminal.

For the local configuration, the website is accessible at:

http://127.0.0.1:8080

The application must remain running for the website to be accessible.

## 11. How to Use the Website

The website provides a simple interface for underwater debris detection.

### Step 1: Introduction Page

Open the website and click the "Get Started" button.

### Step 2: Upload an Image

Select an underwater image from your computer.

### Step 3: Enhance and Detect

Click the "Enhance & Detect Debris" button.

The system will:

1. Resize the uploaded image if necessary.
2. Apply CLAHE enhancement.
3. Apply Unsharp Masking.
4. Process the enhanced image using YOLOv8n.
5. Identify detected underwater debris.

### Step 4: View the Results

The website displays:

- Enhanced underwater image
- YOLOv8n detection image
- Bounding boxes
- Detected object categories
- Confidence percentages
- Detection status

### Step 5: Review the Detection Report

The detection report provides the detected object names and their corresponding confidence percentages.

Confidence scores represent the model's confidence in individual detections, not its overall accuracy.

If no objects exceed the confidence threshold, the system displays a message indicating that no debris was detected above the threshold.

## 12. Website Deployment

The project can be deployed using Render.

Render allows the Gradio application to be accessed through a public website URL.

Deployment requires:

- GitHub repository
- app.py
- best.pt
- requirements.txt

The website uses the trained YOLOv8n model for inference and does not require retraining during deployment.

You can access the website via accessing through this website: https://pr-image-enhancement-under-water-debris.onrender.com/

### Hosting Limitations

Performance depends on the available server resources.

Free hosting services may have limited CPU and RAM, resulting in slower image processing.

For improved performance, the application includes image resizing and reduced inference resolution.

## 13. Project Limitations

The system has several limitations:

1. Detection performance depends on underwater image quality.
2. Poor visibility and severe blur may affect object detection.
3. The model can only identify object categories learned during training.
4. Image enhancement does not guarantee improved detection accuracy.
5. Smaller inference resolutions may reduce detection performance for small objects.
6. Cloud hosting performance depends on available hardware resources.
7. The system may produce false detections or miss underwater debris.

## 14. Future Improvements

Potential improvements include:

- Comparing additional YOLO architectures.
- Implementing underwater image dehazing.
- Improving model performance through additional training data.
- Optimizing inference using ONNX Runtime.
- Developing a more advanced web interface.
- Supporting underwater video detection.
- Deploying the application on more powerful cloud infrastructure.

## 15. Conclusion

The Underwater Image Debris Detection Enhancement system combines image preprocessing and CNN-based object detection to identify underwater debris.

CLAHE and Unsharp Masking are implemented to enhance underwater image visibility, while YOLOv8n performs object detection and classification.

The Gradio web platform allows users to upload images and view detection results through a simple interface.

This project demonstrates the integration of image enhancement, machine learning, pattern recognition, and web-based application development for underwater debris detection.

