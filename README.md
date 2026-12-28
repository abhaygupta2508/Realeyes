# REAL EYES 👁️
### AI-Powered Deepfake Detection System

<p align="center">
  <strong>Detecting Synthetic Faces. Building Trust in Digital Media.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow" />
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi" />
  <img src="https://img.shields.io/badge/Deep%20Learning-CNN-purple" />
</p>

---

## 📌 Overview

The rapid advancement of Artificial Intelligence and Generative AI has made it increasingly easy to create highly realistic synthetic images and manipulate existing facial identities. Deepfake technology can be misused for misinformation, identity fraud, impersonation, and digital manipulation.

**RealEyes** is an AI-powered deepfake detection system designed to identify manipulated facial images using Deep Learning and Computer Vision techniques.

The system uses a custom Convolutional Neural Network (CNN) developed with TensorFlow/Keras to classify facial images into two categories:

- **REAL:** An authentic facial image.
- **FAKE:** A manipulated or artificially generated facial image.

RealEyes provides an end-to-end pipeline that combines image preprocessing, deep learning-based classification, confidence scoring, backend inference APIs, and a web-based interface.

The primary objective is to make deepfake detection accessible through a simple interface while maintaining a modular architecture that can be extended for more advanced media-forensics applications.

## 🎯 Problem Statement

With the increasing accessibility of generative AI tools, manipulated facial images are becoming harder to distinguish from authentic photographs.

Traditional visual inspection is often insufficient because modern deepfake techniques can reproduce facial expressions, skin textures, lighting, and other visual characteristics with considerable realism.

RealEyes addresses this problem by leveraging deep learning to identify visual patterns and inconsistencies that may indicate facial manipulation.

### Key Objectives

- Develop a deep learning model for real-versus-fake facial image classification.
- Apply image preprocessing to maintain consistent model inputs.
- Identify facial manipulation patterns through convolutional feature extraction.
- Generate confidence scores alongside classification results.
- Provide an accessible web interface for image-based analysis.
- Expose model inference through a backend API.
- Maintain a modular architecture for future improvements.

## ✨ Features

| Feature | Description |
|---|---|
| Deepfake Detection | Classifies facial images as Real or Fake. |
| Custom CNN | Uses a custom Convolutional Neural Network for feature extraction and classification. |
| Image Preprocessing | Resizes and normalizes input images before inference. |
| Confidence Score | Provides a probability-based prediction score. |
| Image Upload | Allows users to submit images through the web interface. |
| REST API | Provides an interface for backend model inference. |
| Modular Architecture | Separates frontend, backend, and machine learning components. |
| Regularization | Uses dropout and data augmentation to help reduce overfitting. |

## 🏗️ System Architecture

RealEyes follows a modular architecture consisting of three major components:

1. **Frontend Layer:** Handles image uploads and displays prediction results.
2. **Backend Layer:** Validates requests, processes uploaded images, and communicates with the ML model.
3. **Machine Learning Layer:** Performs preprocessing, feature extraction, and binary classification.

### Architecture Diagram

```mermaid
flowchart TD
    A[User] --> B[Web Application]
    B --> C[Image Upload]
    C --> D[Backend API]

    D --> E[Input Validation]
    E --> F[Image Preprocessing]

    F --> G[Resize to 224x224]
    G --> H[Pixel Normalization]

    H --> I[Custom CNN Model]
    I --> J[Feature Extraction]
    J --> K[Binary Classification]

    K --> L[Sigmoid Probability]
    L --> M[Prediction and Confidence]

    M --> N[Backend Response]
    N --> O[Frontend Results]
```

### Component Responsibilities

**Frontend**
- Provides the user interface.
- Accepts image uploads.
- Sends images to the backend.
- Displays classification results and confidence scores.

**Backend**
- Handles incoming API requests.
- Validates uploaded image files.
- Passes valid inputs to the inference pipeline.
- Processes model predictions.
- Returns structured responses.

**Machine Learning**
- Preprocesses input images.
- Extracts discriminative visual features.
- Identifies potential manipulation patterns.
- Generates a binary classification score.

## 🧠 Machine Learning Architecture

RealEyes uses a custom Convolutional Neural Network (CNN) implemented using TensorFlow and Keras.

CNNs are particularly useful for image classification because they automatically learn spatial features from image data.

Instead of manually defining visual characteristics, the network learns hierarchical representations through convolutional operations.

### Model Specifications

| Parameter | Configuration |
|---|---|
| Model Type | Custom CNN |
| Framework | TensorFlow / Keras |
| Input Shape | 224 × 224 × 3 |
| Input Format | RGB |
| Output Type | Binary Classification |
| Activation Function | Sigmoid |
| Loss Function | Binary Cross-Entropy |
| Optimizer | Adam |
| Regularization | Dropout |
| Model Format | `.keras` |

### CNN Workflow

The classification pipeline follows these stages:

**1. Input Layer**

The model receives an RGB facial image with dimensions of 224 × 224 pixels.

**2. Convolutional Layers**

Convolutional layers apply learnable filters to extract spatial features such as edges, textures, patterns, and facial details.

**3. Feature Extraction**

Deeper convolutional layers learn increasingly complex representations that help distinguish authentic and manipulated images.

**4. Pooling**

Pooling operations reduce spatial dimensions and computational complexity while retaining important visual information.

**5. Classification Layers**

Extracted features are passed through dense layers to learn patterns associated with real and fake images.

**6. Dropout**

Dropout randomly disables selected neurons during training to reduce overfitting and improve generalization.

**7. Output Layer**

A single sigmoid neuron generates a probability score for binary classification.

### Model Architecture Flow

```mermaid
flowchart TD
    A[224x224 RGB Image]
    B[Convolutional Layers]
    C[Activation Function]
    D[Pooling Layers]
    E[Deep Feature Extraction]
    F[Flatten / Global Pooling]
    G[Dense Layer]
    H[Dropout]
    I[Sigmoid Output]
    J[Real / Fake Prediction]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J
```

*Note: The diagram represents the high-level CNN architecture. Exact layer counts and filter configurations should match the final training implementation.*

## 🔬 Image Preprocessing

Image preprocessing is an important stage because deep learning models require consistent input dimensions and numerical representations.

RealEyes applies the following preprocessing operations:

**1. Image Loading**

The uploaded image is loaded and decoded using the image-processing pipeline.

**2. Resizing**

Images are resized to 224 × 224 pixels to maintain a consistent input shape.

**3. Color Conversion**

Images are represented in RGB format to maintain consistency with the model's expected input.

**4. Normalization**

Pixel values are normalized to a consistent numerical range before being passed to the neural network.

**5. Model Input**

The processed image is converted into the appropriate tensor format for inference.

The same preprocessing logic must be maintained during training and inference to avoid inconsistencies in model predictions.

## 📚 Dataset and Training

The model is designed to learn differences between authentic and manipulated facial images.

The training scope includes the following manipulation categories:

| Category | Description |
|---|---|
| Real Images | Authentic facial photographs. |
| Face-Swap | Facial identity replacement using another person's face. |
| GAN-Generated | Artificially generated facial images. |
| Blended Manipulation | Images containing locally modified or composited facial regions. |

### Training Pipeline

1. Load and validate the dataset.
2. Separate images into training, validation, and testing subsets.
3. Resize and normalize images.
4. Apply data augmentation to improve variation.
5. Train the custom CNN using the Adam optimizer.
6. Monitor training and validation loss.
7. Apply dropout and early stopping to reduce overfitting.
8. Evaluate the trained model using classification metrics.
9. Export the trained model in Keras format.

### Data Augmentation

Data augmentation helps improve the model's ability to generalize to variations in input images.

Potential transformations include:

- Random horizontal flipping.
- Brightness and contrast variations.
- Small image rotations.
- Random zooming.
- Noise variations.

Only transformations included in the actual training pipeline should be enabled in the final implementation.

### Model Evaluation

The model should be evaluated using the following metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall correct predictions. |
| Precision | Measures how many predicted fake images are actually fake. |
| Recall | Measures how many actual fake images are correctly detected. |
| F1-Score | Provides a balance between precision and recall. |
| ROC-AUC | Measures the model's ability to distinguish between classes. |
| Confusion Matrix | Shows correct and incorrect predictions for each class. |

*Actual evaluation scores should be added after running the final model against the held-out test dataset.*

## 🔄 End-to-End Workflow

The complete inference process works as follows:

1. The user opens the RealEyes web application.
2. The user uploads a facial image.
3. The frontend sends the image to the backend API.
4. The backend validates the uploaded file.
5. The image is resized and normalized.
6. The processed image is passed to the trained CNN.
7. The model generates a sigmoid probability.
8. The prediction is converted into a Real or Fake classification.
9. The backend returns the result and confidence score.
10. The frontend displays the prediction to the user.

## 🔌 API Integration

RealEyes uses a Python backend to expose machine learning inference functionality.

### Prediction Endpoint

`POST /predict`

**Purpose:** Accepts an image and returns its deepfake classification.

**Request Format:** Multipart form-data.

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@sample.jpg"
```

Example response structure:

```json
{
  "label": "FAKE",
  "confidence": 0.93
}
```

The response above is illustrative; actual field names and response structure should match the implemented backend.

### Expected API Responsibilities

- Validate uploaded files.
- Handle unsupported or corrupted images.
- Execute image preprocessing.
- Run model inference.
- Return classification results.
- Handle unexpected inference errors.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | Neural network implementation |
| OpenCV | Computer vision and image processing |
| NumPy | Numerical operations |
| FastAPI | Backend API development |
| HTML | Frontend structure |
| CSS | Frontend styling |
| JavaScript | Frontend interactions |
| Git & GitHub | Version control |

## 📁 Project Structure

```text
Real_Eyes/
│
├── backend/
│   └── Backend API and inference services
│
├── frontend/
│   └── Web application and user interface
│
├── ml/
│   └── Machine learning code, training and model components
│
├── .gitignore
│
└── README.md
```

The three main directories separate the application interface, API services, and machine learning implementation.

## 🚀 Installation and Setup

### Prerequisites

Make sure the following tools are installed:

- Python 3.10 or later.
- Node.js and npm.
- Git.
- A code editor such as VS Code.

A CUDA-compatible GPU can be useful for model training, but GPU availability is not mandatory for basic CPU-based inference.

### 1. Clone the Repository

```bash
git clone https://github.com/AayushShukla23/Real_Eyes.git

cd Real_Eyes
```

### 2. Backend Setup

Navigate to the backend directory:

```bash
cd backend
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Install the backend dependencies using the dependency file provided in the backend directory:

```bash
pip install -r requirements.txt
```

Start the backend using the configured application entry point.

For a FastAPI application, the typical command is:

```bash
uvicorn app:app --reload
```

The entry-point module should match the actual backend implementation.

### 3. Frontend Setup

Open another terminal and navigate to the frontend:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Open the local frontend URL displayed in your terminal.

### 4. Machine Learning Setup

Navigate to the ML directory:

```bash
cd ml
```

Install the dependencies required by the training and inference scripts.

Ensure the trained `.keras` model is available at the path configured by the backend before running predictions.

*The exact training and model-loading commands depend on the scripts and configuration included in the ML directory.*

## 🌐 Live Demo

Explore the deployed application:

**[RealEyes – Live Application](https://realeyes-frontend.vercel.app/)**

**[GitHub Repository](https://github.com/AayushShukla23/Real_Eyes)**

## ⚠️ Limitations

Although deep learning can identify patterns associated with manipulated images, deepfake detection is not a perfect science.

Some limitations include:

- **Unseen Manipulation Techniques:** The model may struggle with manipulation methods that were not represented in its training data.
- **Image Compression:** Low-resolution images and heavy compression may remove useful visual information.
- **Dataset Bias:** Model performance depends on the diversity and quality of the training dataset.
- **False Positives:** Authentic images may occasionally be classified as manipulated.
- **False Negatives:** Sophisticated deepfakes may be classified as authentic.
- **Generalization:** Performance on real-world images may differ from performance on the training and testing datasets.

RealEyes should be treated as an AI-assisted screening tool rather than definitive proof of image authenticity.

## 🔮 Future Enhancements

The project is designed to support several future improvements:

- **Video Deepfake Detection:** Analyze video frames to identify manipulated content.
- **Temporal Analysis:** Integrate LSTM or GRU networks to capture inconsistencies across video frames.
- **Advanced CNN Architectures:** Experiment with transfer learning and transformer-based vision models.
- **Explainable AI:** Integrate Grad-CAM heatmaps to visualize regions influencing predictions.
- **Model Optimization:** Improve inference speed and resource efficiency.
- **Cloud Deployment:** Deploy the inference backend using scalable cloud infrastructure.
- **Dataset Expansion:** Incorporate more diverse real and manipulated images.
- **Performance Benchmarking:** Evaluate the model across multiple datasets and manipulation techniques.

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

To contribute:

1. Fork the repository.
2. Create a new feature branch.
3. Implement your changes.
4. Test your implementation.
5. Submit a pull request with a clear description.

## 🔐 Security

- Do not commit API keys, passwords, or sensitive credentials.
- Validate uploaded files before processing.
- Restrict accepted image formats and file sizes.
- Avoid exposing internal model paths or sensitive server information.

## 📄 License

Refer to the repository's license information before using, modifying, or redistributing this project.

## 👨‍💻 Author

**Aayush Shukla**

- GitHub: [@AayushShukla23](https://github.com/AayushShukla23)
- Project: [RealEyes](https://github.com/AayushShukla23/Real_Eyes)
- Live Demo: [realeyes-frontend.vercel.app](https://realeyes-frontend.vercel.app/)

---

<p align="center">
  <strong>REAL EYES — Making Digital Media More Trustworthy.</strong>
  <br />
  Built with Python, Deep Learning and Computer Vision.
</p>
