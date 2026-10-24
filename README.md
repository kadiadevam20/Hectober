# PathAware — Visual Obstacle Explainer

**Making the surrounding environment easier to understand through computer vision.**

PathAware is a computer vision project designed to help users understand obstacles and objects in their surroundings using a camera and an AI-powered visual analysis system.

The core idea is simple: capture the environment, identify visible objects, understand their approximate positions, and communicate useful information to the user through a visual interface and optional voice feedback.

## 💡 The Concept

Understanding what is directly ahead can be challenging in unfamiliar or visually complex environments. PathAware explores how computer vision can convert camera input into simple, meaningful information about nearby obstacles.

Instead of showing only an image, the system aims to explain what the camera sees and where detected objects appear in the scene.

## ⚙️ How It Works

1. **Capture:** A smartphone camera captures the user's surroundings.
2. **Process:** The captured image is sent to a computer running PathAware.
3. **Detect:** A locally running computer vision model identifies objects in the image.
4. **Interpret:** The system estimates whether detected objects appear on the left, center, or right of the camera view.
5. **Communicate:** The results are presented through a dashboard, with optional voice feedback.

## 🎯 Project Goals

- Explore real-time object detection using computer vision.
- Convert visual detections into simple, understandable descriptions.
- Investigate basic spatial awareness using object positions.
- Support local processing with free and open-source tools.
- Build a modular application that can be improved and extended over time.

## 🛠️ Technology

The planned technology stack includes:

- **Python** — application logic and image processing
- **FastAPI** — backend and communication between devices
- **OpenCV** — image processing
- **ONNX Runtime** — local model inference, where supported by the selected model
- **HTML, CSS and JavaScript** — web dashboard and smartphone camera interface
- **Browser Speech Synthesis** — optional voice feedback

The final dependencies and model requirements will depend on the implementation.

## 💻 Local-First Approach

PathAware is designed around local processing, avoiding mandatory paid APIs or cloud-based AI services. A compatible pretrained model can run on the user's computer, with CPU support as a fallback where supported.

The smartphone acts as the camera, while the computer performs the image analysis.

## 🚀 Project Status

**Status:** In development

The project aims to provide a practical, modular foundation for camera-based obstacle understanding. Features should be considered available only when they have been implemented and tested.

## 🔮 Future Possibilities

- Improved object tracking across video frames
- More informative spatial descriptions
- Adjustable voice announcements
- Better performance on low-power hardware
- Additional camera and model support

## ⚠️ Limitations and Safety

PathAware is an experimental computer vision project, not a certified mobility aid or a guaranteed obstacle-avoidance system. Object detection can miss obstacles or misclassify objects, and camera position and environmental conditions can affect results.

A lack of detected objects does **not** mean that a path is clear. Do not rely on this project as a substitute for established mobility aids, personal assistance, or safe-navigation practices.

## 🤝 Contributing

Contributions, bug reports, documentation improvements, and ideas are welcome. Please describe proposed changes clearly and test them before submitting a pull request.

## 📄 License

The project license and the licenses of any third-party libraries, pretrained models, and model weights should be documented before redistribution. See the repository's `LICENSE` file for the terms that apply to this project.

---

**PathAware — Turning visual input into understandable information.**
