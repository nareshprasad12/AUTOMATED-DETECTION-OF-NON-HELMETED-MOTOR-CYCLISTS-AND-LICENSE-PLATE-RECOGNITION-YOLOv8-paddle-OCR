## 📚 Research Publication

This project is based on our IEEE-published research paper.

**Title:**
**Automated Detection of Non-Helmeted Motorcyclists and License Plate Recognition using YOLOv8 and PaddleOCR**

**Published in:**
IEEE

**Paper Link:**
https://ieeexplore.ieee.org/document/11307581
# 🚀 Automated Detection of Non-Helmeted Motorcyclists and License Plate Recognition using YOLOv8 & PaddleOCR

## 📖 Overview

This project is an AI-powered traffic surveillance system that automatically detects motorcyclists who are not wearing helmets and recognizes their license plate numbers. It combines the power of **YOLOv8** for object detection and **PaddleOCR** for Optical Character Recognition (OCR) to improve road safety and automate traffic law enforcement.

The system can detect:
- 🏍️ Motorcycles
- 👤 Riders
- 🪖 Helmet / No Helmet
- 🔢 License Plate Recognition
- 📸 Capture evidence of traffic violations

---

## ✨ Features

- Detect motorcycles in real-time
- Identify riders wearing or not wearing helmets
- Detect and crop license plates
- Extract license plate text using PaddleOCR
- Save violation details automatically
- Works with images and videos
- High accuracy using YOLOv8 object detection

---

## 🛠️ Technologies Used

- Python
- YOLOv8
- OpenCV
- PaddleOCR
- NumPy
- Jupyter Notebook

---

## 📂 Project Structure

```
Helmet-License-Plate-Detection/
│
├── detect.py
├── detect_lic.py
├── helmet.py
├── newapp.py
├── helmet.ipynb
├── yolov3-custom.cfg
├── readme.txt
└── README.md
```

---

## ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/nareshprasad12/AUTOMATED-DETECTION-OF-NON-HELMETED-MOTOR-CYCLISTS-AND-LICENSE-PLATE-RECOGNITION-YOLOv8-paddle-OCR.git
```

Move into the project directory

```bash
cd AUTOMATED-DETECTION-OF-NON-HELMETED-MOTOR-CYCLISTS-AND-LICENSE-PLATE-RECOGNITION-YOLOv8-paddle-OCR
```

Install the required packages

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

Run the application:

```bash
python newapp.py
```

or

```bash
python detect.py
```

---

## 📊 Workflow

1. Input image/video
2. YOLOv8 detects motorcycles and riders
3. Helmet detection is performed
4. License plate is detected
5. PaddleOCR extracts the license plate number
6. Violation details are displayed and saved

---

## 📸 Sample Output

Add screenshots or sample output images here.

Example:

```
Input Image
↓

YOLOv8 Detection
↓

Helmet Detection
↓

License Plate Detection
↓

PaddleOCR Recognition
↓

Violation Report
```

---

## 📚 IEEE Publication

This project is based on our published IEEE research paper.

**Title:**
> **Automated Detection of Non-Helmeted Motorcyclists and License Plate Recognition using YOLOv8 and PaddleOCR**

**Published in:**
IEEE

**Paper Link:**
https://ieeexplore.ieee.org/document/11307581

---

## 🚀 Future Enhancements

- Real-time CCTV integration
- Automatic e-Challan generation
- Cloud database integration
- Vehicle owner information retrieval
- Multi-camera traffic monitoring
- Dashboard for traffic authorities

---

## 👨‍💻 Author

**Naresh Prasad V**

B.Tech – Information Technology

Nandha College of Technology

GitHub:
https://github.com/nareshprasad12

LinkedIn:
(Add your LinkedIn profile here)

---

## ⭐ Support

If you found this project useful, please consider giving it a ⭐ on GitHub.
