Face Detection & Recognition System (Python + OpenCV + GUI)

This project is part of my Artificial Intelligence Internship at SyntecxHub.
It is a complete Face Detection and Recognition Application built using Python, OpenCV, and Tkinter with real-time webcam processing and GUI-based controls.

🚀 Project Overview

The system is capable of:

👁️ Detecting faces in real-time using Haar Cascades

🧠 Recognizing registered people using the LBPH face recognizer

🧩 Registering new faces via webcam capture

🗂️ Storing and organizing face datasets

🧼 Deleting registered profiles

🖥️ Running everything through a GUI — no console commands needed

🔧 Features
✅ Face Detection

Real-time detection using OpenCV's Haar Cascade classifier

Draws bounding boxes on detected faces

✅ Face Recognition

Uses LBPH (Local Binary Patterns Histogram) algorithm

Identifies known faces and labels them

Displays “Unknown” for unregistered faces

✅ Registration System

Captures 30 face samples per person

Automatically names and stores dataset images

Re-trains the recognition model after every registration

✅ GUI Interface (Tkinter)

Register New Person

Start Face Recognition

View Registered People

Delete a Person

Exit Application

📁 Project Structure
FaceRecognitionApp/
│
├── dataset/                 # Auto-generated face datasets
├── main.py                  # Main application (GUI + logic)
├── requirements.txt         # Dependencies
└── README.md                # Documentation

🛠️ Technologies Used

Python

OpenCV

OpenCV-Contrib (for LBPH face recognizer)

Tkinter (GUI)

NumPy

📦 Installation Steps
1️⃣ Clone the Project
git clone <your-repo-url>
cd FaceRecognitionApp

2️⃣ Create Virtual Environment
python -m venv venv

3️⃣ Activate Environment

Windows:

venv\Scripts\activate


Mac/Linux:

source venv/bin/activate

4️⃣ Install Dependencies
pip install -r requirements.txt

5️⃣ Run the Application
python main.py

🧪 How It Works
🔹 Registering Faces

Click “Register New Person”

Enter name

Webcam opens and collects face samples

Model re-trains automatically

🔹 Face Recognition

Click “Start Face Recognition”

The app will:

Detect faces

Recognize known people

Label and draw boxes

Press Q to stop

🔹 Managing People

View who is registered

Delete a person to remove their dataset

🎯 Learning Outcomes

Through this project, I learned:

Real-time image processing

How Haar cascades detect faces

LBPH-based face recognition

Dataset collection and preprocessing

GUI application development with Tkinter

Model re-training workflow

Basic computer vision pipeline design
