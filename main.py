import cv2
import os
import numpy as np

# Paths
dataset_path = "dataset"  # Folder to save face images
if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

# Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Initialize LBPH face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Load dataset for training
def get_images_and_labels(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path)]
    face_samples = []
    ids = []
    for image_path in image_paths:
        gray_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray_img is None:
            continue
        id = int(os.path.split(image_path)[-1].split("_")[0])
        faces = face_cascade.detectMultiScale(gray_img)
        for (x, y, w, h) in faces:
            face_samples.append(gray_img[y:y+h, x:x+w])
            ids.append(id)
    return face_samples, ids

# Train recognizer if dataset exists
if len(os.listdir(dataset_path)) > 0:
    faces, ids = get_images_and_labels(dataset_path)
    recognizer.train(faces, np.array(ids))
    print("Training complete with", len(set(ids)), "people.")

# Capture faces for new person
def register_face(person_id):
    cap = cv2.VideoCapture(0)
    count = 0
    print("Look at the camera to register your face...")
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces_detected = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces_detected:
            count += 1
            face_img = gray[y:y+h, x:x+w]
            cv2.imwrite(f"{dataset_path}/{person_id}_{count}.jpg", face_img)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, f"Images Captured: {count}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow("Register Face", frame)
        if cv2.waitKey(1) & 0xFF == ord('q') or count >= 30:
            break
    cap.release()
    cv2.destroyAllWindows()
    # retrain after adding new person
    faces, ids = get_images_and_labels(dataset_path)
    recognizer.train(faces, np.array(ids))
    print("New person registered and recognizer retrained.")

# Recognize faces in real-time
def recognize_faces():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces_detected = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces_detected:
            face_img = gray[y:y+h, x:x+w]
            id_, conf = recognizer.predict(face_img)
            label = f"Person {id_}" if conf < 80 else "Unknown"
            color = (0, 255, 0) if conf < 80 else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

# Main menu
while True:
    print("\n1. Register new face")
    print("2. Start face recognition")
    print("3. Exit")
    choice = input("Enter choice: ")
    if choice == "1":
        person_id = input("Enter numeric ID for person: ")
        register_face(person_id)
    elif choice == "2":
        recognize_faces()
    elif choice == "3":
        break
    else:
        print("Invalid choice")
