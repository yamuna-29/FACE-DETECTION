import sys

import cv2


CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
ANALYZE_EVERY_N_FRAMES = 15


def load_face_detector():
    detector = cv2.CascadeClassifier(CASCADE_PATH)
    if detector.empty():
        raise RuntimeError(f"Could not load face detector from {CASCADE_PATH}")
    return detector


def get_emotion(analyzer, face_image):
    result = analyzer.analyze(
        face_image,
        actions=["emotion"],
        enforce_detection=False,
        silent=True,
    )

    if isinstance(result, list):
        result = result[0]

    return result.get("dominant_emotion", "unknown")


def main():
    try:
        from deepface import DeepFace
    except Exception as exc:
        print(f"Failed to import DeepFace: {exc}")
        sys.exit(1)

    face_cascade = load_face_detector()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not access the webcam. Check camera permissions or whether another app is using it.")
        sys.exit(1)

    print("Press 'q' to exit")

    frame_count = 0
    face_labels = {}

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read a frame from the webcam.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.3,
                minNeighbors=5,
                minSize=(60, 60),
            )

            should_analyze = frame_count % ANALYZE_EVERY_N_FRAMES == 0
            updated_labels = {}

            for index, (x, y, w, h) in enumerate(faces):
                face = frame[y : y + h, x : x + w]
                label = face_labels.get(index, "detecting...")

                if should_analyze and face.size > 0:
                    try:
                        label = get_emotion(DeepFace, face)
                    except Exception as exc:
                        label = "analysis error"
                        print(f"Face analysis failed: {exc}")

                updated_labels[index] = label

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    label,
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

            face_labels = updated_labels
            cv2.imshow("Emotion Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            frame_count += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
