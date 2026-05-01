import cv2
from fer import FER # Corrected import statement

# Initialize the face detector and emotion analyzer
# FER uses a CNN model to detect face emotions
emotion_detector = FER(mtcnn=True) # mtcnn=True makes it more accurate but slower

# Start video capture
cap = cv2.VideoCapture(0)
print("Starting analysis. Press 'q' to exit.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Analyze the frame for emotions
        result = emotion_detector.detect_emotions(frame)

        if result:
            for face in result:
                (x, y, w, h) = face["box"]
                # Extract dominant emotion
                emotions = face["emotions"]
                dominant_emotion = max(emotions, key=emotions.get)

                # Map specific reactions
                # The 'if' condition in the original code wasn't necessary as 
                # all detected emotions will have a value
                label = f"{dominant_emotion} {emotions[dominant_emotion]:.2f}"

                # Draw bounding box and emotion text
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2) # Corrected color syntax

        # Display the result
        cv2.imshow('Face Emotion Detector', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"An error occurred: {e}")

finally:
    # Ensure resources are released
    cap.release()
    cv2.destroyAllWindows()

