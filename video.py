import cv2
from ultralytics import YOLO
import easyocr

car_plate_detection = YOLO("models/car_plate_recognition.pt")
reader = easyocr.Reader(['en'])  # Добавь 'ru' если кириллические номера

# Пути
video_path = 'input_videos/1.mp4'
output_path = 'output_videos/result.mp4'

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Не удалось открыть видео.")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

print("Начинаем обработку видео...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = car_plate_detection.predict(frame, verbose=False)

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

            plate_crop = frame[y1:y2, x1:x2]

            ocr_result = reader.readtext(plate_crop)

            text = ""
            if len(ocr_result) > 0:
                text = ocr_result[0][1]
                print("Распознанный номер:", text)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    out.write(frame)

    cv2.imshow("License Plate Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Готово! Результат сохранён в:", output_path)
