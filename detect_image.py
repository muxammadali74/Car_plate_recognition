import cv2
from ultralytics import YOLO
import easyocr

car_plate_detection = YOLO("models/car_plate_recognition.pt")
reader = easyocr.Reader(['en'])

photo_path = 'input_videos/1.jpg'

frame = cv2.imread(photo_path)

results = car_plate_detection.predict(frame)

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
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

cv2.imshow("Result", frame)
cv2.imwrite('outputs/output.png', frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
