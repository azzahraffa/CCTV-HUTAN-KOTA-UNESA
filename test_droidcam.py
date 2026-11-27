
import cv2

# Coba beberapa indeks kamera
for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)

    if cap.isOpened():
        ret, frame = cap.read()

        if ret:
            print(f"Kamera ditemukan pada index: {i}")
            cv2.imshow("Tes Kamera DroidCam", frame)
            cv2.waitKey(0)

        cap.release()

cv2.destroyAllWindows()
