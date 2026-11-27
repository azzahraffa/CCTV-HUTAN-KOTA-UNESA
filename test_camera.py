
import cv2

print("Mencari kamera DroidCam...")

camera = None

for index in range(5):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

    if cap.isOpened():
        success, frame = cap.read()

        if success:
            print(f"Kamera ditemukan pada index {index}")
            camera = cap
            break

        cap.release()

if camera is None:
    print("Kamera tidak ditemukan!")
    print("Pastikan DroidCam sudah terhubung.")
else:
    print("Kamera berhasil terhubung!")

    while True:
        success, frame = camera.read()

        if not success:
            print("Gagal membaca kamera.")
            break

        cv2.imshow("DroidCam iPhone", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()
