
import socket

IP_IPHONE = "192.168.3.145"
PORT = 8081

print("================================")
print("   TES KONEKSI IP CAMERA")
print("================================")

try:
    koneksi = socket.create_connection(
        (IP_IPHONE, PORT),
        timeout=5
    )

    print("Koneksi ke iPhone BERHASIL!")
    print("IP iPhone:", IP_IPHONE)
    print("Port:", PORT)

    koneksi.close()

except Exception as error:
    print("Koneksi GAGAL!")
    print("Penyebab:", error)
