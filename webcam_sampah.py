import cv2
import numpy as np
import tensorflow as tf

#1 Load model yang sudah dilatih
model = tf.keras.models.load_model("model_sampah.h5")

#2 Membuka pengambilan webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam tidak bisa dibuka")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Miror webcam
    frame = cv2.flip(frame, 1)

#3 Preprocessing frame: resize + normalisasi
    img = cv2.resize(frame, (150, 150))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)  # batch dimensi

#4 Memprediksi dan memvisualisasikan model
    pred = model.predict(img)[0][0]

#5 Menganalisis logika klasifikasi
    if pred > 0.5:
        label = f"PLASTIK ({pred*100:.2f}%)"
        color = (0, 0, 255)   # merah
    else:
        label = f"NON-PLASTIK ({(1-pred)*100:.2f}%)"
        color = (0, 255, 0)   # hijau

#6 Memvisualisasikan label di output
    cv2.putText(
        frame,
        label,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.imshow("Deteksi Sampah - Tekan Q untuk keluar", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
