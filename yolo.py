import cv2
from ultralytics import YOLO

# 1. Cargar el modelo pre-entrenado
# La "n" significa "nano". Es el modelo más rápido, ideal para probar en laptops sin tarjeta gráfica especial.
# La primera vez que corras esto, se descargará automáticamente el archivo yolov8n.pt
model = YOLO("yolov8n.pt") 

# 2. Iniciar la cámara (0 es tu webcam)
cap = cv2.VideoCapture(0)

print("Iniciando YOLOv8... Presiona 'q' para salir.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 3. Pasar el frame al modelo para que detecte los objetos
    # stream=True lo hace más eficiente para video en vivo
    resultados = model(frame, stream=True)

    # 4. Dibujar los resultados en la imagen
    for r in resultados:
        # La función plot() dibuja mágicamente las cajas y los nombres de los objetos
        frame_anotado = r.plot()

    # 5. Mostrar la ventana
    cv2.imshow("Prueba YOLOv8 - Aforo", frame_anotado)

    # Salir con la tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()