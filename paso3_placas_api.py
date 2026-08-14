import cv2
from ultralytics import YOLO
from inference_sdk import InferenceHTTPClient

# 1. Cargar modelo local para vehículos (El que ya tienes)
modelo_vehiculos = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(1) # Tu cámara USB o video MP4

# 2. Configurar cliente de Roboflow para Placas (NUBE)
# IMPORTANTE: Reemplaza los asteriscos con tu API KEY real
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="9sLNXyE5Tki1GgH41ICG" 
)

print("Iniciando Detección Híbrida (Local + Nube)... Presiona 'q' para salir.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # 3. Buscar vehículos localmente (Rápido)
    resultados_vehiculos = modelo_vehiculos(frame, classes=[2, 3, 5, 7], verbose=False)
    
    for r_vehiculo in resultados_vehiculos:
        frame = r_vehiculo.plot() # Dibuja la caja del carro
        cajas_vehiculos = r_vehiculo.boxes.xyxy.cpu().numpy()
        
        for caja in cajas_vehiculos:
            x1, y1, x2, y2 = map(int, caja)
            
            # Evitar errores si el carro está saliendo de la pantalla
            if y1 < 0 or y2 > frame.shape[0] or x1 < 0 or x2 > frame.shape[1]:
                continue
                
            recorte_vehiculo = frame[y1:y2, x1:x2]
            if recorte_vehiculo.size == 0:
                continue

            # 4. ENVIAR RECORTE A LA NUBE (ROBOFLOW API)
            try:
                # La librería de Roboflow acepta directamente el recorte de OpenCV
                result = CLIENT.infer(recorte_vehiculo, model_id="license-plate-detection-agqth/3")
                
                # 5. Extraer coordenadas y dibujar
                if "predictions" in result:
                    for pred in result["predictions"]:
                        # Roboflow devuelve el centro (x,y) y el ancho/alto
                        px, py = int(pred["x"]), int(pred["y"])
                        pw, ph = int(pred["width"]), int(pred["height"])
                        
                        # Convertir a coordenadas x1, y1, x2, y2
                        px1 = int(px - pw/2)
                        py1 = int(py - ph/2)
                        px2 = int(px + pw/2)
                        py2 = int(py + ph/2)

                        # Ajustar las coordenadas para dibujarlas en la pantalla completa original
                        coord_x1 = x1 + px1
                        coord_y1 = y1 + py1
                        coord_x2 = x1 + px2
                        coord_y2 = y1 + py2
                        
                        # Dibujar recuadro VERDE para la placa
                        cv2.rectangle(frame, (coord_x1, coord_y1), (coord_x2, coord_y2), (0, 255, 0), 2)
                        cv2.putText(frame, "PLACA", (coord_x1, coord_y1 - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            except Exception as e:
                # Si el internet falla un microsegundo, lo ignoramos para que no se cierre el programa
                pass 

    cv2.imshow("Sistema ITS - Híbrido", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()