import cv2
from ultralytics import YOLO

# 1. Cargar AMBOS modelos localmente
# El general para buscar los carros
modelo_vehiculos = YOLO("yolov8n.pt") 
# El nuevo que acabas de descargar para buscar las placas
modelo_placas = YOLO("best.pt") 

# Iniciar tu cámara USB (o cambiar a "video.mp4")
cap = cv2.VideoCapture(1) 

print("Iniciando Detección Local en Cascada... Presiona 'q' para salir.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # 2. Paso Uno: Encontrar los vehículos (Carros, Motos, Buses, Camiones)
    resultados_vehiculos = modelo_vehiculos(frame, classes=[2, 3, 5, 7], verbose=False)
    
    for r_vehiculo in resultados_vehiculos:
        # Dibujamos las cajas de los vehículos detectados
        frame = r_vehiculo.plot() 
        
        cajas_vehiculos = r_vehiculo.boxes.xyxy.cpu().numpy()
        
        # 3. Paso Dos: Analizar cada vehículo encontrado
        for caja in cajas_vehiculos:
            x1, y1, x2, y2 = map(int, caja)
            
            # Validar que las coordenadas estén dentro del frame
            if y1 < 0 or y2 > frame.shape[0] or x1 < 0 or x2 > frame.shape[1]:
                continue
                
            # Recortamos la imagen para concentrarnos SOLO en el carro
            recorte_vehiculo = frame[y1:y2, x1:x2]
            
            if recorte_vehiculo.size == 0:
                continue

            # 4. Paso Tres: Buscar la placa SOLO dentro de la imagen del carro
            # conf=0.5 significa que solo aceptará placas si está al menos 50% seguro
            resultados_placas = modelo_placas(recorte_vehiculo, conf=0.5, verbose=False)
            
            for r_placa in resultados_placas:
                cajas_placas = r_placa.boxes.xyxy.cpu().numpy()
                
                for c_placa in cajas_placas:
                    px1, py1, px2, py2 = map(int, c_placa)
                    
                    # Ajustar las coordenadas relativas del recorte al tamaño original de la ventana
                    coord_x1 = x1 + px1
                    coord_y1 = y1 + py1
                    coord_x2 = x1 + px2
                    coord_y2 = y1 + py2
                    
                    # Dibujar un recuadro verde neón para resaltar la placa
                    cv2.rectangle(frame, (coord_x1, coord_y1), (coord_x2, coord_y2), (0, 255, 0), 2)
                    
                    # Efecto visual de HUD
                    cv2.putText(frame, "PLACA DETECTADA", (coord_x1, coord_y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow("Sistema ITS - Deteccion de Placas Local", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()