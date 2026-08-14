import cv2
from ultralytics import YOLO

# 1. Cargar el modelo
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(1)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
# 2. Variables para el Aforo
LINEA_Y = 300 # Altura de la línea virtual en la pantalla
autos_contados = set() # Aquí guardaremos los IDs de los autos que ya cruzaron

print("Iniciando Sistema de Aforo... Presiona 'q' para salir.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # 3. MODO TRACKING Y FILTRO
    # persist=True: Le da memoria al modelo para recordar el ID del objeto en movimiento
    # classes=[2, 3, 5, 7]: Solo detecta Auto(2), Moto(3), Bus(5) y Camión(7)
    # verbose=False: Apaga el texto molesto de la terminal para ver nuestros propios prints
    resultados = model.track(frame, persist=True, classes=[2, 3, 5, 7], stream=True, verbose=False)

    # Dibujar la línea de aforo en la pantalla (Color rojo)
    cv2.line(frame, (0, LINEA_Y), (640, LINEA_Y), (0, 0, 255), 2)
    
    for r in resultados:
        # Dibujar las cajas y los IDs automáticamente
        frame = r.plot()
        
        # 4. LÓGICA DE CONTEO
        # Verificar si el modelo detectó objetos y les asignó un ID
        if r.boxes.id is not None:
            cajas = r.boxes.xyxy.cpu().numpy() # Coordenadas de las cajas [x1, y1, x2, y2]
            ids = r.boxes.id.cpu().numpy().astype(int) # IDs únicos
            
            for caja, id_obj in zip(cajas, ids):
                x1, y1, x2, y2 = caja
                # Calcular el centro vertical de la caja del vehículo
                centro_y = int((y1 + y2) / 2)
                
                # Si el centro del vehículo cruza nuestra línea virtual
                if centro_y > LINEA_Y - 15 and centro_y < LINEA_Y + 15:
                    if id_obj not in autos_contados:
                        autos_contados.add(id_obj)
                        print(f"Vehículo ID:{id_obj} registrado! Total aforo: {len(autos_contados)}")

    # 5. MOSTRAR MARCADOR EN PANTALLA (HUD)
    cv2.putText(frame, f"Aforo Total: {len(autos_contados)}", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    cv2.imshow("Sistema de Aforo Vehicular", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()