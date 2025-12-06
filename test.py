import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from model import SimpleCenterNet

# --- CONFIGURACIÓN ---
# El archivo .pth que generó tu entrenamiento (usa el de la última época)
MODEL_PATH = 'modelo_trafico_ep10.pth' 

# La foto que quieres probar (pon una que la red no haya visto)
IMAGE_PATH = 'test_image.jpg'          

# Confianza mínima (0.3 = 30%). Si ves basura, súbelo a 0.5. Si no ves nada, bájalo a 0.1.
THRESHOLD = 0.3                        

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def preprocess_image(img_path):
    """Carga, redimensiona a 512x512 y normaliza la imagen."""
    # 1. Cargar imagen
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"No se encontró la imagen en: {img_path}")
    
    # 2. Redimensionar a 512x512 (lo que espera la red)
    img_resized = cv2.resize(img, (512, 512)) 
    
    # 3. Normalizar (0-1) y convertir a Tensor (C, H, W)
    img_float = img_resized.astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_float).permute(2, 0, 1) 
    
    # 4. Añadir dimensión de Batch: (1, 3, 512, 512)
    img_tensor = img_tensor.unsqueeze(0) 
    
    return img_resized, img_tensor

def decode_prediction(pred_hm, pred_wh, threshold=0.3):
    """Convierte los mapas de calor y tamaño en coordenadas de rectángulos."""
    
    # 1. Sacar datos de la GPU y quitar dimensión de batch
    # Heatmap: (128, 128)
    hm = pred_hm.squeeze().detach().cpu().numpy()
    # Sizes: (2, 128, 128) -> Canal 0: Ancho, Canal 1: Alto
    wh = pred_wh.squeeze().detach().cpu().numpy()
    
    # 2. Buscar picos: Donde la probabilidad sea mayor al umbral
    y_inds, x_inds = np.where(hm >= threshold)
    
    detections = []
    
    # 3. Iterar sobre cada detección encontrada
    for i in range(len(x_inds)):
        x_feat = x_inds[i]
        y_feat = y_inds[i]
        score = hm[y_feat, x_feat]
        
        # Recuperar ancho y alto predichos en ese punto exacto
        w_pred = wh[0, y_feat, x_feat]
        h_pred = wh[1, y_feat, x_feat]
        
        # 4. Escalar de vuelta a 512x512
        # La red predice en 128x128, así que multiplicamos por 4
        factor = 4 
        cx = x_feat * factor
        cy = y_feat * factor
        w = w_pred * factor
        h = h_pred * factor
        
        # 5. Convertir Centro a Esquinas (para dibujar)
        x1 = int(cx - w/2)
        y1 = int(cy - h/2)
        x2 = int(cx + w/2)
        y2 = int(cy + h/2)
        
        detections.append([x1, y1, x2, y2, score])
        
    return detections

def main():
    print(f"--- Probando Modelo: {MODEL_PATH} ---")
    
    # 1. Cargar Arquitectura y Pesos
    try:
        model = SimpleCenterNet().to(DEVICE)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval() # IMPORTANTE: Modo evaluación (apaga Dropout/BatchNorm)
        print("Modelo cargado correctamente.")
    except Exception as e:
        print(f"Error cargando modelo: {e}")
        return

    # 2. Preparar Imagen
    try:
        original_img, img_tensor = preprocess_image(IMAGE_PATH)
    except Exception as e:
        print(e)
        return

    # 3. Inferencia (Pasada por la red)
    with torch.no_grad(): # No calculamos gradientes (ahorra RAM)
        img_tensor = img_tensor.to(DEVICE)
        pred_hm, pred_wh = model(img_tensor)
        
        # Truco opcional: MaxPool para limpiar picos vecinos (Non-Maximum Suppression simple)
        pred_hm = torch.nn.functional.max_pool2d(pred_hm, kernel_size=3, stride=1, padding=1)

    # 4. Decodificar resultados
    detections = decode_prediction(pred_hm, pred_wh, THRESHOLD)
    print(f"Autos detectados: {len(detections)}")

    # 5. Dibujar en la imagen
    for (x1, y1, x2, y2, score) in detections:
        # Rectángulo Verde
        cv2.rectangle(original_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Etiqueta con la confianza (ej: 0.85)
        label = f"{score:.2f}"
        cv2.putText(original_img, label, (x1, y1-5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # 6. Mostrar con Matplotlib
    # Convertir BGR (OpenCV) a RGB (Matplotlib) para que los colores se vean bien
    img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    
    plt.figure(figsize=(10, 10))
    plt.imshow(img_rgb)
    plt.axis('off') # Quitar ejes
    plt.title(f'Predicciones (Umbral: {THRESHOLD})')
    plt.show()

if __name__ == "__main__":
    main()