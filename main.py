import torch
from torch.utils.data import DataLoader
import torch.optim as optim
from tqdm import tqdm # Barra de progreso

# Importamos tus módulos locales
from dataset import TrafficDataset 
from model import SimpleCenterNet
from loss import CenterNetLoss

# --- CONFIGURACIÓN ---
# Ajusta estas rutas a tu proyecto
RUTA_IMAGENES = 'dataset/images/train' 
RUTA_LABELS = 'dataset/labels/train'   

BATCH_SIZE = 8       # Baja a 4 si te da error de memoria CUDA
LR = 1e-4            # Learning Rate (0.0001)
EPOCHS = 10          # Número de pasadas completas
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train():
    print(f"--- Iniciando Entrenamiento en: {DEVICE} ---")
    
    # 1. Cargar el Dataset
    try:
        train_ds = TrafficDataset(RUTA_IMAGENES, RUTA_LABELS)
        train_loader = DataLoader(
            train_ds, 
            batch_size=BATCH_SIZE, 
            shuffle=True,  # Importante mezclar para que aprenda bien
            num_workers=2
        )
        print(f"✅ Dataset cargado: {len(train_ds)} imágenes encontradas.")
    except Exception as e:
        print(f"❌ Error cargando datos: {e}")
        return

    # 2. Inicializar Modelo, Loss y Optimizador
    model = SimpleCenterNet().to(DEVICE)
    
    # Usamos la Loss Normal (la que NO pide máscara explícita)
    criterion = CenterNetLoss()
    
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # 3. Bucle de Entrenamiento
    for epoch in range(EPOCHS):
        model.train() # Poner modelo en modo entrenamiento
        running_loss = 0.0
        
        # Barra de progreso visual
        loop = tqdm(train_loader, desc=f"Época {epoch+1}/{EPOCHS}")
        
        for batch in loop:
            # A. Desempaquetar datos
            # El dataset devuelve 5 cosas: img, heatmap, indices, tamaños, mascara
            # NOTA: Recibimos 'mask' para que no de error, pero NO la usaremos.
            imgs, gt_hm, inds, gt_wh, mask = batch
            
            # B. Mover a la GPU
            imgs = imgs.to(DEVICE)
            gt_hm = gt_hm.to(DEVICE)
            inds = inds.to(DEVICE)
            gt_wh = gt_wh.to(DEVICE)
            # mask no hace falta moverla porque no se usa en esta versión simplificada
            
            # C. Forward Pass (Predicción)
            pred_hm, pred_wh = model(imgs)
            
            # D. Calcular Loss (Error)
            # Pasamos solo lo necesario. La loss confiará en que el relleno es 0.
            loss = criterion(pred_hm, pred_wh, gt_hm, gt_wh, inds)
            
            # E. Backward Pass (Aprendizaje)
            optimizer.zero_grad() # Limpiar gradientes viejos
            loss.backward()       # Calcular nuevos gradientes
            optimizer.step()      # Actualizar pesos
            
            # Actualizar barra
            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())
        
        # Resumen al final de la época
        avg_loss = running_loss / len(train_loader)
        print(f"🏁 Fin Época {epoch+1} - Loss Promedio: {avg_loss:.4f}")
        
        # Guardar el modelo entrenado
        torch.save(model.state_dict(), f"modelo_trafico_ep{epoch+1}.pth")

if __name__ == "__main__":
    train()