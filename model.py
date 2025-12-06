import torch
import torch.nn as nn

class SimpleCenterNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        # --- BLOQUE 1: Reducción Inicial (512 -> 256) ---
        # Usamos Kernel 7 para captar contexto global rápido
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            # MaxPool con stride 1 limpia el ruido sin reducir tamaño extra aquí
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        )
        
        # --- BLOQUE 2: Compresión (256 -> 128) ---
        # Aquí llegamos al tamaño final de salida (Output Stride = 4)
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        
        # --- BLOQUE 3: Razonamiento (128 -> 128) ---
        # Aumentamos canales a 256 para entender formas complejas.
        # Ya no reducimos el tamaño espacial (stride=1).
        self.layer3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )

        # --- HEADS (Salidas) ---
        
        # Head 1: Heatmap (Probabilidad de Centro)
        # Termina en Sigmoid para dar valores entre 0 y 1
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid() 
        )

        # Head 2: Size (Ancho y Alto)
        # Sin activación final, porque los píxeles pueden ser cualquier número (20, 50, 100...)
        self.size_head = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 2, kernel_size=1) 
        )

    def forward(self, x):
        # Pasar por la columna vertebral
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        # Ramificar a los cabezales
        hm = self.heatmap_head(x)
        wh = self.size_head(x)
        
        return hm, wh