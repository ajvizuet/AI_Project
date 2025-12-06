import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import os
import glob

class TrafficDataset(Dataset):
    def __init__(self, img_dir, label_dir, input_size=512, down_ratio=4):
        """
        img_dir: Ruta carpeta imágenes
        label_dir: Ruta carpeta labels (.txt)
        input_size: Tamaño de la imagen para la red (512x512)
        down_ratio: Cuánto reduce la red (512 / 4 = 128 salida)
        """
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.input_size = input_size
        self.down_ratio = down_ratio
        self.output_size = input_size // down_ratio  # 128
        
        # Listar imágenes (asumiendo .jpg)
        self.img_files = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        # 1. Rutas
        img_path = self.img_files[idx]
        
        # Manejo de errores si la imagen no carga
        try:
            image = Image.open(img_path).convert("RGB")
        except:
            return self.__getitem__((idx + 1) % len(self))
            
        file_name = os.path.basename(img_path).replace('.jpg', '.txt')
        label_path = os.path.join(self.label_dir, file_name)

        # 2. Preprocesar Imagen
        image = image.resize((self.input_size, self.input_size))
        # Convertir a Tensor (C, H, W) y normalizar (0-1)
        img_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

        # 3. Preparar Targets (Objetivos)
        # Heatmap 2D (128, 128) -> Luego le añadiremos la dimensión extra
        heatmap = np.zeros((self.output_size, self.output_size), dtype=np.float32)
        
        # Contenedores
        max_objs = 100 
        ind = np.zeros((max_objs), dtype=np.int64)      # Índices planos
        wh = np.zeros((max_objs, 2), dtype=np.float32)  # Ancho/Alto real
        mask = np.zeros((max_objs), dtype=np.uint8)     # Máscara

        # 4. Leer Etiquetas
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
                count = 0
                for line in lines:
                    if count >= max_objs: break
                    parts = line.strip().split()
                    
                    # Convertir coordenadas normalizadas a tamaño Heatmap (128)
                    cx = float(parts[1]) * self.output_size
                    cy = float(parts[2]) * self.output_size
                    w  = float(parts[3]) * self.output_size
                    h  = float(parts[4]) * self.output_size
                    
                    # --- CORRECCIÓN CRÍTICA: CLIP ---
                    # Asegurar que las coordenadas enteras estén dentro de [0, 127]
                    ct_x = int(cx)
                    ct_y = int(cy)
                    ct_x = np.clip(ct_x, 0, self.output_size - 1)
                    ct_y = np.clip(ct_y, 0, self.output_size - 1)
                    
                    # Dibujar mancha en el heatmap
                    radius = max(0, int(max(w, h)/2))
                    self.draw_gaussian(heatmap, (ct_x, ct_y), radius)
                    
                    # Guardar índice plano usando las coordenadas SEGURAS (ct_x, ct_y)
                    ind[count] = ct_y * self.output_size + ct_x
                    wh[count] = [w, h]
                    mask[count] = 1
                    count += 1
        
        # Convertir heatmap a Tensor y añadir dimensión de canal: (128, 128) -> (1, 128, 128)
        heatmap_tensor = torch.from_numpy(heatmap).unsqueeze(0)

        return img_tensor, heatmap_tensor, torch.from_numpy(ind), torch.from_numpy(wh), torch.from_numpy(mask)

    def draw_gaussian(self, heatmap, center, radius, k=1):
        diameter = 2 * radius + 1
        gaussian = self.gaussian2D((diameter, diameter), sigma=diameter / 6)
        x, y = center
        height, width = heatmap.shape[0:2]
        
        # Limitar para no salirnos de los bordes
        left, right = min(x, radius), min(width - x, radius + 1)
        top, bottom = min(y, radius), min(height - y, radius + 1)

        masked_heatmap  = heatmap[y - top:y + bottom, x - left:x + right]
        masked_gaussian = gaussian[radius - top:radius + bottom, radius - left:radius + right]
        
        if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
            np.maximum(masked_heatmap, masked_gaussian * k, out=masked_heatmap)
        return heatmap

    def gaussian2D(self, shape, sigma=1):
        m, n = [(ss - 1.) / 2. for ss in shape]
        y, x = np.ogrid[-m:m+1,-n:n+1]
        h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
        h[h < np.finfo(h.dtype).eps * h.max()] = 0
        return h