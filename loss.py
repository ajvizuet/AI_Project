import torch
import torch.nn as nn

class CenterNetLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.size_loss = nn.L1Loss() # Error Absoluto

    def forward(self, pred_hm, pred_wh, target_hm, target_wh, mask_indices):
        # 1. Focal Loss para el Heatmap
        loss_heatmap = self.modified_focal_loss(pred_hm, target_hm)
        
        # 2. L1 Loss para el Tamaño
        # Solo calculamos error donde realmente hay autos (mask_indices)
        pred_size_filtered = self.gather_feat(pred_wh, mask_indices)
        
        # (Opcional) Filtrar targets vacíos si mask_indices tiene relleno, 
        # pero PyTorch maneja bien si las dimensiones coinciden.
        
        loss_size = self.size_loss(pred_size_filtered, target_wh)
        
        # Suma ponderada: El heatmap es prioritario, el tamaño es secundario (0.1)
        return loss_heatmap + (0.1 * loss_size)

    def modified_focal_loss(self, pred, target):
        # Asegurar dimensiones (Batch, 1, 128, 128)
        if target.dim() == 3: target = target.unsqueeze(1)
        
        # Evitar log(0) (max pred = 1e-6, min pred = 1 - 1e-6)
        pred = torch.clamp(pred, 1e-6, 1 - 1e-6)
        
        # Definir Positivos (Centro) y Negativos (Resto)
        pos_inds = target.eq(1).float()
        neg_inds = target.lt(1).float()
        
        # Pesos de tolerancia gaussiana
        neg_weights = torch.pow(1 - target, 4)

        loss = 0
        # Castigo en centros
        pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
        # Castigo en fondo (suavizado por neg_weights)
        neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds

        num_pos = pos_inds.float().sum()
        if num_pos == 0:
            loss = -neg_loss.sum()
        else:
            loss = -(pos_loss.sum() + neg_loss.sum()) / num_pos
        return loss

    def gather_feat(self, feat, ind):
        """Extrae vectores específicos del tensor usando índices planos"""
        dim = feat.size(2)
        feat = feat.permute(0, 2, 3, 1).contiguous()
        feat = feat.view(feat.size(0), -1, feat.size(3))
        ind = ind.unsqueeze(2).expand(ind.size(0), ind.size(1), feat.size(2))
        feat = feat.gather(1, ind)
        return feat