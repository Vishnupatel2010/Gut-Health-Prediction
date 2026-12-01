import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedMultiTaskLoss(nn.Module):
    """
    Computes masked multi-task loss across Bowel Movement Quality, IBS, and IBD:
    - Head 1: Weighted Cross-Entropy (3 classes) masked by mask_bmq
    - Head 2: Weighted Binary Cross-Entropy with Logits masked by mask_ibs
    - Head 3: Binary Cross-Entropy with Logits masked by mask_ibd
    """
    def __init__(self, bmq_class_weights=None, ibs_pos_weight=None,
                 task_weights={'bmq': 1.0, 'ibs': 1.0, 'ibd': 0.5}):
        super().__init__()
        
        # Bowel movement quality weights
        if bmq_class_weights is not None:
            weight_tensor = torch.tensor(bmq_class_weights, dtype=torch.float32)
            self.ce_loss = nn.CrossEntropyLoss(weight=weight_tensor, reduction='none')
        else:
            self.ce_loss = nn.CrossEntropyLoss(reduction='none')

        # IBS positive weight
        if ibs_pos_weight is not None:
            pos_weight = torch.tensor(ibs_pos_weight, dtype=torch.float32)
            self.bce_ibs = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')
        else:
            self.bce_ibs = nn.BCEWithLogitsLoss(reduction='none')

        # IBD loss
        self.bce_ibd = nn.BCEWithLogitsLoss(reduction='none')

        self.w_bmq = task_weights.get('bmq', 1.0)
        self.w_ibs = task_weights.get('ibs', 1.0)
        self.w_ibd = task_weights.get('ibd', 0.5)

    def forward(self, outputs, targets):
        """
        outputs: dict with logits_bmq, logits_ibs, logits_ibd
        targets: dict with y_bmq, mask_bmq, y_ibs, mask_ibs, y_ibd, mask_ibd
        """
        # Head 1: Bowel Movement Quality
        loss_bmq_raw = self.ce_loss(outputs['logits_bmq'], targets['y_bmq'])
        mask_bmq = targets['mask_bmq']
        loss_bmq = (loss_bmq_raw * mask_bmq).sum() / torch.clamp(mask_bmq.sum(), min=1.0)

        # Head 2: IBS
        loss_ibs_raw = self.bce_ibs(outputs['logits_ibs'], targets['y_ibs'])
        mask_ibs = targets['mask_ibs']
        loss_ibs = (loss_ibs_raw * mask_ibs).sum() / torch.clamp(mask_ibs.sum(), min=1.0)

        # Head 3: IBD
        loss_ibd_raw = self.bce_ibd(outputs['logits_ibd'], targets['y_ibd'])
        mask_ibd = targets['mask_ibd']
        loss_ibd = (loss_ibd_raw * mask_ibd).sum() / torch.clamp(mask_ibd.sum(), min=1.0)

        # Total multi-task loss
        total_loss = (self.w_bmq * loss_bmq) + (self.w_ibs * loss_ibs) + (self.w_ibd * loss_ibd)

        return total_loss, {
            'loss_total': total_loss.item(),
            'loss_bmq': loss_bmq.item(),
            'loss_ibs': loss_ibs.item(),
            'loss_ibd': loss_ibd.item()
        }
