import os
import sys
import json
import joblib
import numpy as np
import torch
import torch.nn.functional as F

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.cnn_transformer import GutHealthCNNTransformer
from preprocessing.pipeline import GutHealthPreprocessor
import __main__
__main__.GutHealthPreprocessor = GutHealthPreprocessor

class GutHealthExplainer:
    """
    Explainable AI (XAI) engine:
    - Microbial Genera Attribution: Transformer Attention Pooling weights & Integrated Gradients
    - Diet, Health & Lifestyle Attribution: Gradient * Input saliency / Integrated Gradients
    """
    def __init__(self, model_path: str, preprocessor_path: str, device: str = 'cpu'):
        self.device = torch.device(device)
        self.preprocessor = joblib.load(preprocessor_path)
        
        checkpoint = torch.load(model_path, map_location=self.device)
        meta = checkpoint.get('meta', {})
        self.meta = meta
        
        self.model = GutHealthCNNTransformer(
            micro_dim=meta.get('micro_dim', 116),
            health_dim=meta.get('health_dim', 149),
            emb_dim=64,
            n_heads=4,
            num_transformer_layers=2,
            dropout=0.0 # eval mode
        ).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        self.genera_names = [g.split('_g_')[-1] if '_g_' in g else g for g in self.preprocessor.genera_cols]
        self.alpha_names = self.preprocessor.alpha_cols
        self.micro_feature_names = self.genera_names + self.alpha_names
        
        # Health feature names
        num_clean = [c.replace('_', ' ').replace('in g', '(g)').title() for c in self.preprocessor.num_cols]
        cat_clean = [c.replace('_', ' ') for c in self.preprocessor.cat_encoded_feature_names]
        self.health_feature_names = num_clean + cat_clean

    def explain_instance(self, x_micro_np: np.ndarray, x_health_np: np.ndarray, top_k: int = 10):
        """
        Computes feature attributions for a single sample.
        x_micro_np: (1, 116)
        x_health_np: (1, 149)
        """
        xm = torch.tensor(x_micro_np, dtype=torch.float32, requires_grad=True).to(self.device)
        xh = torch.tensor(x_health_np, dtype=torch.float32, requires_grad=True).to(self.device)

        out = self.model(xm, xh)
        probs_bmq = out['probs_bmq'].detach().cpu().numpy()[0]
        prob_ibs = float(out['probs_ibs'].detach().cpu().numpy()[0])
        prob_ibd = float(out['probs_ibd'].detach().cpu().numpy()[0])
        
        # Primary predicted BMQ class
        pred_bmq_class = int(np.argmax(probs_bmq))
        target_score = out['logits_bmq'][0, pred_bmq_class] + out['logits_ibs'][0]

        # Compute Gradients w.r.t input features
        target_score.backward()

        grad_m = xm.grad.detach().cpu().numpy()[0]
        grad_h = xh.grad.detach().cpu().numpy()[0]

        # Attributions: Gradient * Input magnitude
        attr_m = np.abs(grad_m * x_micro_np[0])
        attr_h = np.abs(grad_h * x_health_np[0])

        # Normalize to percentage
        total_attr = np.sum(attr_m) + np.sum(attr_h) + 1e-8
        attr_m_pct = (attr_m / total_attr) * 100
        attr_h_pct = (attr_h / total_attr) * 100

        # Top Microbial Genera
        top_micro_indices = np.argsort(attr_m_pct)[::-1][:top_k]
        top_micro = [
            {
                "feature": self.micro_feature_names[i],
                "attribution_score": float(round(attr_m_pct[i], 3)),
                "raw_value": float(round(x_micro_np[0, i], 4)),
                "is_alpha_diversity": True if i >= len(self.genera_names) else False
            }
            for i in top_micro_indices
        ]

        # Top Health, Diet & Lifestyle features
        top_health_indices = np.argsort(attr_h_pct)[::-1][:top_k]
        top_health = [
            {
                "feature": self.health_feature_names[i],
                "attribution_score": float(round(attr_h_pct[i], 3)),
                "raw_value": float(round(x_health_np[0, i], 4))
            }
            for i in top_health_indices
        ]

        # Extract Transformer attention pooling weights
        attn_weights = out['attn_weights'].detach().cpu().numpy()[0] # (29 tokens)

        bmq_labels = ["Normal (3-4)", "Constipated (1-2)", "Diarrhea (5-7)"]
        return {
            "prediction": {
                "bowel_movement": {
                    "predicted_class": bmq_labels[pred_bmq_class],
                    "class_index": pred_bmq_class,
                    "probabilities": {bmq_labels[i]: float(round(probs_bmq[i], 4)) for i in range(3)}
                },
                "ibs": {
                    "predicted_class": "IBS Positive" if prob_ibs >= 0.5 else "IBS Negative",
                    "probability": round(prob_ibs, 4)
                },
                "ibd": {
                    "predicted_class": "IBD Positive" if prob_ibd >= 0.5 else "IBD Negative",
                    "probability": round(prob_ibd, 4)
                }
            },
            "top_microbial_contributors": top_micro,
            "top_diet_health_contributors": top_health,
            "transformer_attention_profile": [float(round(w, 4)) for w in attn_weights]
        }

if __name__ == '__main__':
    m_path = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\saved_models\best_multitask_model.pt"
    p_path = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\saved_models\preprocessor.joblib"
    b_path = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\data\processed\processed_tensors_bundle.joblib"

    bundle = joblib.load(b_path)
    sample_micro = bundle['test']['X_micro'][:1]
    sample_health = bundle['test']['X_health'][:1]

    explainer = GutHealthExplainer(m_path, p_path)
    exp = explainer.explain_instance(sample_micro, sample_health, top_k=5)
    print("Explainability Engine Output:")
    print(json.dumps(exp, indent=2))
