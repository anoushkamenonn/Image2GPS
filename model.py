import torch
import torch.nn as nn
import torchvision.models as models
from typing import Any, Iterable, List
import numpy as np

# --- 1. The Backbone Class ---
class CustomConvNeXt(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        # Load backbone
        self.backbone = models.convnext_tiny(weights=None) 
        
        n_inputs = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(n_inputs, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

    def get_features(self, x):
        # Extract features for k-NN
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        x = self.backbone.classifier[0](x) # LayerNorm
        x = self.backbone.classifier[1](x) # Flatten
        return x

# --- 2. The Wrapper Class ---
class Model(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        
        self.model = CustomConvNeXt(num_classes=2)
        
        # --- KEY FIX IS HERE ---
        # We must initialize these with the EXACT shape from your check_keys.py output
        # so the evaluator script doesn't filter them out.
        # Shape: (740, 768) for features, (740, 2) for coords
        self.register_buffer("bank_feats", torch.zeros(740, 768))
        self.register_buffer("bank_coords", torch.zeros(740, 2))
        
        self.register_buffer("lat_mean", torch.tensor(0.0))
        self.register_buffer("lat_std", torch.tensor(1.0))
        self.register_buffer("lon_mean", torch.tensor(0.0))
        self.register_buffer("lon_std", torch.tensor(1.0))

    def eval(self) -> None:
        self.model.eval()

    def load_state_dict(self, state_dict, strict=True):
        # Because we fixed the shapes in __init__, standard loading should work now.
        # But we keep this robust just in case.
        
        # 1. Load buffers manually if needed
        if "bank_feats" in state_dict:
            self.bank_feats = state_dict["bank_feats"]
        if "bank_coords" in state_dict:
            self.bank_coords = state_dict["bank_coords"]
            
        # Load normalization stats
        if "lat_mean" in state_dict: self.lat_mean = state_dict["lat_mean"]
        if "lat_std" in state_dict: self.lat_std = state_dict["lat_std"]
        if "lon_mean" in state_dict: self.lon_mean = state_dict["lon_mean"]
        if "lon_std" in state_dict: self.lon_std = state_dict["lon_std"]

        # 2. Load model weights (and return the result to satisfy the evaluator)
        return self.model.load_state_dict(state_dict, strict=False)

    def predict(self, batch: Iterable[Any]) -> List[Any]:
        device = next(self.model.parameters()).device
        
        # Convert list of images to a single batch tensor
        input_tensor = torch.stack(list(batch)).to(device)
        
        # Safety Check
        if self.bank_feats.sum() == 0 and self.bank_feats.shape[0] > 0:
             print("Warning: bank_feats is all zeros. Model.pt might not have loaded correctly.")

        k = 15 

        with torch.no_grad():
            test_feats = self.model.get_features(input_tensor)
            test_feats = torch.nn.functional.normalize(test_feats, p=2, dim=1)
            
            sim_matrix = torch.mm(test_feats, self.bank_feats.t())
            
            _, topk_indices = torch.topk(sim_matrix, k=k, dim=1)
            neighbor_coords = self.bank_coords[topk_indices]
            
            pred_norm = torch.mean(neighbor_coords, dim=1)
            
            lat_pred = pred_norm[:, 0] * self.lat_std + self.lat_mean
            lon_pred = pred_norm[:, 1] * self.lon_std + self.lon_mean
            
            final_preds = torch.stack([lat_pred, lon_pred], dim=1)

        return final_preds.cpu().tolist()

def get_model() -> Model:
    return Model()