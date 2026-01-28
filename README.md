
# Comparative Study: CNN+ViT vs CNN+Swin for Liver Fibrosis Classification

## Models
1. CNN (EfficientNet-B0) + Vision Transformer + Attention
2. CNN (EfficientNet-B0) + Swin Transformer + Attention

## Outputs Saved
- outputs/models/: trained weights
- outputs/results/: accuracy, AUC, sensitivity, specificity
- outputs/plots/: confusion matrices
- outputs/logs/: training logs
- outputs/gradcam/: explainability readiness

## Run Order
1. python3 train_vit.py
2. python3 train_swin.py
3. python3 evaluate.py
