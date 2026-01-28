
import torch, yaml, os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
from models.cnn_vit import CNN_ViT_Attention
from models.cnn_swin import CNN_Swin_Attention
from utils.dataloader import get_loader

cfg = yaml.safe_load(open("config.yaml"))
os.makedirs(cfg['output_dir']+"/results", exist_ok=True)
os.makedirs(cfg['output_dir']+"/plots", exist_ok=True)

loader, classes = get_loader(cfg['dataset_path'], cfg['img_size'], cfg['batch_size'], shuffle=False)
device = "mps" if torch.backends.mps.is_available() else "cpu"

def evaluate(model, name):
    y_true, y_pred, y_prob = [], [], []
    model.to(device)
    model.eval()
    with torch.no_grad():
        for x,y in loader:
            x = x.to(device)
            out = model(x)
            prob = torch.softmax(out,1).cpu().numpy()
            y_prob.extend(prob)
            y_pred.extend(prob.argmax(1))
            y_true.extend(y.numpy())

    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob, multi_class="ovr")
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=classes)

    with open(cfg['output_dir']+f"/results/{name}_metrics.txt","w") as f:
        f.write(f"Accuracy: {acc}\nAUC: {auc}\n\n{report}")

    plt.imshow(cm, cmap="Blues")
    plt.title(name+" Confusion Matrix")
    plt.colorbar()
    plt.savefig(cfg['output_dir']+f"/plots/{name}_cm.png")
    plt.close()

    print(name, "Accuracy:", acc, "AUC:", auc)

vit = CNN_ViT_Attention(cfg['num_classes'])
vit.load_state_dict(torch.load(cfg['output_dir']+"/models/cnn_vit.pth", map_location=device))
evaluate(vit, "CNN_ViT")

swin = CNN_Swin_Attention(cfg['num_classes'])
swin.load_state_dict(torch.load(cfg['output_dir']+"/models/cnn_swin.pth", map_location=device))
evaluate(swin, "CNN_Swin")
