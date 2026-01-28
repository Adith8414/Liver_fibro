
import torch, yaml, os
from models.cnn_swin import CNN_Swin_Attention
from utils.dataloader import get_loader

cfg = yaml.safe_load(open("config.yaml"))
os.makedirs(cfg['output_dir']+"/models", exist_ok=True)
os.makedirs(cfg['output_dir']+"/logs", exist_ok=True)

loader,_ = get_loader(cfg['dataset_path'], cfg['img_size'], cfg['batch_size'])
model = CNN_Swin_Attention(cfg['num_classes'])

device = "mps" if torch.backends.mps.is_available() else "cpu"
model.to(device)

opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
loss_fn = torch.nn.CrossEntropyLoss()

log = open(cfg['output_dir']+"/logs/train_swin.log","w")

for e in range(cfg['epochs']):
    total = 0
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        total += loss.item()
    log.write(f"Epoch {e+1}, Loss {total/len(loader)}\n")
    print("Swin Epoch", e+1, "Loss", total/len(loader))

torch.save(model.state_dict(), cfg['output_dir']+"/models/cnn_swin.pth")
log.close()
