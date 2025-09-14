import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from PIL import Image
import numpy as np, os, argparse, random

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(32*8*8,64), nn.ReLU(), nn.Linear(64,2))

    def forward(self, x):
        return self.fc(self.conv(x))

def generate_synthetic_dataset(path, n=200):
    os.makedirs(path, exist_ok=True)
    for i in range(n):
        arr = (np.random.rand(64,64,3)*255).astype('uint8')
        img = Image.fromarray(arr)
        label = 'fake' if random.random()<0.5 else 'real'
        sub = os.path.join(path, label)
        os.makedirs(sub, exist_ok=True)
        img.save(os.path.join(sub, f'{label}_{i}.jpg'))

def load_dataset(path, transform):
    X, y = [], []
    for lbl, v in enumerate(['real','fake']):
        folder = os.path.join(path, v)
        if not os.path.exists(folder): continue
        for f in os.listdir(folder):
            img = Image.open(os.path.join(folder,f)).convert('RGB')
            X.append(transform(img))
            y.append(lbl)
    if not X:
        return None, None
    X = torch.stack(X)
    y = torch.tensor(y)
    return X, y

def train_loop(args):
    data_dir = args.data_dir
    if not os.path.exists(data_dir) or not os.listdir(data_dir):
        print('No data found, generating synthetic data...')
        generate_synthetic_dataset(data_dir, n=200)
    transform = transforms.Compose([transforms.Resize((32,32)), transforms.ToTensor()])
    X,y = load_dataset(data_dir, transform)
    if X is None:
        print('No images found. Exiting.')
        return
    model = TinyCNN()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(X.size(0))
        losses = []
        for i in range(0, X.size(0), args.batch_size):
            idx = perm[i:i+args.batch_size]
            xb, yb = X[idx].to(device), y[idx].to(device)
            opt.zero_grad()
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f'Epoch {epoch+1}/{args.epochs} - loss {sum(losses)/len(losses):.4f}')
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), os.path.join('models','baseline_tiny.pth'))
    print('Model saved to models/baseline_tiny.pth')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data/sample_images', help='data directory')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()
    train_loop(args)
