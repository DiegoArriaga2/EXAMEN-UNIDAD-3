import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

class RedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

def entrenar_cnn(epocas=3, indice_prueba=0):
    os.makedirs("modelos", exist_ok=True)
    os.makedirs("static", exist_ok=True)

    torch.manual_seed(42)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transformacion = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    entrenamiento = datasets.MNIST("datos/MNIST", train=True, download=True, transform=transformacion)
    prueba = datasets.MNIST("datos/MNIST", train=False, download=True, transform=transformacion)

    cargador_train = DataLoader(entrenamiento, batch_size=128, shuffle=True)
    cargador_test = DataLoader(prueba, batch_size=256, shuffle=False)

    modelo = RedCNN().to(dispositivo)
    perdida = nn.CrossEntropyLoss()
    optimizador = optim.Adam(modelo.parameters(), lr=0.001)

    for _ in range(epocas):
        modelo.train()
        for imagenes, etiquetas in cargador_train:
            imagenes, etiquetas = imagenes.to(dispositivo), etiquetas.to(dispositivo)
            optimizador.zero_grad()
            error = perdida(modelo(imagenes), etiquetas)
            error.backward()
            optimizador.step()

    # Evaluación
    modelo.eval()
    correctos, total = 0, 0
    with torch.no_grad():
        for imagenes, etiquetas in cargador_test:
            imagenes, etiquetas = imagenes.to(dispositivo), etiquetas.to(dispositivo)
            pred = modelo(imagenes).argmax(dim=1)
            correctos += (pred == etiquetas).sum().item()
            total += etiquetas.size(0)

    accuracy = round((correctos / total) * 100, 2)

    # Predicción individual de una imagen
    imagen, etiqueta_real = prueba[indice_prueba]
    with torch.no_grad():
        salida = modelo(imagen.unsqueeze(0).to(dispositivo))
        prediccion = salida.argmax(dim=1).item()

    plt.figure(figsize=(4, 4))
    plt.imshow(imagen.squeeze().numpy() * 0.3081 + 0.1307, cmap="gray")
    plt.title(f"Real: {etiqueta_real} | Predicho: {prediccion}")
    plt.axis("off")
    plt.savefig("static/prediccion_cnn.png")
    plt.close()

    torch.save(modelo.state_dict(), "modelos/cnn_logistica.pth")

    return {
        "dispositivo": str(dispositivo),
        "accuracy": accuracy,
        "real": int(etiqueta_real),
        "predicho": int(prediccion),
        "imagen": "prediccion_cnn.png"
    }