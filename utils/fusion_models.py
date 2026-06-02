import torch.nn as nn


class SimpleMLP(nn.Module):
    """Fusion MLP for concatenated cranium and teeth features."""
    def __init__(self, input_dim=5120, num_classes=51, hidden_dim=2560, dropout=0.8):
        super(SimpleMLP, self).__init__()
        self.flat = nn.Flatten(start_dim=1)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc3 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.flat(x)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.dropout(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x