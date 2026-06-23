"""
NOTE: REWRITE TO UNDERSTAND. THIS IS JUST A TOY MODEL WRITTEN BY AI to make sure the dataloader is working.
"""

import torch
from torch import nn

from training_dataloader import train_loader


class CreditRoleModel(nn.Module):
    def __init__(self, title_abs_dim, author_history_dim, num_credit_roles):
        super().__init__()

        input_dim = title_abs_dim + author_history_dim + 1

        self.network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_credit_roles),
        )

    def forward(self, title_abs, author_history_embeddings, past_paper_counts):
        batch_size, num_authors, _ = author_history_embeddings.shape

        title_abs_per_author = title_abs.unsqueeze(1).expand(
            batch_size,
            num_authors,
            title_abs.shape[-1],
        )

        past_paper_counts = past_paper_counts.unsqueeze(-1)

        model_input = torch.cat(
            [
                title_abs_per_author,
                author_history_embeddings,
                past_paper_counts,
            ],
            dim=-1,
        )

        return self.network(model_input)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

first_features, first_labels = next(iter(train_loader))

title_abs_dim = first_features["title_abs"].shape[-1]
author_history_dim = first_features["authors"]["history_embeddings"].shape[-1]
num_credit_roles = first_labels["authors"]["credit_roles"].shape[-1]

model = CreditRoleModel(
    title_abs_dim=title_abs_dim,
    author_history_dim=author_history_dim,
    num_credit_roles=num_credit_roles,
).to(device)

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

num_epochs = 20

for epoch in range(num_epochs):
    model.train()
    total_loss = 0.0

    for features, labels in train_loader:
        title_abs = features["title_abs"].to(device)
        author_history_embeddings = features["authors"]["history_embeddings"].to(device)
        past_paper_counts = features["authors"]["past_paper_counts"].to(device)
        target_credit_roles = labels["authors"]["credit_roles"].to(device)

        predicted_logits = model(
            title_abs=title_abs,
            author_history_embeddings=author_history_embeddings,
            past_paper_counts=past_paper_counts,
        )

        loss = loss_fn(predicted_logits, target_credit_roles)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1}/{num_epochs}, loss: {average_loss:.4f}")


model.eval()

with torch.no_grad():
    features, labels = next(iter(train_loader))

    predicted_logits = model(
        title_abs=features["title_abs"].to(device),
        author_history_embeddings=features["authors"]["history_embeddings"].to(device),
        past_paper_counts=features["authors"]["past_paper_counts"].to(device),
    )

    predicted_probabilities = torch.sigmoid(predicted_logits)

    print("Predicted role probabilities:")
    print(predicted_probabilities.cpu())