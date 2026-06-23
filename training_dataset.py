import torch
from torch.utils.data import Dataset


class TrainingDataset(Dataset):
    def __init__(self, data_path):
        """
        Loads preprocessed training records.

        Expected record shape:
        {
            "paper_id": str,
            "title_abs_embedding": list[float],
            "authors": [
                {
                    "author_id": str,
                    "avg_history_embedding": list[float],
                    "past_paper_count": int,
                    "credit_roles_one_hot": list[float]
                }
            ]
        }
        """
        print(f"Loading data from {data_path}...")
        self.data = torch.load(data_path)
        print(f"Successfully loaded {len(self.data)} records.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]

        title_abs_tensor = torch.tensor(
            entry["title_abs_embedding"],
            dtype=torch.float32,
        )

        author_ids = [author["author_id"] for author in entry["authors"]]

        author_history_embeddings = torch.tensor(
            [author["avg_history_embedding"] for author in entry["authors"]],
            dtype=torch.float32,
        )

        author_past_paper_counts = torch.tensor(
            [author["past_paper_count"] for author in entry["authors"]],
            dtype=torch.float32,
        )

        author_credit_roles = torch.tensor(
            [author["credit_roles_one_hot"] for author in entry["authors"]],
            dtype=torch.float32,
        )

        features = {
            "paper_id": entry["paper_id"],
            "title_abs": title_abs_tensor,
            "authors": {
                "author_ids": author_ids,
                "history_embeddings": author_history_embeddings,
                "past_paper_counts": author_past_paper_counts,
            },
        }

        """
        Would look somewhat like this:

        labels = {
            "paper_id": "paper1",
            "authors": {
                "credit_roles": torch.tensor([
                    [1, 0, 1, 0],  # author1: conceptualization + writing_original_draft
                    [0, 1, 0, 1],  # author2: methodology + supervision
                ], dtype=torch.float32),
            },
        }
        
        """
        labels = {
            "paper_id": entry["paper_id"],
            "authors": {
                "credit_roles": author_credit_roles,
            },
        }

        return features, labels