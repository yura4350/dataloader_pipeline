import torch


toy_data = [
    {
        "paper_id": "paper1",
        "title_abs_embedding": [0.10, 0.20, 0.30, 0.40],
        "authors": [
            {
                "author_id": "author1",
                "avg_history_embedding": [0.11, 0.12, 0.13, 0.14],
                "past_paper_count": 5,
                "credit_roles_one_hot": [1, 0, 1, 0],
            },
            {
                "author_id": "author2",
                "avg_history_embedding": [0.21, 0.22, 0.23, 0.24],
                "past_paper_count": 2,
                "credit_roles_one_hot": [0, 1, 0, 1],
            },
        ],
    },
    {
        "paper_id": "paper2",
        "title_abs_embedding": [0.50, 0.60, 0.70, 0.80],
        "authors": [
            {
                "author_id": "author3",
                "avg_history_embedding": [0.31, 0.32, 0.33, 0.34],
                "past_paper_count": 8,
                "credit_roles_one_hot": [1, 1, 0, 0],
            },
            {
                "author_id": "author4",
                "avg_history_embedding": [0.41, 0.42, 0.43, 0.44],
                "past_paper_count": 1,
                "credit_roles_one_hot": [0, 0, 1, 1],
            },
        ],
    },
]

torch.save(toy_data, "preprocessed_training_data.pt")

print("Saved toy dataset to preprocessed_training_data.pt")