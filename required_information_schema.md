## Required information for preprocessing schema

Schema of required information is as follows:

```json
{
  "paper_id": "https://openalex.org/W...",
  "title": "...",
  "abstract_inverted_index": {},
  "authors": [
    {
      "author_id": "https://openalex.org/A...",
      "credit_roles": ["conceptualization", "methodology"],
      "authorship_history": [
        {
          "work_id": "https://openalex.org/W...",
          "title": "...",
          "abstract_inverted_index": {}
        }
      ]
    }
  ]
}
```

**NOTE**: need to think about dates (maybe dates should be included, as otherwise authorship is not indicated best)

