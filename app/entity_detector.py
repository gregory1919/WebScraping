from transformers import pipeline
import torch
import os

class MerchandiseIdentifier:
    def __init__(self):
        model_path = os.path.join("item_model", "trained", "version-375")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.analyzer = pipeline(
            "ner",
            model=model_path,
            tokenizer=model_path,
            aggregation_strategy="optimal",
            device=0 if torch.cuda.is_available() else -1
        )

    def detect_products(self, text_content: str):
        extracted_data = self.analyzer(text_content)
        return [item["word"] for item in extracted_data
               if item.get("entity_group") == "ITEM"]

def identify_merchandise(text_content: str):
    detector = MerchandiseIdentifier()
    return detector.detect_products(text_content)