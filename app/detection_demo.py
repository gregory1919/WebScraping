from transformers import BertTokenizerFast, BertForTokenClassification, pipeline
import torch

class ProductRecognitionDemo:
    def __init__(self):
        self.model_directory = "product_recognition/model/version-500"
        self.compute_device = self._setup_device()
        self.tokenizer, self.model = self._load_components()
        self.pipeline = self._create_analysis_pipeline()

    def _setup_device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_components(self):
        tokenizer = BertTokenizerFast.from_pretrained(self.model_directory)
        model = BertForTokenClassification.from_pretrained(self.model_directory)
        return tokenizer, model.to(self.compute_device)

    def _create_analysis_pipeline(self):
        return pipeline(
            "ner",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy="optimized",
            device=0 if torch.cuda.is_available() else -1
        )

    def demonstrate(self, sample_text):
        analysis_results = self.pipeline(sample_text)
        print("\nDetection Output:")
        for result in analysis_results:
            print(f"- {result['word']} ({result['entity_group']})")


if __name__ == "__main__":
    demo_text = "Pluto Bed & Mattress Package - Grey Queen"
    demo = ProductRecognitionDemo()
    demo.demonstrate(demo_text)