from transformers import (
    BertTokenizerFast,
    BertForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification
)
from datasets import Dataset
import pandas as pd
import torch


class FurnitureModelTrainer:
    def __init__(self):
        self.entity_tags = ["O", "B-FURNITURE", "I-FURNITURE"]
        self.tag_to_id = {tag: idx for idx, tag in enumerate(self.entity_tags)}
        self.id_to_tag = {idx: tag for tag, idx in self.tag_to_id.items()}

        self.base_model = "furniture_ai/base_models/bert-english-uncased"
        self.output_model = "furniture_ai/trained_models/furniture_ner"
        self.training_data = "furniture_ai/labeled_data/training_set.csv"

    def prepare_datasets(self):
        def process_example(example):
            words = example["text_sequence"].split()
            tags = example["entity_tags"].split()
            return {"tokens": words, "labels": tags} if len(words) == len(tags) else None

        raw_data = pd.read_csv(self.training_data)
        processed = [x for x in raw_data.apply(process_example, axis=1) if x is not None]
        full_dataset = Dataset.from_list(processed)
        return full_dataset.train_test_split(test_size=0.15, seed=42)

    def tokenize_dataset(self, dataset, tokenizer):
        def align_labels_with_tokens(example):
            tokenized = tokenizer(
                example["tokens"],
                truncation=True,
                is_split_into_words=True
            )

            word_ids = tokenized.word_ids()
            previous_word = None
            label_ids = []

            for word in word_ids:
                if word is None:
                    label_ids.append(-100)
                elif word != previous_word:
                    label_ids.append(self.tag_to_id[example["labels"][word]])
                else:
                    label_ids.append(self.tag_to_id[example["labels"][word]])
                previous_word = word

            tokenized["labels"] = label_ids
            return tokenized

        return dataset.map(align_labels_with_tokens, batched=False)

    def execute_training(self):
        # Prepare data
        datasets = self.prepare_datasets()
        tokenizer = BertTokenizerFast.from_pretrained(self.base_model)

        # Tokenize datasets
        train_set = self.tokenize_dataset(datasets["train"], tokenizer)
        eval_set = self.tokenize_dataset(datasets["test"], tokenizer)

        # Initialize model
        model = BertForTokenClassification.from_pretrained(
            self.base_model,
            num_labels=len(self.entity_tags),
            id2label=self.id_to_tag,
            label2id=self.tag_to_id
        )

        # Training configuration
        training_config = TrainingArguments(
            output_dir=self.output_model,
            evaluation_strategy="steps",
            eval_steps=200,
            save_steps=400,
            learning_rate=3e-5,
            per_device_train_batch_size=6,
            per_device_eval_batch_size=6,
            num_train_epochs=4,
            weight_decay=0.01,
            logging_dir="furniture_ai/training_logs",
            logging_steps=100,
            load_best_model_at_end=True
        )

        # Start training
        trainer = Trainer(
            model=model,
            args=training_config,
            train_dataset=train_set,
            eval_dataset=eval_set,
            data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        )

        trainer.train()
        trainer.save_model(self.output_model)
        tokenizer.save_pretrained(self.output_model)
        print("Training completed successfully.")


if __name__ == "__main__":
    trainer = FurnitureModelTrainer()
    trainer.execute_training()