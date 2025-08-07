import re
from typing import List


class ProductDetector:
    def __init__(self):
        self.PRODUCT_KEYWORDS = [
            "Bed", "Mattress", "Sofa", "Couch", "Chair", "Table",
            "Desk", "Cabinet", "Dresser", "Wardrobe", "Shelf",
            "Bench", "Ottoman", "Console", "Nightstand", "Armchair",
            "Recliner", "Sectional", "Loveseat", "Daybed", "Futon"
        ]

        self.EXCLUDE_PATTERNS = [
            r"\$\d+", r"\d+% off", r"[Cc]oupon",
            r"[Dd]iscount", r"[Ss]ale", r"[Pp]rice",
            r"[Rr]ating", r"[Rr]eview", r"[Ss]hipping",
            r"[Tt]ax", r"[Cc]art", r"[Cc]heckout"
        ]

    def _clean_text(self, text: str) -> str:
        return ' '.join(text.strip().split())

    def _is_product_line(self, line: str) -> bool:
        clean_line = self._clean_text(line)
        if len(clean_line) < 15 or len(clean_line) > 200:
            return False
        if any(re.search(pat, clean_line) for pat in self.EXCLUDE_PATTERNS):
            return False
        return any(
            re.search(rf'\b{re.escape(kw.lower())}\b', clean_line.lower())
            for kw in self.PRODUCT_KEYWORDS
        )

    def find_products(self, text: str) -> List[str]:
        products = []
        current_product = []

        for line in text.split('\n'):
            line = self._clean_text(line)
            if self._is_product_line(line):
                if current_product and len(line.split()) < 5:
                    current_product.append(line)
                else:
                    if current_product:
                        products.append(' '.join(current_product))
                    current_product = [line]

        if current_product:
            products.append(' '.join(current_product))

        return products


def identify_retail_products(text: str) -> List[str]:
    detector = ProductDetector()
    return detector.find_products(text)