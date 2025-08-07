import requests
from bs4 import BeautifulSoup
import re


def extract_product_content(html: str) -> str:
    soup = BeautifulSoup(html, 'html.parser')

    for element in soup(['script', 'style', 'nav', 'footer', 'form']):
        element.decompose()

    product_sections = []
    for tag in ['h1', 'h2', 'h3', 'div', 'span']:
        for element in soup.find_all(tag):
            if 'product' in str(element).lower():
                product_sections.append(element.get_text())

    return '\n'.join(product_sections)


def gather_web_content(url: str) -> str:
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'
        }
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()

        return extract_product_content(response.text)

    except Exception as e:
        print(f"Error fetching {url}: {str(e)}")
        return ""