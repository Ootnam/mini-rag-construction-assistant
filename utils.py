from langchain_text_splitters import MarkdownTextSplitter
import os
import re

def load_documents(folder="data"):
    docs = []

    for file in os.listdir(folder):
        if file.endswith(".md") or file.endswith(".txt"):
            file_path = os.path.join(folder, file)

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

                    # Clean text
                    content = re.sub(r"\d+\)", "", content)
                    content = content.replace("#", "")
                    content = content.replace("`", "")

                    docs.append({
                        "text": content,
                        "source": file
                    })

            except Exception as e:
                print(f"Error loading {file}: {e}")

    return docs


def chunk_documents(docs):
    splitter = MarkdownTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )

    chunks = []

    for doc in docs:
        split_texts = splitter.split_text(doc["text"])

        for chunk in split_texts:
            chunks.append({
                "text": chunk,
                "source": doc["source"]
            })

    return chunks