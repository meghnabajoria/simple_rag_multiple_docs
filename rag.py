from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFDirectoryLoader

# load docs
loader = PyPDFDirectoryLoader("articles/")
docs = loader.load()
# print("Document : ", docs[0])
# print("Metadata : ", docs[0].metadata)

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]
)

chunks = text_splitter.split_documents(docs)

# print(len(chunks))


# create embeddings
import os
openai.api_key = os.getenv("OPENAI_API_KEY")


from openai import OpenAI

client = OpenAI()

embeddings = []
for i, chunk in enumerate(chunks):
    response = client.embeddings.create(
        model="text-embedding-ada-002",
        input=chunk.page_content)

    vector = response.data[0].embedding

    embeddings.append({
        "vector": vector,
        "text": chunk.page_content,
        "metadata": chunk.metadata,
        "chunk_id": i
    })

print("====", len(embeddings))


# store embeddings in vector database
import faiss
import numpy as np

dimension = len(embeddings[0]["vector"])
index = faiss.IndexFlatL2(dimension)

vectors_np = np.array( [e["vector"] for e in embeddings]).astype('float32')
index.add(vectors_np)

metadata_store = []
for e in embeddings:
    text = e["text"]
    page_number = e["metadata"].get("page", 0)
    metadata_store.append((text, page_number))

# find relevant chunks
question = " what are the list of contributions in these papers?"

q_embedding = client.embeddings.create(
    model="text-embedding-ada-002",
    input=question
).data[0].embedding

k = 3
dis, indi = index.search(np.array([q_embedding]).astype('float32'), k)


context = "\n\n".join([metadata_store[i][0] for i in indi[0]])

prompt = f"""
Answer the question based on the context below.

Context:
{context}

Question:
{question}
"""

answer = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": prompt}]
)

print(answer.choices[0].message.content)
