import os
import re
import time
import json
from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
import google.generativeai as genai
import fitz  # pymupdf
from PIL import Image
import io

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
INDEX_NAME = "alexhormozi"
EMBEDDING_MODEL = "models/gemini-embedding-2-preview"
VISION_MODEL = "gemini-2.5-flash"
EMBEDDING_DIM = 3072
# Pages with fewer than this many characters of text are treated as visual pages
VISUAL_PAGE_THRESHOLD = 100

IMAGES_DIR = Path("images")
IMAGES_DIR.mkdir(exist_ok=True)
DESCRIPTIONS_FILE = Path("page_descriptions.json")

genai.configure(api_key=GEMINI_API_KEY)
vision_model = genai.GenerativeModel(VISION_MODEL)
pc = Pinecone(api_key=PINECONE_API_KEY)

# Load existing descriptions so we can resume if interrupted
if DESCRIPTIONS_FILE.exists():
    with open(DESCRIPTIONS_FILE) as f:
        all_descriptions = json.load(f)
    print(f"Loaded {len(all_descriptions)} existing page descriptions (resuming).")
else:
    all_descriptions = {}

# Recreate index fresh
existing = [i.name for i in pc.list_indexes()]
if INDEX_NAME in existing:
    print(f"Deleting existing index '{INDEX_NAME}'...")
    pc.delete_index(INDEX_NAME)
    time.sleep(5)

print(f"Creating index '{INDEX_NAME}' (dim={EMBEDDING_DIM})...")
pc.create_index(
    name=INDEX_NAME,
    dimension=EMBEDDING_DIM,
    metric="cosine",
    spec=ServerlessSpec(cloud="aws", region="us-east-1")
)
while not pc.describe_index(INDEX_NAME).status["ready"]:
    print("Waiting for index to be ready...")
    time.sleep(2)
print("Index ready.\n")

index = pc.Index(INDEX_NAME)

# Prompt only for VISUAL elements — avoids Gemini's copyright recitation block
VISUAL_PROMPT = (
    "This is a page from a business book. "
    "Do NOT transcribe any text. Instead, describe only the visual elements:\n"
    "- Diagrams, frameworks, charts, or graphs: explain what they illustrate, "
    "their structure, labels, and how components relate\n"
    "- Illustrations, hand-drawn sketches, or scribbles: describe what they depict\n"
    "- Callout boxes or highlighted visual sections: describe their visual structure\n"
    "If there are no visual elements, respond with: 'No visual elements on this page.'"
)


def get_page_text(page):
    """Extract text directly from PDF page using PyMuPDF."""
    return page.get_text().strip()


def describe_visuals(image_bytes):
    """Use Gemini Vision only for visual/graphical elements."""
    image = Image.open(io.BytesIO(image_bytes))
    try:
        response = vision_model.generate_content([VISUAL_PROMPT, image])
        return response.text
    except Exception:
        return ""


def embed_with_retry(text, retries=3):
    for attempt in range(retries):
        try:
            result = genai.embed_content(
                model=EMBEDDING_MODEL,
                content=text,
                task_type="RETRIEVAL_DOCUMENT"
            )
            return result["embedding"]
        except Exception as e:
            if attempt < retries - 1:
                wait = 2 ** attempt
                print(f"\n  Embedding error, retrying in {wait}s: {e}")
                time.sleep(wait)
            else:
                raise


pdf_dir = "/Users/munaaahmed/Downloads/Alex Hormozi"
pdf_files = sorted([f for f in os.listdir(pdf_dir) if f.endswith(".pdf")])

for pdf_file in pdf_files:
    path = os.path.join(pdf_dir, pdf_file)
    safe_name = re.sub(r'[^a-zA-Z0-9_-]', '_', pdf_file.replace('.pdf', ''))
    book_images_dir = IMAGES_DIR / safe_name
    book_images_dir.mkdir(exist_ok=True)

    doc = fitz.open(path)
    print(f"Processing: {pdf_file}  ({len(doc)} pages)")

    vectors = []

    for page_num in range(len(doc)):
        vec_id = f"{safe_name}_page_{page_num + 1}"
        image_path = str(book_images_dir / f"page_{page_num + 1}.png")

        page = doc[page_num]

        # Render page image and save
        mat = fitz.Matrix(2, 2)
        pix = page.get_pixmap(matrix=mat)
        image_bytes = pix.tobytes("png")
        if not os.path.exists(image_path):
            pix.save(image_path)

        if vec_id not in all_descriptions:
            # Always extract text directly from PDF (fast, no copyright issues)
            page_text = get_page_text(page)

            # Use Gemini Vision to describe visual elements
            print(f"  Processing page {page_num + 1}/{len(doc)}...", end="\r", flush=True)
            visual_desc = describe_visuals(image_bytes)
            time.sleep(0.3)

            # Combine: text first, then visual description
            if visual_desc and "No visual elements" not in visual_desc:
                description = f"{page_text}\n\n[Visual elements on this page: {visual_desc}]"
            else:
                description = page_text if page_text else f"Page {page_num + 1} of {pdf_file}"

            all_descriptions[vec_id] = description
            with open(DESCRIPTIONS_FILE, "w") as f:
                json.dump(all_descriptions, f)
        else:
            description = all_descriptions[vec_id]

        # Embed the combined description
        embedding = embed_with_retry(description)

        vectors.append({
            "id": vec_id,
            "values": embedding,
            "metadata": {
                "source": pdf_file,
                "page_num": page_num + 1,
                "image_path": image_path,
                "text": description[:3500]
            }
        })

        # Upsert to Pinecone in batches of 10
        if len(vectors) >= 10:
            index.upsert(vectors=vectors)
            print(f"  Upserted up to page {page_num + 1}              ")
            vectors = []
            time.sleep(0.2)

    # Upsert remaining
    if vectors:
        index.upsert(vectors=vectors)
        print(f"  Upserted final batch               ")

    doc.close()
    print(f"  Done: {pdf_file}\n")

print("=" * 50)
print("Ingestion complete!")
stats = index.describe_index_stats()
print(f"Total vectors in index: {stats['total_vector_count']}")
