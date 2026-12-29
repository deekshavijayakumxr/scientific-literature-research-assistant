# Scientific Literature Research Assistant

Ask a research question and get an answer with citations, drawn from the abstracts of 10,260 papers.

**[Try the live demo](https://scientific-literature-research-assistant-ec9d8kvnqim565dyeibim.streamlit.app/)**

## How it works
1. Rewrites follow-up questions so they make sense on their own.
2. Finds the closest papers using `all-MiniLM-L6-v2` embeddings and cosine similarity.
3. Picks the most relevant sentences from their abstracts.
4. Sends only that evidence to GPT-OSS-120B (on Groq) to write the answer.

## The hard part
Early answers included claims that weren't in the retrieved papers, and wrong citations. Better prompts alone didn't fix it. What I changed:
- added similarity thresholds
- removed duplicate evidence
- capped how much any one paper could contribute
- restricted generation to the retrieved evidence

I also separated retrieval from generation, so I could move from Llama 3.2 on Ollama to a hosted model without changing retrieval.

## Limitations
- Uses abstracts, not full papers.
- Retrieval and citation accuracy have not been formally measured yet.
- Chat history resets when the page is refreshed.

## Run it locally
```
pip install -r requirements.txt
export GROQ_API_KEY=your_key
streamlit run app/main.py
```
On Windows PowerShell, use `$env:GROQ_API_KEY="your_key"` instead of `export`.

[Dataset on Hugging Face](https://huggingface.co/datasets/deekshavijayakumxr/scientific-literature-research-assistant-data)
