# The Different steps and assumptions taken during the project
## PDF Parsing ##
1) Pfizer document dataset was downloaded from kaggle
    1) All the documents released so far by Pfizer about the Covid-19 vaccine:

    2) the folders Rel_ddmmyyyy correspond to batches prepared by Public Health and Medical Professionals for Transparency https://phmpt.org/
each contains multiple .xpt files (SAS format) along with corresponding .pdf
    3) Court_Documents gathers the available docs on court proceedings
2) out of 1gb of data available 20 pdf documents are randomly selected
    1) This is to test and figure out data pipeline before going through the whole data pipeline
3) Docling is used to convert the pdf to markdown format, preserving the reading formats and table structure.
4) for documents which are scanned rapidOCR is used with docling to understand these.
5) After going through the converted document
    * I found that some of the information where encripted like patient name etc
    * but these were able to see direclty in pdf document
    * so tried a different apprach with force ocr on but that did not work out
    * hence keeping initial document as is
## Chunking ##
### Pipeline ###
1) Parsed documents are extracted
   * The saved json docling files are extracted and reconstructed into a docling document
2) Load the huggingface tokenizer
   * The embedding model used is all-MiniLM-L6-v2
     * this is a small model for testing, need to check other models also afterwards
     * the chunking size is 512
3) Use docling hybrid chunker to split documents
    * Docling's HybridChunker first respects the document's structural elements, such as paragraphs, headings, lists and tables. It then splits chunks that exceed the token budget and, when possible, merges undersized neighboring chunks with compatible headings and captions
    * Using chunked contextualize, produces a text representation enriched with relevant document context, typically the heading path and chunk content.
4) The output from the chunker contains
   1) Raw chunk
   2) Contextualised Chunk
   3) The output looks like
   ```
    record = {
    "chunk_id": ..., 
    "document_id": relative_path,
    "source_json": relative_path,
    "chunk_index": index,
    "text": raw_text,
    "contextualized_text": contextualized_text,
    "retrieval_text": retrieval_text,
    "headings": headings,
    "section_path": headings,
    "captions": captions,
    **provenance,
    "document_metadata": document metadata gathered from metadata file of the document
    }
    ```
5) Once the chunker produces each chunk, the code collects its source information.- This is important for RAG because a retrieved passage can be traced back to its source document and, where available, its page and document element. The helper extracts:
   - source_item_refs, which identify source elements in the Docling document.
   - source_item_types, which preserve element labels where available.
   - page_numbers, which record the source pages associated with the chunk.
   
5) Save Jsonl ouptut

<mark>There is one important issue to check before adding overlap: this embedding model's standard Sentence Transformers configuration uses a maximum sequence length of 256 tokens. A chunk budget of 518 may therefore allow text that the embedding model later truncates, depending on how you generate embeddings and configure the model. The tokenizer's ability to count 518 tokens does not mean the embedding model will process all 518.</mark>

## Embedding ##

### Experimental setup ###
The experimental setup for embedding
1) #### Embedding Pipeline ####
   1) This create a dense vectors from chunks
   2) decided to use qdrant as vector store because 
      1) as it is a dedicated vector store
      2) we dont have any other relational database to compare hence removed pgvector
      3) Elastic search is also a possible alternative for this
   3) The jsonl file is read and converted to a python dictionary
   4) then the metadata is added
   5) the chunks are encoded as vectors
   6) these vectors are stored in qdrant vector store

## Retieval ##

1) ### Query Transformation ###
   1) Can select from three types of query transformation
      * Query rewriting
      * Multi-query
      * Hypothetical Document Embedding(HyDE)
   2) The problems handled during query ingestion involves
      * LLM hanging or network stalls - retries after timeout, then fallback
      * API limits - exponential backoff with fallback
      * prompt ingestion - separates into system, uses queries and conversation history

2) ### Hybrid Retriever ###
3) 