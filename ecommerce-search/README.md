# Find Products Nearby With Qdrant Score Boosting

Build e-commerce search with real [Wayfair WANDS](https://github.com/wayfair/WANDS) product text and [Amazon Reviews 2023](https://huggingface.co/buckets/itsclelia/amazon-reviews-2023-embeddings) embeddings (Clothing, Shoes, and Jewelry), stock and radius filters on a geo payload index, score bonuses, and geographic decay. Inspect each score contribution and use WANDS relevance labels to check what the ranking policy displaces.

[Open the notebook](./ecommerce-search.ipynb) and run its cells in order in a standard CPU runtime. Allow about 65 minutes including experiments; this is an estimate pending a learner walkthrough. First-run downloads depend on your connection. No Qdrant account, API key, GPU, paid inference, or Docker is required. Google Colab requires Google sign-in.

The default query is WANDS query 418, `writing desk`. The notebook indexes all **1,123 unique products judged for that query**. It removes one repeated, agreeing judgment before selection. Product names, descriptions, query text, and relevance labels are real WANDS data. **Pickup coordinates, stock, and free-return flags are deterministic simulations**, not Wayfair locations, inventory, or policies. Each product has one simulated offer.

WANDS contains 42,994 products, 480 queries, and 233,448 judgment rows. The notebook downloads its three tab-separated files (about 97 MB) from commit `3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5` and checks their SHA-256 digests. The source dataset is provided by Wayfair under the [MIT license](https://github.com/wayfair/WANDS/blob/3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5/LICENSE).

The notebook demonstrates:

- Setting up the search engine: the cluster, point, embedding model, and upload-method decisions, with the payload indexes created before a bulk `upload_collection`.
- Semantic retrieval using product names and descriptions, with locally generated embeddings.
- Hard eligibility with simulated stock and a 15 km pickup radius.
- Boolean free-return bonuses and smooth Gaussian distance bonuses.
- A table reconciling actual Qdrant scores with each contribution.
- Excessive proximity weighting and a narrow prefetch that omits useful candidates.
- NDCG@5 over the same eligible judged pool for each policy, with the individual labels shown.
- Changing the shopper's location and explicitly tuning weights.
- Checks for zero-weight equivalence, missing coordinates, eligibility, empty results, and score arithmetic.
- A larger Amazon Reviews 2023 slice (about 80,000 products) with the geo and Boolean payload indexes created before upload, eligible-product counts for different radii, and a filtered HNSW versus exact search comparison.
- A popularity bonus from the real `pop_norm` field plus geographic decay, with each contribution reconstructed and checked.

The relevance audit is a **single-query, within-pool diagnostic**. It is not a full-catalog or held-out benchmark. WANDS labels evaluate product/query relevance, not the simulated operating preferences. The notebook does not claim improved conversion, shopper satisfaction, or production search quality.

The runtime uses Qdrant **1.20.2**, `qdrant-client` **1.20.0**, FastEmbed **0.8.0**, and BGE small English v1.5 at a pinned ONNX revision. Embedding batches of 32 limit peak memory use. It downloads a checksum-verified real Qdrant server and starts it on an isolated localhost port. Linux x86-64, macOS Apple Silicon, and macOS Intel bootstraps are included. Set `CLEAN_UP=True` in the final cell to stop that server and remove its temporary data.

The Amazon part downloads **one 152 MB slice** (`amzn/slice-000.parquet`, about 80,000 products) over HTTPS and checks its SHA-256 digest. The full bucket is about 17.7 GB and is not downloaded. Real fields: title, brand, category, price, rating, stock count, and `pop_norm`. **Pickup coordinates are simulated** from a hash of the product ID, as for WANDS. The 384-dimension dense encoder is `sentence-transformers/all-MiniLM-L6-v2`, as the bucket README documents, and the notebook asserts that `"{title}. {category}"` reproduces the stored vectors (cosine 1.0000). The bucket has no search queries with relevance judgments, so this part checks filtering and boosting behavior, not relevance. The bucket contents may change; the asserted checksum and encoder match make such a change fail loudly.

References: [WANDS](https://github.com/wayfair/WANDS), [Amazon Reviews 2023 embeddings](https://huggingface.co/buckets/itsclelia/amazon-reviews-2023-embeddings), [geo search](https://qdrant.tech/documentation/search/geo-search/), [Qdrant score boosting](https://qdrant.tech/documentation/search/search-relevance/), [Qdrant v1.20.2](https://github.com/qdrant/qdrant/releases/tag/v1.20.2), and [the pinned embedding model](https://huggingface.co/qdrant/bge-small-en-v1.5-onnx-q/tree/aa8f8b060edb00e03bfdd08813a2949946c8ba55).
