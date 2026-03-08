"""
╔══════════════════════════════════════════════════════════════════╗
║   TALN — TP N°1 : Text Preprocessing                            ║
║   USTHB · Master 2 SII · 2024/2025                              ║
║   Instructor: I. KHENNAK                                        ║
╚══════════════════════════════════════════════════════════════════╝

Sections:
  I.   Text Extraction       — Web scraping from Springer
  II.  Text Preprocessing    — Tokenization, normalization, stopwords
  III. Data Visualization    — WordClouds
  IV.  Edit Distance         — Levenshtein (manual + textdistance)

Run:
    pip install -r requirements.txt
    python tp1_text_preprocessing.py
"""

import os
import re
import ssl
import time
import certifi
import nltk
import textdistance
import matplotlib
matplotlib.use('Agg')           # headless — change to 'Qt5Agg' for interactive
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from wordcloud import WordCloud
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer, sent_tokenize
from nltk.stem import PorterStemmer, SnowballStemmer, LancasterStemmer
from nltk.stem import WordNetLemmatizer

# ── SSL + NLTK setup ──────────────────────────────────────────────────────────
ssl._create_default_https_context = lambda: ssl.create_default_context(
    cafile=certifi.where()
)
for resource in ('punkt', 'punkt_tab', 'stopwords', 'wordnet', 'averaged_perceptron_tagger'):
    nltk.download(resource, quiet=True)

# ── Output directories ────────────────────────────────────────────────────────
BASE_DIR   = "articles"
OUTPUT_DIR = "output"
os.makedirs(BASE_DIR,   exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

HEADERS = {'User-Agent': 'Mozilla/5.0 (compatible; research-bot/1.0)'}

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION I — TEXT EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

TARGET_ISSUE = "https://link.springer.com/journal/12065/volumes-and-issues/18-5"

ALL_ISSUE_URLS = [
    "https://link.springer.com/journal/12065/volumes-and-issues/18-5",
    "https://link.springer.com/journal/12065/volumes-and-issues/18-1",
    "https://link.springer.com/journal/12065/volumes-and-issues/18-2",
    "https://link.springer.com/journal/12065/volumes-and-issues/18-3",
    "https://link.springer.com/journal/12065/volumes-and-issues/18-4",
    "https://link.springer.com/journal/12065/volumes-and-issues/18-6",
    # ... add more as needed
]


def fetch_html(url: str, delay: float = 1.0) -> object:
    """Fetch and parse HTML from a URL. Returns None on failure."""
    try:
        html = urlopen(Request(url, headers=HEADERS)).read()
        time.sleep(delay)
        return BeautifulSoup(html, "html.parser")
    except HTTPError as e:
        print(f"  ✗ HTTP {e.code} — {url}")
    except Exception as e:
        print(f"  ✗ Error — {url}: {e}")
    return None


def extract_article_links(issue_url: str) -> list:
    """Return all unique article URLs found on an issue page."""
    soup = fetch_html(issue_url)
    if not soup:
        return []
    links = sorted({
        "https://link.springer.com" + a["href"]
        for a in soup.find_all("a", href=True)
        if re.match(r"^/article/\d+", a["href"])
    })
    print(f"  ✓ Found {len(links)} articles in {issue_url.split('/')[-1]}")
    return links


def extract_article_content(article_url: str) -> object:
    """
    Scrape title and abstract from a Springer article page.

    Returns formatted string:
        Title : <title>

        Abstract :
        <abstract text>

    Returns None if neither title nor abstract found.
    """
    soup = fetch_html(article_url)
    if not soup:
        return None

    # ── Title ──────────────────────────────────────────────────────────────────
    title_tag = soup.find("h1", class_="c-article-title")
    title = f"Title : {title_tag.get_text(strip=True)}" if title_tag else None

    # ── Abstract ───────────────────────────────────────────────────────────────
    abstract_section = (
        soup.find("section", {"data-title": "Abstract"})
        or soup.find("section", class_=re.compile("abstract", re.I))
        or soup.find("div",    class_=re.compile("abstract", re.I))
        or soup.find("div",    class_="c-article-section__content")
    )

    abstract = None
    if abstract_section:
        paragraphs = abstract_section.find_all("p")
        text = ("\n".join(p.get_text(strip=True) for p in paragraphs)
                if paragraphs else abstract_section.get_text(strip=True))
        if text.strip():
            abstract = f"Abstract :\n{text.strip()}"

    if not title and not abstract:
        return None

    parts = [p for p in [title, abstract] if p]
    return "\n\n".join(parts)


def scrape_issue(issue_url: str, save_dir: str) -> list:
    """
    Scrape all articles from one Springer issue.

    Saves each article to <save_dir>/D<n>.txt.
    Returns list of article texts.
    """
    os.makedirs(save_dir, exist_ok=True)
    article_urls = extract_article_links(issue_url)
    texts = []

    for i, url in enumerate(article_urls, start=1):
        content = extract_article_content(url)
        if not content:
            print(f"  ⚠ Skipping D{i} — no content found")
            continue

        file_path = os.path.join(save_dir, f"D{i}.txt")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content.strip() + "\n")

        texts.append(content)
        print(f"  ✓ Saved D{i}.txt ({len(content)} chars)")

    return texts


def scrape_all_issues(issue_urls: list) -> list:
    """
    Scrape multiple issues, organizing files by Volume/Issue.

    Returns all collected texts.
    """
    all_texts = []
    for issue_url in issue_urls:
        match = re.search(r'/volumes-and-issues/(\d+)-(\d+)', issue_url)
        if not match:
            print(f"⚠ Skipping malformed URL: {issue_url}")
            continue
        vol, iss = match.groups()
        save_dir = os.path.join(BASE_DIR, f"Volume_{vol}", f"Issue_{iss}")
        print(f"\n── Volume {vol} / Issue {iss} ──")
        texts = scrape_issue(issue_url, save_dir)
        all_texts.extend(texts)

    return all_texts


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION II — TEXT PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

# Regex patterns
REGEX_WORD        = r'\w+'
REGEX_WITH_ABBREV = r'(?:[A-Za-z]\.)+|\w+'


def load_texts_from_dir(directory: str) -> str:
    """Read and concatenate all .txt files from a directory tree."""
    texts = []
    for root, _, files in os.walk(directory):
        for fname in sorted(files):
            if fname.endswith(".txt"):
                with open(os.path.join(root, fname), encoding="utf-8") as f:
                    texts.append(f.read())
    return "\n".join(texts)


class TextPreprocessor:
    """
    Encapsulates all text preprocessing steps from the TP:
      - Tokenization (word + sentence)
      - Normalization (stemming with Porter / Lancaster / Snowball, lemmatization)
      - Stop word removal
      - Vocabulary extraction
    """

    def __init__(self, language: str = "english"):
        self.language    = language
        self.stop_words  = set(stopwords.words(language))
        self.tokenizer   = RegexpTokenizer(REGEX_WITH_ABBREV)
        self.porter      = PorterStemmer()
        self.lancaster   = LancasterStemmer()
        self.snowball    = SnowballStemmer(language)
        self.lemmatizer  = WordNetLemmatizer()

    # ── Tokenization ──────────────────────────────────────────────────────────

    def tokenize(self, text: str) -> list:
        """RegexpTokenizer — preserves abbreviations like U.S.T.H.B."""
        return self.tokenizer.tokenize(text)

    def sentence_tokenize(self, text: str) -> list:
        """Sentence segmentation via NLTK sent_tokenize."""
        return sent_tokenize(text)

    def tokenize_simple(self, text: str) -> list:
        """Simple word tokenization (splits on non-word chars)."""
        return RegexpTokenizer(REGEX_WORD).tokenize(text.lower())

    # ── Stop word removal ──────────────────────────────────────────────────────

    def remove_stopwords(self, tokens: list) -> list:
        return [t for t in tokens if t.lower() not in self.stop_words]

    def is_stopword(self, token: str) -> bool:
        return token.lower() in self.stop_words

    # ── Stemming ──────────────────────────────────────────────────────────────

    def stem_porter(self, token: str) -> str:
        return self.porter.stem(token)

    def stem_lancaster(self, token: str) -> str:
        return self.lancaster.stem(token)

    def stem_snowball(self, token: str) -> str:
        return self.snowball.stem(token)

    # ── Lemmatization ─────────────────────────────────────────────────────────

    def lemmatize(self, token: str, pos: str = "v") -> str:
        return self.lemmatizer.lemmatize(token, pos=pos)

    # ── Full pipeline ─────────────────────────────────────────────────────────

    def full_pipeline(self, text: str, stemmer: str = "snowball") -> dict:
        """
        Run the complete preprocessing pipeline.

        Returns dict with:
          tokens        — raw tokens (T.txt)
          tokens_norm   — normalized, no stopwords (T_N.txt)
          vocab         — unique tokens (V.txt)
          vocab_norm    — unique normalized tokens (V_N.txt)
          sentences     — sentence list (S.txt)
        """
        stem_fn = {
            "porter":    self.stem_porter,
            "lancaster": self.stem_lancaster,
            "snowball":  self.stem_snowball,
        }.get(stemmer, self.stem_snowball)

        tokens      = self.tokenize(text)
        tokens_low  = [t.lower() for t in tokens]
        tokens_norm = [stem_fn(t) for t in tokens_low
                       if t not in self.stop_words and t.isalpha()]

        return {
            "tokens":      tokens_low,
            "tokens_norm": tokens_norm,
            "vocab":       sorted(set(tokens_low)),
            "vocab_norm":  sorted(set(tokens_norm)),
            "sentences":   self.sentence_tokenize(text),
        }


def save_preprocessing_outputs(data: dict, out_dir: str = OUTPUT_DIR) -> None:
    """Save all preprocessing output files (T.txt, T_N.txt, V.txt, V_N.txt, S.txt)."""
    files = {
        "T.txt":   " ".join(data["tokens"]),
        "T_N.txt": " ".join(data["tokens_norm"]),
        "V.txt":   "\n".join(data["vocab"]),
        "V_N.txt": "\n".join(data["vocab_norm"]),
        "S.txt":   "\n".join(data["sentences"]),
    }
    for filename, content in files.items():
        path = os.path.join(out_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"  ✓ {filename:10s} — {len(content.splitlines()) or content.count(' ')+1:>6,} entries")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION III — DATA VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def generate_wordcloud(text: str, title: str, output_path: str) -> None:
    """
    Generate and save a WordCloud image.

    Parameters
    ----------
    text        : Space-separated tokens or raw text
    title       : Plot title
    output_path : Path to save the PNG file
    """
    if not text.strip():
        print(f"  ⚠ Skipping WordCloud — empty text: {title}")
        return

    wc = WordCloud(
        width=1200,
        height=600,
        background_color="white",
        colormap="viridis",
        max_words=200,
        collocations=False,
    ).generate(text)

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def generate_all_wordclouds(out_dir: str = OUTPUT_DIR) -> None:
    """Generate WordClouds for T.txt (raw) and T_N.txt (normalized)."""
    for filename, title in [
        ("T.txt",   "WordCloud — Original Tokens (T.txt)"),
        ("T_N.txt", "WordCloud — Normalized Tokens (T_N.txt)"),
    ]:
        path = os.path.join(out_dir, filename)
        if not os.path.exists(path):
            print(f"  ⚠ {filename} not found — run preprocessing first.")
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        img_path = os.path.join(out_dir, filename.replace(".txt", "_wordcloud.png"))
        generate_wordcloud(text, title, img_path)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION IV — EDIT DISTANCE
# ═══════════════════════════════════════════════════════════════════════════════

def levenshtein_distance(a: str, b: str) -> int:
    """
    Compute the minimum edit distance (Levenshtein) between two strings.

    Allowed operations:
      - Insertion    (cost 1)
      - Deletion     (cost 1)
      - Substitution (cost 1)

    Uses dynamic programming: O(|a| × |b|) time and space.

    Example
    -------
    >>> levenshtein_distance("Algeria", "Algiers")
    3
    """
    m, n = len(a), len(b)

    # dp[i][j] = edit distance between a[:i] and b[:j]
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # Base cases: transforming empty string ↔ prefix
    for i in range(m + 1):
        dp[i][0] = i      # delete all chars of a
    for j in range(n + 1):
        dp[0][j] = j      # insert all chars of b

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j]     + 1,     # deletion
                dp[i][j - 1]     + 1,     # insertion
                dp[i - 1][j - 1] + cost,  # substitution
            )

    return dp[m][n]


def jaro_similarity(a: str, b: str) -> float:
    """
    Compute Jaro similarity between two strings.

    Returns a score in [0, 1]:
      0 — no similarity
      1 — exact match
    """
    if a == b:
        return 1.0
    len_a, len_b = len(a), len(b)
    if len_a == 0 or len_b == 0:
        return 0.0

    match_dist = max(len_a, len_b) // 2 - 1
    a_matches  = [False] * len_a
    b_matches  = [False] * len_b
    matches    = 0
    transpos   = 0

    for i in range(len_a):
        start = max(0, i - match_dist)
        end   = min(i + match_dist + 1, len_b)
        for j in range(start, end):
            if b_matches[j] or a[i] != b[j]:
                continue
            a_matches[i] = b_matches[j] = True
            matches += 1
            break

    if matches == 0:
        return 0.0

    k = 0
    for i in range(len_a):
        if not a_matches[i]:
            continue
        while not b_matches[k]:
            k += 1
        if a[i] != b[k]:
            transpos += 1
        k += 1

    return (matches / len_a + matches / len_b + (matches - transpos / 2) / matches) / 3


def print_distance_report(word1: str, word2: str) -> None:
    """Print a formatted comparison of edit distance metrics."""
    lev_manual = levenshtein_distance(word1, word2)
    lev_lib    = textdistance.levenshtein(word1, word2)
    jaro_manual = jaro_similarity(word1, word2)
    jaro_lib    = textdistance.jaro(word1, word2)

    print(f"\n  String A : '{word1}'")
    print(f"  String B : '{word2}'")
    print(f"  {'─' * 44}")
    print(f"  {'Metric':<30} {'Manual':>6}  {'Library':>8}")
    print(f"  {'─' * 44}")
    print(f"  {'Levenshtein distance':<30} {lev_manual:>6}  {lev_lib:>8}")
    print(f"  {'Jaro similarity':<30} {jaro_manual:>6.4f}  {jaro_lib:>8.4f}")
    print(f"  {'─' * 44}")


# ═══════════════════════════════════════════════════════════════════════════════
# DEMO: NLTK / spaCy / TextBlob comparisons (from the TP reference tables)
# ═══════════════════════════════════════════════════════════════════════════════

def demo_nltk_preprocessing(text: str = "U.S.T.H.B. is a University in Algeria.") -> None:
    """Reproduce all NLTK examples from the TP reference tables."""
    print("\n  ── NLTK Word Tokenization ──")
    tokens = nltk.word_tokenize(text.lower())
    for t in tokens:
        print(f"    {t}")

    print("\n  ── NLTK Sentence Segmentation ──")
    text2 = "Do you know? U.S.T.H.B. is a University."
    for s in nltk.sent_tokenize(text2.lower()):
        print(f"    {s}")

    print("\n  ── RegexpTokenizer (preserving abbreviations) ──")
    tok = RegexpTokenizer(r'(?:[A-Za-z]\.)+|\w+')
    for t in tok.tokenize(text):
        print(f"    {t}")

    print("\n  ── Stemming comparison ──")
    stemmer_map = {
        "Porter":    PorterStemmer().stem,
        "Lancaster": LancasterStemmer().stem,
        "Snowball":  SnowballStemmer("english").stem,
    }
    words = ["University", "running", "studies", "Algeria", "information"]
    header = f"  {'Word':<18}" + "".join(f"{k:<14}" for k in stemmer_map)
    print(f"\n  {header}")
    print(f"  {'─' * (18 + 14 * len(stemmer_map))}")
    for w in words:
        row = f"  {w:<18}" + "".join(f"{fn(w.lower()):<14}" for fn in stemmer_map.values())
        print(row)

    print("\n  ── WordNetLemmatizer ──")
    lemma = WordNetLemmatizer()
    for token in nltk.word_tokenize(text.lower()):
        print(f"    {token:<20} → {lemma.lemmatize(token, pos='v')}")

    print("\n  ── Stop Word Check ──")
    stop = set(stopwords.words("english"))
    for token in nltk.word_tokenize(text.lower()):
        status = "STOP" if token in stop else "keep"
        print(f"    {token:<20}  [{status}]")


def demo_spacy_preprocessing(text: str = "U.S.T.H.B. is a University in Algeria.") -> None:
    """Reproduce spaCy examples from the TP tables."""
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
    except (ImportError, OSError):
        print("  ⚠ spaCy not installed or model not found.")
        print("    Run: pip install spacy && python -m spacy download en_core_web_sm")
        return

    doc = nlp(text)

    print("\n  ── spaCy Tokenization ──")
    for token in doc:
        print(f"    {token.text}")

    print("\n  ── POS Tagging ──")
    for token in doc:
        print(f"    {token.text:<20}  {token.pos_:<10}  {token.tag_}")

    print("\n  ── Named Entity Recognition ──")
    for ent in doc.ents:
        print(f"    {ent.text:<20}  {ent.label_:<10}  {spacy.explain(ent.label_)}")

    print("\n  ── Lemmatization ──")
    for token in doc:
        print(f"    {token.text:<20}  →  {token.lemma_}")

    print("\n  ── Stop Word Detection ──")
    for token in doc:
        status = "STOP" if token.is_stop else "keep"
        print(f"    {token.text:<20}  [{status}]")


def demo_textblob_preprocessing(text: str = "U.S.T.H.B. is a University in Algeria.") -> None:
    """Reproduce TextBlob examples from the TP tables."""
    try:
        import textblob
        from textblob import Word
    except ImportError:
        print("  ⚠ TextBlob not installed. Run: pip install textblob")
        return

    print("\n  ── TextBlob Tokenization ──")
    blob   = textblob.TextBlob(text.lower())
    for token in blob.words:
        print(f"    {token}")

    print("\n  ── TextBlob Lemmatization ──")
    for token in blob.words:
        print(f"    {token:<20}  →  {Word(token).lemmatize(pos='v')}")

    print("\n  ── Spelling Correction ──")
    typo  = "Doo youu kwnow? U.S.T.H.B. ies a University."
    fixed = textblob.TextBlob(typo.lower()).correct()
    print(f"    Original  : {typo}")
    print(f"    Corrected : {fixed}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    sep = "═" * 60

    # ── I. Text Extraction ────────────────────────────────────────
    print(f"\n{sep}")
    print("  SECTION I — Text Extraction")
    print(sep)
    print(f"  Target: {TARGET_ISSUE}")

    issue_match = re.search(r'/volumes-and-issues/(\d+)-(\d+)', TARGET_ISSUE)
    vol, iss    = issue_match.groups()
    issue_dir   = os.path.join(BASE_DIR, f"Volume_{vol}", f"Issue_{iss}")

    texts = scrape_issue(TARGET_ISSUE, issue_dir)

    if not texts:
        print("\n  ⚠ No articles scraped (network issue or bot protection).")
        print("    Using demo text for preprocessing sections.\n")
        texts = [
            "Title : Neural Information Retrieval\n\nAbstract :\n"
            "This paper surveys neural approaches to information retrieval, "
            "covering dense retrieval, cross-encoders, and learned sparse models. "
            "We review benchmark results on MS MARCO and TREC datasets.",

            "Title : Transformer Models for NLP\n\nAbstract :\n"
            "Transformer-based language models have revolutionized NLP tasks "
            "including text classification, question answering, and summarization. "
            "We discuss BERT, GPT, and T5 architectures in detail.",

            "Title : Text Preprocessing Techniques\n\nAbstract :\n"
            "Effective text preprocessing is fundamental to NLP pipelines. "
            "This study compares tokenization strategies, stemming algorithms, "
            "and stop word removal approaches across multiple languages.",
        ]
    all_text = "\n".join(texts)
    print(f"\n  Collected {len(texts)} document(s), {len(all_text):,} total characters.")

    # ── II. Text Preprocessing ────────────────────────────────────
    print(f"\n{sep}")
    print("  SECTION II — Text Preprocessing")
    print(sep)

    preprocessor = TextPreprocessor()
    data         = preprocessor.full_pipeline(all_text, stemmer="snowball")
    save_preprocessing_outputs(data, OUTPUT_DIR)

    print(f"\n  Stats:")
    print(f"    Tokens (T.txt)         : {len(data['tokens']):>8,}")
    print(f"    Normalized (T_N.txt)   : {len(data['tokens_norm']):>8,}")
    print(f"    Vocabulary (V.txt)     : {len(data['vocab']):>8,}")
    print(f"    Norm. vocab (V_N.txt)  : {len(data['vocab_norm']):>8,}")
    print(f"    Sentences  (S.txt)     : {len(data['sentences']):>8,}")

    # Library demos
    print(f"\n{sep}")
    print("  DEMO — NLTK Preprocessing")
    print(sep)
    demo_nltk_preprocessing()

    print(f"\n{sep}")
    print("  DEMO — spaCy Preprocessing")
    print(sep)
    demo_spacy_preprocessing()

    print(f"\n{sep}")
    print("  DEMO — TextBlob Preprocessing")
    print(sep)
    demo_textblob_preprocessing()

    # ── III. Visualization ────────────────────────────────────────
    print(f"\n{sep}")
    print("  SECTION III — Data Visualization (WordClouds)")
    print(sep)
    generate_all_wordclouds(OUTPUT_DIR)

    # ── IV. Edit Distance ─────────────────────────────────────────
    print(f"\n{sep}")
    print("  SECTION IV — Edit Distance")
    print(sep)

    pairs = [
        ("Algeria", "Algiers"),
        ("information", "informatics"),
        ("university", "universe"),
        ("preprocessing", "processing"),
    ]
    for w1, w2 in pairs:
        print_distance_report(w1, w2)

    # ── Summary ───────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  OUTPUT FILES")
    print(sep)
    for fname in sorted(os.listdir(OUTPUT_DIR)):
        fpath = os.path.join(OUTPUT_DIR, fname)
        size  = os.path.getsize(fpath)
        print(f"  {fname:<30}  {size:>10,} bytes")

    print(f"\n  ✓ TP1 complete.\n")


if __name__ == "__main__":
    main()