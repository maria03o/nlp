"""
╔══════════════════════════════════════════════════════════════════╗
║   TALN — TP N°4 : Text Classification (Part 1)                  ║
║   USTHB · Master 2 SII · 2025/2026                              ║
║   Instructor: I. KHENNAK                                        ║
╚══════════════════════════════════════════════════════════════════╝

Naive Bayes Classifier for Text Classification

Data layout (put next to this script):
    All-in-many/
        Article_1_Volume_18.txt       ← article text (title + abstract)
        Article_2_Volume_18.txt
        ...
    All-in-many_classification/
        Article_1_Volume_18.txt       ← contains label number: 1 / 2 / 3 / 4
        Article_2_Volume_18.txt
        ...

Classes:
    1 → Metaheuristics
    2 → Machine & Deep Learning
    3 → Combination of Metaheuristics & Machine/Deep Learning
    4 → Others

Sections:
    A. Visualization  — article numbers + labels
    B. Training       — estimate P(c) and P(wi|c)
    C. Testing        — classify a test article

Run:
    python tp4_naive_bayes.py
"""

import os
import re
import math
from collections import Counter, defaultdict

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer
from nltk.tokenize import RegexpTokenizer

nltk.download('stopwords', quiet=True)
nltk.download('punkt',     quiet=True)

# ==============================================================================
# CONSTANTS
# ==============================================================================

ARTICLES_DIR        = "All-in-many"
LABELS_DIR          = "All-in-many_classification"

CLASS_NAMES = {
    1: "Metaheuristics",
    2: "Machine & Deep Learning",
    3: "Combination of Metaheuristics & Machine/Deep Learning",
    4: "Others",
}

STOP_WORDS = set(stopwords.words('english'))
STOP_WORDS.update({"<s>", "</s>", "title", "abstract"})   # TP note

STEMMERS = {
    "none":      None,
    "porter":    PorterStemmer(),
    "lancaster": LancasterStemmer(),
    "snowball":  SnowballStemmer("english"),
}

TOKENIZER = RegexpTokenizer(r'[A-Za-z]+')


# ==============================================================================
# DATA LOADING
# ==============================================================================

def load_dataset(articles_dir=ARTICLES_DIR, labels_dir=LABELS_DIR):
    """
    Load all articles and their class labels.

    Returns
    -------
    list[dict]  each dict has keys:
        'id'      : int     article number
        'name'    : str     filename stem
        'text'    : str     raw article text
        'label'   : int     class label (1–4)
        'class'   : str     class name
    """
    if not os.path.exists(articles_dir):
        raise FileNotFoundError(
            "Folder '%s' not found.\n"
            "Place All-in-many/ and All-in-many_classification/ "
            "next to this script." % articles_dir
        )

    dataset = []
    filenames = sorted(
        f for f in os.listdir(articles_dir) if f.endswith(".txt")
    )

    for fname in filenames:
        art_path   = os.path.join(articles_dir, fname)
        label_path = os.path.join(labels_dir,   fname)

        # Read article text
        try:
            with open(art_path, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception as e:
            print("  ⚠ Cannot read %s: %s" % (art_path, e))
            continue

        # Read label
        label = None
        if os.path.exists(label_path):
            try:
                with open(label_path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    # Label file may contain just the number, or "1", "Class 1", etc.
                    numbers = re.findall(r'\d+', content)
                    if numbers:
                        label = int(numbers[0])
            except Exception as e:
                print("  ⚠ Cannot read label %s: %s" % (label_path, e))

        # Extract article number from filename  Article_N_Volume_18.txt
        num_match = re.search(r'Article_(\d+)', fname)
        art_id    = int(num_match.group(1)) if num_match else len(dataset) + 1

        dataset.append({
            'id':    art_id,
            'name':  fname,
            'text':  text,
            'label': label,
            'class': CLASS_NAMES.get(label, "Unknown") if label else "Unknown",
        })

    print("  ✓ Loaded %d articles" % len(dataset))
    return sorted(dataset, key=lambda x: x['id'])


# ==============================================================================
# PREPROCESSING
# ==============================================================================

def preprocess(text, stemmer_name="none", remove_stopwords=True):
    """
    Tokenize, lowercase, remove stop words, optionally stem.

    Per TP note: remove <s>, </s>, and stop words from training set.

    Returns list[str]
    """
    stemmer = STEMMERS.get(stemmer_name)
    tokens  = TOKENIZER.tokenize(text.lower())

    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]

    if stemmer:
        tokens = [stemmer.stem(t) for t in tokens]

    return tokens


# ==============================================================================
# SECTION A — VISUALIZATION
# ==============================================================================

def display_article_labels(dataset, volume=18):
    """
    Print article number, label number, and label name — matches TP screenshot.
    """
    print("\n  +%s+" % ("-" * 62))
    print("  |  Volume %d — Article Labels%-33s|" % (volume, ""))
    print("  +%s+%s+%s+" % ("-"*12, "-"*12, "-"*36))
    print("  | %10s | %10s | %-34s |" % ("N° Article", "N° Label", "Label"))
    print("  +%s+%s+%s+" % ("-"*12, "-"*12, "-"*36))

    class_counts = Counter()
    for art in dataset:
        lbl  = art['label'] if art['label'] else "?"
        name = art['class']
        print("  | %10d | %10s | %-34s |" % (art['id'], lbl, name))
        if art['label']:
            class_counts[art['label']] += 1

    print("  +%s+%s+%s+" % ("-"*12, "-"*12, "-"*36))
    print("\n  Class distribution:")
    for cls_id in sorted(class_counts):
        print("    Class %d (%s): %d articles" % (
            cls_id, CLASS_NAMES[cls_id], class_counts[cls_id]))
    print("    Total: %d articles" % sum(class_counts.values()))


# ==============================================================================
# SECTION B — TRAINING  (estimate P(c) and P(wi|c))
# ==============================================================================

class NaiveBayesClassifier:
    """
    Multinomial Naive Bayes text classifier.

    Formulas (from TP):
        P(c)      = Nc / N
        P(wi|c)   = (count(wi, c) + 1) / (sum_w count(w, c) + |V|)
                    ← Laplace (add-1) smoothing

        c* = argmax_c  P(c) * prod_i P(wi|c)
           = argmax_c  log P(c) + sum_i log P(wi|c)   (log-space)
    """

    def __init__(self, stemmer_name="none"):
        self.stemmer_name   = stemmer_name
        self.classes        = {}          # {label: class_name}
        self.prior          = {}          # {label: P(c)}
        self.word_counts    = defaultdict(Counter)  # {label: {word: count}}
        self.class_totals   = defaultdict(int)      # {label: total word count}
        self.vocab          = set()
        self.log_prior      = {}
        self.log_likelihood = defaultdict(dict)     # {label: {word: log P(wi|c)}}
        self._trained       = False

    def fit(self, dataset):
        """
        Train on the dataset.

        Parameters
        ----------
        dataset : list[dict]  from load_dataset()
        """
        N      = len([d for d in dataset if d['label']])
        counts = Counter(d['label'] for d in dataset if d['label'])

        # P(c) = Nc / N
        self.prior = {c: counts[c] / N for c in counts}
        self.classes = {c: CLASS_NAMES[c] for c in counts}

        # Collect word counts per class
        for art in dataset:
            if not art['label']:
                continue
            tokens = preprocess(art['text'], self.stemmer_name)
            self.vocab.update(tokens)
            self.word_counts[art['label']].update(tokens)
            self.class_totals[art['label']] += len(tokens)

        V = len(self.vocab)

        # P(wi|c) with Laplace smoothing
        # P(wi|c) = (count(wi,c) + 1) / (total_words_in_c + |V|)
        for label in self.classes:
            denom = self.class_totals[label] + V
            self.log_prior[label] = math.log10(self.prior[label])
            for word in self.vocab:
                count = self.word_counts[label].get(word, 0)
                self.log_likelihood[label][word] = math.log10((count + 1) / denom)

        self._trained = True
        return self

    def predict(self, text):
        """
        Classify a single document.

        Returns
        -------
        tuple  (best_label, scores_dict)
            best_label  : int    predicted class
            scores      : dict   {label: log_score}
        """
        if not self._trained:
            raise RuntimeError("Call fit() before predict().")

        tokens = preprocess(text, self.stemmer_name)
        V      = len(self.vocab)

        scores = {}
        for label in self.classes:
            # log P(c) + sum log P(wi|c)
            score = self.log_prior[label]
            denom = self.class_totals[label] + V
            for word in tokens:
                if word in self.log_likelihood[label]:
                    score += self.log_likelihood[label][word]
                else:
                    # OOV word — Laplace gives 1/denom
                    score += math.log10(1 / denom)
            scores[label] = score

        best = max(scores, key=scores.get)
        return best, scores

    def p_word_given_class(self, word):
        """
        Return P(word|c) for all classes — for display like TP screenshot.
        """
        V = len(self.vocab)
        result = {}
        for label in self.classes:
            denom = self.class_totals[label] + V
            count = self.word_counts[label].get(word, 0)
            result[label] = (count + 1) / denom
        return result


# ==============================================================================
# DISPLAY HELPERS
# ==============================================================================

def display_class_priors(model):
    """Print P(c) for all classes — matches TP screenshot."""
    print("\n  Estimating class probabilities P(c)")
    print("  +%s+" % ("-" * 70))
    print("  | %18s | %18s | %18s | %18s |" % (
        "1st Class", "2nd Class", "3rd Class", "4th Class"))
    print("  +%s+" % ("-" * 70))
    row = ""
    for label in sorted(model.classes):
        row += "  %18.4f |" % model.prior.get(label, 0)
    print("  |" + row)
    print("  +%s+" % ("-" * 70))


def display_word_probabilities(model, top_words=None, n=10):
    """
    Print P(wi|c) table for top words — matches TP screenshot.
    If top_words is None, uses the most frequent words across all classes.
    """
    if top_words is None:
        # Pick top n most frequent words overall
        all_counts = Counter()
        for label in model.classes:
            all_counts.update(model.word_counts[label])
        top_words = [w for w, _ in all_counts.most_common(n)]

    print("\n  Estimating conditional probabilities P(w|c)")
    print("  +%s+%s+%s+%s+%s+" % ("-"*18, "-"*12, "-"*12, "-"*12, "-"*12))
    print("  | %-16s | %10s | %10s | %10s | %10s |" % (
        "P(w|c)", "1st Class", "2nd Class", "3rd Class", "4th Class"))
    print("  +%s+%s+%s+%s+%s+" % ("-"*18, "-"*12, "-"*12, "-"*12, "-"*12))

    for word in top_words:
        probs = model.p_word_given_class(word)
        row = "  | %-16s |" % word[:16]
        for label in sorted(model.classes):
            row += " %10.4f |" % probs.get(label, 0)
        print(row)

    print("  +%s+%s+%s+%s+%s+" % ("-"*18, "-"*12, "-"*12, "-"*12, "-"*12))
    print("  Vocabulary size: %d" % len(model.vocab))


def display_prediction(art, best_label, scores, model):
    """Print classification result for a test article."""
    print("\n  +%s+" % ("-" * 62))
    print("  |  Test Article #%-45s|" % art['id'])
    print("  |  True class  : %-45s|" % art['class'])
    print("  |  Predicted   : %-45s|" % CLASS_NAMES.get(best_label, "?"))
    correct = "✅ CORRECT" if best_label == art['label'] else "❌ WRONG"
    print("  |  Result      : %-45s|" % correct)
    print("  +%s+%s+%s+" % ("-"*30, "-"*12, "-"*18))
    print("  | %-28s | %10s | %18s |" % ("Class", "Label", "log P(c|d)"))
    print("  +%s+%s+%s+" % ("-"*30, "-"*12, "-"*18))
    for label in sorted(scores):
        marker = " ◀" if label == best_label else ""
        print("  | %-28s | %10d | %18.6f |%s" % (
            CLASS_NAMES[label], label, scores[label], marker))
    print("  +%s+%s+%s+" % ("-"*30, "-"*12, "-"*18))


def evaluate(model, test_set):
    """Evaluate classifier on a test set and print accuracy report."""
    correct = 0
    total   = 0
    confusion = defaultdict(Counter)   # confusion[true][pred]

    results = []
    for art in test_set:
        if not art['label']:
            continue
        pred, scores = model.predict(art['text'])
        confusion[art['label']][pred] += 1
        if pred == art['label']:
            correct += 1
        total += 1
        results.append((art, pred, scores))

    acc = correct / total if total > 0 else 0

    print("\n  +%s+" % ("-" * 44))
    print("  |  Evaluation Results%-24s|" % "")
    print("  +%s+%s+" % ("-"*30, "-"*12))
    print("  | %-28s | %10s |" % ("Metric", "Value"))
    print("  +%s+%s+" % ("-"*30, "-"*12))
    print("  | %-28s | %10d |" % ("Total test articles", total))
    print("  | %-28s | %10d |" % ("Correct predictions", correct))
    print("  | %-28s | %10.4f |" % ("Accuracy", acc))
    print("  +%s+%s+" % ("-"*30, "-"*12))

    # Confusion matrix
    labels = sorted(model.classes.keys())
    print("\n  Confusion Matrix (rows=True, cols=Predicted):")
    header = "  %10s |" % "True\Pred"
    for l in labels:
        header += " %8s |" % ("C%d" % l)
    print(header)
    print("  " + "-" * (12 + 11 * len(labels)))
    for true in labels:
        row = "  %10s |" % ("C%d" % true)
        for pred in labels:
            row += " %8d |" % confusion[true].get(pred, 0)
        print(row)

    return results, acc


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    SEP = "=" * 62

    # ── Configuration ─────────────────────────────────────────────
    STEMMER      = "none"      # 'none' | 'porter' | 'lancaster' | 'snowball'
    NORMALIZE    = False       # set True to apply stemmer
    TEST_ARTICLE = 1           # article number to test (like TP screenshot)
    TRAIN_RATIO  = 0.8         # 80% train, 20% test

    if NORMALIZE:
        stemmer_name = STEMMER
    else:
        stemmer_name = "none"

    # ── Load data ─────────────────────────────────────────────────
    print("\n" + SEP)
    print("  Loading dataset...")
    print(SEP)

    try:
        dataset = load_dataset()
    except FileNotFoundError as e:
        print("\n  ERROR:", e)
        return

    # ══ A. VISUALIZATION ═════════════════════════════════════════
    print("\n" + SEP)
    print("  SECTION A — Article Labels (Volume 18)")
    print(SEP)
    display_article_labels(dataset)

    # ── Train / test split ────────────────────────────────────────
    # Use all labeled articles for training (TP uses all 117 for training)
    labeled = [d for d in dataset if d['label']]
    n_train  = int(len(labeled) * TRAIN_RATIO)
    train_set = labeled[:n_train]
    test_set  = labeled[n_train:]

    print("\n  Split: %d train / %d test" % (len(train_set), len(test_set)))

    # ══ B. TRAINING ══════════════════════════════════════════════
    print("\n" + SEP)
    print("  SECTION B — Training: Estimating P(c) and P(wi|c)")
    print(SEP)
    print("  Stemmer: %s" % stemmer_name)

    model = NaiveBayesClassifier(stemmer_name=stemmer_name)
    model.fit(train_set)

    display_class_priors(model)

    # Show P(wi|c) for the top words (matches TP screenshot)
    key_words = ["optimization", "algorithm", "algorithms",
                 "performance", "proposed", "learning",
                 "deep", "network", "swarm", "feature"]
    display_word_probabilities(model, top_words=key_words, n=10)

    # ══ C. TESTING ═══════════════════════════════════════════════
    print("\n" + SEP)
    print("  SECTION C — Testing: Classify Test Articles")
    print(SEP)

    # Test single article (like TP screenshot: Test article n°: 1)
    test_art = next((d for d in dataset if d['id'] == TEST_ARTICLE), None)
    if test_art:
        print("\n  Single article test (Article #%d):" % TEST_ARTICLE)
        pred, scores = model.predict(test_art['text'])
        display_prediction(test_art, pred, scores, model)
    else:
        print("  ⚠ Article #%d not found." % TEST_ARTICLE)

    # Evaluate on test set
    if test_set:
        print("\n  Full test set evaluation:")
        results, acc = evaluate(model, test_set)

        # Show individual predictions
        print("\n  Individual predictions:")
        print("  +%s+%s+%s+%s+" % ("-"*10, "-"*30, "-"*30, "-"*10))
        print("  | %8s | %-28s | %-28s | %8s |" % (
            "Article", "True Class", "Predicted Class", "Correct"))
        print("  +%s+%s+%s+%s+" % ("-"*10, "-"*30, "-"*30, "-"*10))
        for art, pred, _ in results:
            ok = "✅" if pred == art['label'] else "❌"
            print("  | %8d | %-28s | %-28s | %8s |" % (
                art['id'],
                art['class'][:28],
                CLASS_NAMES.get(pred, "?")[:28],
                ok,
            ))
        print("  +%s+%s+%s+%s+" % ("-"*10, "-"*30, "-"*30, "-"*10))

    # ── Stemmer comparison ────────────────────────────────────────
    if test_set:
        print("\n" + SEP)
        print("  STEMMER COMPARISON — Accuracy per stemmer")
        print(SEP)
        print("\n  %-14s  %10s  %12s  %10s" % ("Stemmer", "Vocab", "Train docs", "Accuracy"))
        print("  " + "-" * 52)
        for sname in ["none", "porter", "lancaster", "snowball"]:
            m = NaiveBayesClassifier(stemmer_name=sname).fit(train_set)
            correct = sum(
                1 for art in test_set
                if art['label'] and m.predict(art['text'])[0] == art['label']
            )
            total_t = sum(1 for art in test_set if art['label'])
            acc_s   = correct / total_t if total_t > 0 else 0
            print("  %-14s  %10d  %12d  %10.4f" % (
                sname, len(m.vocab), len(train_set), acc_s))

    print("\n  Done.\n")


if __name__ == "__main__":
    main()