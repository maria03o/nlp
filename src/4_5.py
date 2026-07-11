import math
import nltk
from pathlib import Path
from collections import defaultdict

for resource in ['tokenizers/punkt', 'corpora/stopwords']:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(resource.split('/')[1])

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

tokenizer = nltk.RegexpTokenizer(
    r'(?:[A-Za-z].)+|[A-Za-z]+[-@]\d+(?:.\d+)?|\d+[A-Za-z]+|\d+(?:[.,-]\d+)?%?|\w+(?:[-/]\w+)*|[.!?]+'
)
stemmer = PorterStemmer()

# ==================== TEXT PROCESSING ====================

def tokenize_text(text, normalize=True, remove_stopwords=True, use_stemmer=False):
    if normalize:
        text = text.lower()
    tokens = tokenizer.tokenize(text)
    tokens = [t for t in tokens if t not in ['<s>', '</s>']]
    if remove_stopwords:
        stop_words = set(stopwords.words('english'))
        tokens = [t for t in tokens if t not in stop_words]
    if use_stemmer:
        tokens = [stemmer.stem(t) for t in tokens]
    return tokens

def read_article(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

# ==================== DATA LOADING ====================

def load_training_data():
    training_path = Path("TP/All-in-many")
    training_files = {}
    if training_path.exists():
        for file_path in training_path.iterdir():
            if file_path.is_file():
                try:
                    article_num = int(file_path.stem.split("_")[1])
                    training_files[article_num] = str(file_path)
                except:
                    pass
    return training_files

def load_labels():
    labels_path = Path("TP/All-in-many_classification")
    labels = {}
    class_mapping = {"1": "Metaheuristics", "2": "Machine & Deep Learning",
                     "3": "Combination of Metaheuristics & Machine/Deep Learning", "4": "Others"}
    if labels_path.exists():
        for file_path in labels_path.iterdir():
            if file_path.is_file():
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        label_num = f.read().strip()
                    article_num = int(file_path.stem.split("_")[1])
                    labels[article_num] = class_mapping.get(label_num, label_num)
                except:
                    pass
    return labels

def load_testing_data():
    testing_path = Path("TP/All-in-many_classification_testing")
    testing_files = {}
    testing_labels = {}
    class_mapping = {"1": "Metaheuristics", "2": "Machine & Deep Learning",
                     "3": "Combination of Metaheuristics & Machine/Deep Learning", "4": "Others"}
    if testing_path.exists():
        article_nums = set()
        for f in testing_path.iterdir():
            if f.name.startswith("Article_"):
                try:
                    article_nums.add(int(f.name.split("_")[1]))
                except:
                    pass
        for article_num in sorted(article_nums):
            try:
                text_file = testing_path / f"Article_{article_num}"
                if text_file.exists():
                    with open(text_file, 'r', encoding='utf-8') as f:
                        testing_files[article_num] = f.read().strip()
                label_file = testing_path / f"Article_{article_num}_label"
                if label_file.exists():
                    with open(label_file, 'r', encoding='utf-8') as f:
                        testing_labels[article_num] = class_mapping.get(f.read().strip(), "Unknown")
            except:
                pass
    return testing_files, testing_labels

# ==================== NAIVE BAYES CLASSIFIER ====================

class NaiveBayesClassifier:
    """
    Naive Bayes Text Classifier
    P(c)     = Nc / N
    P(wi|c)  = (count(wi,c) + 1) / (sum_w count(w,c) + |V|)   [Laplace]
    c*       = argmax_c [ log P(c) + sum_i log P(wi|c) ]
    """

    def __init__(self):
        self.class_counts      = defaultdict(int)
        self.class_word_counts = defaultdict(lambda: defaultdict(int))
        self.class_total_words = defaultdict(int)
        self.vocab             = set()
        self.total_docs        = 0
        self.classes           = set()

    def train(self, documents, labels, normalize=True, remove_stopwords=True, use_stemmer=False):
        trained_count = 0
        for article_num, file_path in documents.items():
            if article_num not in labels:
                continue
            try:
                text  = read_article(file_path)
                label = labels[article_num]
                self.classes.add(label)
                self.class_counts[label] += 1
                trained_count += 1

                tokens = tokenize_text(text, normalize=normalize,
                                       remove_stopwords=remove_stopwords,
                                       use_stemmer=use_stemmer)
                self.vocab.update(tokens)
                for token in tokens:
                    self.class_word_counts[label][token] += 1
                    self.class_total_words[label]        += 1
            except:
                pass
        self.total_docs = trained_count

    def get_prior_probability(self, class_label):
        return self.class_counts[class_label] / self.total_docs if self.total_docs else 0

    def get_word_probability(self, word, class_label):
        count  = self.class_word_counts[class_label].get(word, 0)
        total  = self.class_total_words[class_label]
        vocab  = len(self.vocab)
        return (count + 1) / (total + vocab)

    def predict(self, text, normalize=True, remove_stopwords=True, use_stemmer=False):
        tokens = tokenize_text(text, normalize=normalize,
                               remove_stopwords=remove_stopwords,
                               use_stemmer=use_stemmer)
        log_scores = {}
        for class_label in self.classes:
            prior     = self.get_prior_probability(class_label)
            log_score = math.log(prior) if prior > 0 else -math.inf
            for token in tokens:
                wp = self.get_word_probability(token, class_label)
                log_score += math.log(wp) if wp > 0 else -math.inf
            log_scores[class_label] = log_score
        return max(log_scores, key=log_scores.get), log_scores

# ==================== EVALUATE HELPER ====================

def evaluate(classifier, testing_docs, testing_labels, normalize, remove_stopwords, use_stemmer, label):
    correct = 0
    results = []
    for article_num in sorted(testing_docs.keys()):
        predicted, _ = classifier.predict(
            testing_docs[article_num],
            normalize=normalize,
            remove_stopwords=remove_stopwords,
            use_stemmer=use_stemmer
        )
        actual     = testing_labels.get(article_num, "Unknown")
        is_correct = predicted == actual
        if is_correct:
            correct += 1
        results.append((article_num, predicted, actual, is_correct))

    accuracy = correct / len(testing_docs) * 100 if testing_docs else 0
    print(f"\n{'='*60}")
    print(f"CONFIG: {label}")
    print(f"Accuracy: {correct}/{len(testing_docs)} = {accuracy:.2f}%")
    print(f"{'='*60}")
    for article_num, predicted, actual, ok in results:
        status = "✓" if ok else "✗"
        print(f"  [{status}] Article {article_num:3d} | Predicted: {predicted} | Actual: {actual}")
    return accuracy

# ==================== MAIN ====================

if __name__ == "__main__":
    print("Loading data...")
    training_docs              = load_training_data()
    labels                     = load_labels()
    testing_docs, test_labels  = load_testing_data()
    print(f"  Train: {len(training_docs)} docs | Test: {len(testing_docs)} docs")

    # Try all 4 combinations of (train_stemmer, test_stemmer)
    # to find which one gives 56.10%
    configs = [
        # (train_stem, test_stem, description)
        (False, False, "No stemmer on train | No stemmer on test"),
        (True,  True,  "Stemmer on train    | Stemmer on test"),
        (False, True,  "No stemmer on train | Stemmer on test"),
        (True,  False, "Stemmer on train    | No stemmer on test"),
    ]

    for train_stem, test_stem, desc in configs:
        clf = NaiveBayesClassifier()
        clf.train(training_docs, labels,
                  normalize=True, remove_stopwords=True, use_stemmer=train_stem)
        evaluate(clf, testing_docs, test_labels,
                 normalize=True, remove_stopwords=True,
                 use_stemmer=test_stem, label=desc)
        








print('----------------')  # should give optim
from collections import defaultdict
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from pathlib import Path

tokenizer = nltk.RegexpTokenizer(r'(?:[A-Za-z].)+|[A-Za-z]+[-@]\d+(?:.\d+)?|\d+[A-Za-z]+|\d+(?:[.,-]\d+)?%?|\w+(?:[-/]\w+)*|[.!?]+')
porter = PorterStemmer()
STOP_WORDS = set(stopwords.words('english'))

class_word_counts = defaultdict(lambda: defaultdict(int))
class_total = defaultdict(int)
vocab = set()

CLASS_MAP = {"1":"C1","2":"C2","3":"C3","4":"C4"}

for fp in Path("TP/All-in-many").iterdir():
    try:
        num = int(fp.stem.split("_")[1])
        lf = Path("TP/All-in-many_classification") / fp.stem.replace("All-in-many/","")
        # find label file
        for lp in Path("TP/All-in-many_classification").iterdir():
            if int(lp.stem.split("_")[1]) == num:
                label = CLASS_MAP[open(lp).read().strip()]
                text = open(fp, encoding='utf-8').read().lower()
                tokens = tokenizer.tokenize(text)
                tokens = [t for t in tokens if t not in ['<s>','</s>'] and t not in STOP_WORDS]
                tokens = [porter.stem(t) for t in tokens]
                vocab.update(tokens)
                for t in tokens:
                    class_word_counts[label][t] += 1
                    class_total[label] += 1
                break
    except: pass

print(f"Vocab size: {len(vocab)}")
print(f"C1 total words: {class_total['C1']}")
print(f"count(algorithm, C1): {class_word_counts['C1']['algorithm']}")
print(f"count(optim, C1): {class_word_counts['C1']['optim']}")
print(f"P(algorithm|C1) = ({class_word_counts['C1']['algorithm']}+1)/({class_total['C1']}+{len(vocab)}) = {(class_word_counts['C1']['algorithm']+1)/(class_total['C1']+len(vocab)):.7f}")
print(f"P(optim|C1) = ({class_word_counts['C1']['optim']}+1)/({class_total['C1']}+{len(vocab)}) = {(class_word_counts['C1']['optim']+1)/(class_total['C1']+len(vocab)):.7f}")  