"""Clean news text and turn words into numbers."""
import re

MAX_WORDS = 400
PAD, UNKNOWN = 0, 1

# Words that give away which website an article came from. If they stay in,
# the model learns the website's name instead of how the article is written.
SOURCE_WORDS = re.compile(
    r"\b(reuters|breitbart|infowars|21st century wire|21wire|new york times|nyt|the times|washington post|"
    r"cnn|fox news|getty images?|getty|featured image|image via|images? credit|photo by|via|screenshot|screen capture|"
    r"video|watch|pic twitter com|twitter com|facebook|twitter|read more|comments?|share this|advertisement)\b")
LINKS = re.compile(r"https?://\S+|www\.\S+|\S+\.(?:com|org|net)\S*|@\w+")
DATELINE = re.compile(r"^.{0,60}?\(reuters\)\s*-?\s*", re.S)
WORD = re.compile(r"[a-z]+")


def words(text):
    text = DATELINE.sub("", str(text).lower().strip())
    text = LINKS.sub(" ", text)
    text = " ".join(WORD.findall(text))
    return SOURCE_WORDS.sub(" ", text).split()


def encode(word_list, vocabulary):
    ids = [vocabulary.get(w, UNKNOWN) for w in word_list[:MAX_WORDS]]
    return ids + [PAD] * (MAX_WORDS - len(ids))
