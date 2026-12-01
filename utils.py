import spacy
import numpy as np

nlp = spacy.load("en_core_web_sm")

def tokenize_and_lemmetize(text: str) -> list:
    doc = nlp(text.lower())
    return [token.lemma_ for token in doc if not token.is_punct]

def bag_of_words(tokenized_sentence: list, vocabulary: list):
    """
    Creates an array determining similarity between tokenized sentence and vocabulary.

    Creates a numpy array of zeros for every word in Vocabulary. If tokenized sentence contains a word in vocabulary, the associated zero is changed to a one. For best results, all the entries in both parameter lists should be in lemmetized form.

    Params:
        Tokenized sentence
        Vocabulary

    Returns:
        Array of zeros and ones
    """
    bag = np.zeros(len(vocabulary), dtype=np.float32)
    for i, word in enumerate(vocabulary):
        if word in tokenized_sentence: # I should make some kind of note somewhere in documentation that vocabulary should be a tokenized and lemmetized list of words
            bag[i] = 1
    return bag
