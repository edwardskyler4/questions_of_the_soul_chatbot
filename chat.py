import json
import random
import torch
from utils import tokenize_and_lemmetize, bag_of_words
from model import IntentClassifier

generic_responses = [
    {
        "content": "5 Yea, I know that ye know that in the body he shall show himself unto those at Jerusalem, from whence we came; for it is expedient that it should be among them; for it behooveth the great Creator that he suffereth himself to become subject unto man in the flesh, and die for all men, that all men might become subject unto him.",
        "reference": "2 Nephi 9:5",
        "link": "https://www.churchofjesuschrist.org/study/scriptures/bofm/2-ne/9?lang=eng&id=p5#p5"
    },
    {
        "content": "17 And it came to pass after I, Nephi, having heard all the words of my father, concerning the things which he saw in a vision, and also the things which he spake by the power of the Holy Ghost, which power he received by faith on the Son of God—and the Son of God was the Messiah who should come—I, Nephi, was desirous also that I might see, and hear, and know of these things, by the power of the Holy Ghost, which is the gift of God unto all those who diligently seek him, as well in times of old as in the time that he should manifest himself unto the children of men.\n  18 For he is the same yesterday, today, and forever; and the way is prepared for all men from the foundation of the world, if they repent and come unto him.\n  19 For he that diligently seeketh shall find; and the mysteries of God shall be unfolded unto them, by the power of the Holy Ghost, as well in these times as in times of old, and as well in times of old as in times to come; wherefore, the course of the Lord is one eternal round.",
        "reference": "1 Nephi 10:17-19",
        "link": "https://www.churchofjesuschrist.org/study/scriptures/bofm/1-ne/10?lang=eng&id=p17#p17"
    }
]

with open('intents.json', 'r') as f:
    intents = json.load(f)

data = torch.load("chatbot_model.pth")
all_words = data["all_words"]
tags = data["tags"]

model = IntentClassifier(data["input_size"], data["hidden_size"], data["output_size"])
model.load_state_dict(data["model_state"])
model.eval()

bot_name = "Finder"
print(f"{bot_name}: Welcome. The Savior often used scriptures to answer people's questions and concerns. This is a chatbot that will help you find scriptures relating to your questions and concerns. Remember that in all cases, the guidance of the Spirit and revelation from your Heavenly Father will be what helps you most.\n\nType 'quit' to exit.")

while True:
    sentence = input("\nYou: ")
    if sentence.lower() == "quit":
        break

    tokens = tokenize_and_lemmetize(sentence)
    X = bag_of_words(tokens, all_words)
    X = torch.from_numpy(X).unsqueeze(0)

    output = model(X)
    probs = torch.softmax(output, dim=1)
    prob, predicted = torch.max(probs, dim=1)

    tag = tags[predicted.item()]

    response = random.choice(generic_responses)

    if prob.item() >= 0.75:
        for intent in intents["intents"]:
            if tag == intent["tag"]:
                response = random.choice(intent["responses"])
    else:
        print(f"{bot_name}: I don't have an answer for that. While finding scriptures through a chatbot can be helpful in understanding God and His plan, sometimes we need to find answers ourselves through personal revelation. Personal revelation can give us answers to our specific challenges that we can't find anywhere else.\n")

    print(f"""{bot_name}: It is written that...
    {response["content"]}

    {response["reference"]}
    {response["link"]}""")

print(f"{bot_name}: Goodbye!")
