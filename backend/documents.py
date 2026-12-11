"""
Tech industry knowledge base — founders, companies, products, investments.
Designed to show GraphRAG's multi-hop advantage over Vector RAG.

Good test queries:
  - "Which company did the Tesla founder also co-found that works on AI?"
  - "Who invested in OpenAI and what other AI companies did they fund?"
  - "What product connects Google to the creator of Gmail?"
  - "Which founder left Microsoft to start a competing search engine?"
  - "How is Sam Altman connected to Y Combinator and OpenAI?"
"""

# Critical triples that MUST be in the graph for multi-hop queries to work.
# These are injected directly during build so LLM extraction failures can't break them.
GUARANTEED_TRIPLES = [
    # doc1 — Elon Musk
    {"source": "Elon Musk",        "relation": "CO_FOUNDED",   "target": "PayPal",                "doc_id": "doc1"},
    {"source": "Elon Musk",        "relation": "FOUNDED",      "target": "SpaceX",                "doc_id": "doc1"},
    {"source": "Elon Musk",        "relation": "CO_FOUNDED",   "target": "Tesla",                 "doc_id": "doc1"},
    {"source": "Elon Musk",        "relation": "CO_FOUNDED",   "target": "OpenAI",                "doc_id": "doc1"},
    {"source": "Elon Musk",        "relation": "FOUNDED",      "target": "xAI",                   "doc_id": "doc1"},
    # doc2 — Sam Altman
    {"source": "Sam Altman",       "relation": "CEO_OF",       "target": "OpenAI",                "doc_id": "doc2"},
    {"source": "Sam Altman",       "relation": "CO_FOUNDED",   "target": "OpenAI",                "doc_id": "doc2"},
    {"source": "Peter Thiel",      "relation": "INVESTED_IN",  "target": "OpenAI",                "doc_id": "doc2"},
    {"source": "OpenAI",           "relation": "DEVELOPED",    "target": "ChatGPT",               "doc_id": "doc2"},
    # doc4 — Google / DeepMind (critical for AlphaFold→Palantir path)
    {"source": "DeepMind",         "relation": "CO_FOUNDED_BY","target": "Mustafa Suleyman",      "doc_id": "doc4"},
    {"source": "DeepMind",         "relation": "DEVELOPED",    "target": "AlphaFold",             "doc_id": "doc4"},
    {"source": "DeepMind",         "relation": "DEVELOPED",    "target": "AlphaGo",               "doc_id": "doc4"},
    {"source": "Google",           "relation": "ACQUIRED",     "target": "DeepMind",              "doc_id": "doc4"},
    {"source": "Mustafa Suleyman", "relation": "LEFT",         "target": "DeepMind",              "doc_id": "doc4"},
    {"source": "Mustafa Suleyman", "relation": "CO_FOUNDED",   "target": "Inflection AI",         "doc_id": "doc4"},
    # doc5 — Microsoft
    {"source": "Microsoft",        "relation": "INVESTED_IN",  "target": "OpenAI",                "doc_id": "doc5"},
    {"source": "Microsoft",        "relation": "INTEGRATED",   "target": "Bing",                  "doc_id": "doc5"},
    {"source": "OpenAI",           "relation": "POWERS",       "target": "Bing",                  "doc_id": "doc5"},
    {"source": "Microsoft",        "relation": "HIRED",        "target": "Mustafa Suleyman",      "doc_id": "doc5"},
    # doc6 — Peter Thiel / Palantir (critical for AlphaFold→Palantir path)
    {"source": "Peter Thiel",      "relation": "CO_FOUNDED",   "target": "PayPal",                "doc_id": "doc6"},
    {"source": "Peter Thiel",      "relation": "CO_FOUNDED",   "target": "Palantir Technologies", "doc_id": "doc6"},
    {"source": "Peter Thiel",      "relation": "FOUNDED",      "target": "Founders Fund",         "doc_id": "doc6"},
    {"source": "Peter Thiel",      "relation": "INVESTED_IN",  "target": "Facebook",              "doc_id": "doc6"},
    {"source": "Peter Thiel",      "relation": "RUNS",         "target": "Thiel Fellowship",      "doc_id": "doc6"},
    {"source": "Alex Karp",        "relation": "CO_FOUNDED",   "target": "Palantir Technologies", "doc_id": "doc6"},
    # doc7 — Reid Hoffman / LinkedIn (critical for AlphaFold→Palantir path)
    {"source": "Reid Hoffman",     "relation": "CO_FOUNDED",   "target": "LinkedIn",              "doc_id": "doc7"},
    {"source": "Reid Hoffman",     "relation": "WORKED_AT",    "target": "PayPal",                "doc_id": "doc7"},
    {"source": "Reid Hoffman",     "relation": "CO_FOUNDED",   "target": "Inflection AI",         "doc_id": "doc7"},
    {"source": "Mustafa Suleyman", "relation": "CO_FOUNDED",   "target": "Inflection AI",         "doc_id": "doc7"},
    {"source": "Microsoft",        "relation": "ACQUIRED",     "target": "LinkedIn",              "doc_id": "doc7"},
    {"source": "Reid Hoffman",     "relation": "INVESTED_IN",  "target": "OpenAI",                "doc_id": "doc7"},
    # doc8 — Anthropic
    {"source": "Dario Amodei",     "relation": "CO_FOUNDED",   "target": "Anthropic",             "doc_id": "doc8"},
    {"source": "Dario Amodei",     "relation": "LEFT",         "target": "OpenAI",                "doc_id": "doc8"},
    {"source": "Google",           "relation": "INVESTED_IN",  "target": "Anthropic",             "doc_id": "doc8"},
    {"source": "Amazon",           "relation": "INVESTED_IN",  "target": "Anthropic",             "doc_id": "doc8"},
]

DOCUMENTS = [
    {
        "id": "doc1",
        "title": "Elon Musk",
        "text": (
            "Elon Musk was born in South Africa in 1971. He co-founded Zip2 and later sold it to Compaq. "
            "Musk co-founded PayPal, which was acquired by eBay in 2002 for 1.5 billion dollars. "
            "He founded SpaceX in 2002 to reduce space transportation costs. "
            "Musk co-founded Tesla in 2003 along with Martin Eberhard. "
            "He co-founded OpenAI in 2015 with Sam Altman and Greg Brockman, providing early funding. "
            "Musk later left the OpenAI board in 2018 citing conflicts of interest. "
            "He acquired Twitter in 2022 and rebranded it to X. "
            "Musk founded xAI in 2023 to compete with OpenAI, releasing the Grok AI assistant."
        ),
    },
    {
        "id": "doc2",
        "title": "Sam Altman",
        "text": (
            "Sam Altman was born in 1985 in Chicago. "
            "He founded Loopt, a location-sharing startup, in 2005. "
            "Altman became president of Y Combinator in 2014, succeeding Paul Graham. "
            "Y Combinator funded companies like Airbnb, Dropbox, Stripe, and Reddit. "
            "Altman co-founded OpenAI in 2015 alongside Elon Musk and Greg Brockman, with initial funding from Peter Thiel. "
            "He became CEO of OpenAI in 2019. "
            "OpenAI released GPT-3 in 2020, GPT-4 in 2023, and ChatGPT which reached 100 million users in two months. "
            "Altman was briefly fired by the OpenAI board in November 2023 but reinstated within days after employee revolt."
        ),
    },
    {
        "id": "doc3",
        "title": "OpenAI",
        "text": (
            "OpenAI was founded in 2015 as a non-profit AI safety company in San Francisco. "
            "Its co-founders include Sam Altman, Elon Musk, Greg Brockman, Ilya Sutskever, and Wojciech Zaremba. "
            "Microsoft invested one billion dollars in OpenAI in 2019 and later invested ten billion dollars in 2023. "
            "OpenAI transitioned to a capped-profit structure to attract more investment. "
            "The company developed the GPT series of large language models. "
            "ChatGPT, launched in November 2022, became the fastest-growing consumer app in history. "
            "OpenAI also created DALL-E for image generation and Codex which powers GitHub Copilot. "
            "Ilya Sutskever, OpenAI's chief scientist, left in 2024 to found Safe Superintelligence Inc."
        ),
    },
    {
        "id": "doc4",
        "title": "Google and DeepMind",
        "text": (
            "Google was founded in 1998 by Larry Page and Sergey Brin at Stanford University. "
            "Google acquired DeepMind in 2014 for approximately 500 million dollars. "
            "DeepMind was founded by Demis Hassabis, Shane Legg, and Mustafa Suleyman in London in 2010. "
            "DeepMind created AlphaGo, which defeated world Go champion Lee Sedol in 2016. "
            "DeepMind later developed AlphaFold, which solved the protein folding problem in 2020. "
            "Mustafa Suleyman left DeepMind and co-founded Inflection AI with Reid Hoffman. "
            "Microsoft later hired Mustafa Suleyman to lead Microsoft AI division in 2024. "
            "Google also developed the Transformer architecture, which is the foundation of all modern large language models including GPT."
        ),
    },
    {
        "id": "doc5",
        "title": "Microsoft and AI",
        "text": (
            "Microsoft was founded by Bill Gates and Paul Allen in 1975. "
            "Satya Nadella became CEO of Microsoft in 2014, succeeding Steve Ballmer. "
            "Under Nadella, Microsoft invested heavily in cloud computing through Azure. "
            "Microsoft invested one billion dollars in OpenAI in 2019 and ten billion dollars in 2023. "
            "Microsoft integrated OpenAI's GPT-4 into Bing search engine and launched Copilot AI assistant. "
            "GitHub Copilot, powered by OpenAI Codex, was launched in 2021. "
            "Microsoft hired Mustafa Suleyman from Inflection AI to lead Microsoft AI in 2024. "
            "Bill Gates left Microsoft's board in 2020 to focus on the Bill and Melinda Gates Foundation."
        ),
    },
    {
        "id": "doc6",
        "title": "Peter Thiel and Palantir",
        "text": (
            "Peter Thiel co-founded PayPal with Elon Musk and Max Levchin in 1998. "
            "After eBay acquired PayPal, Thiel used the proceeds to found Clarium Capital. "
            "Thiel was the first outside investor in Facebook, investing 500 thousand dollars in 2004. "
            "He co-founded Palantir Technologies in 2003 with Alex Karp, focused on data analytics for governments. "
            "Thiel founded Founders Fund, which invested in SpaceX, Airbnb, and Lyft. "
            "He provided early funding to OpenAI when it was co-founded by Sam Altman and Elon Musk. "
            "Thiel is known for the Thiel Fellowship, which pays students 100 thousand dollars to drop out of college and start companies."
        ),
    },
    {
        "id": "doc7",
        "title": "Reid Hoffman and LinkedIn",
        "text": (
            "Reid Hoffman co-founded LinkedIn in 2002, which Microsoft acquired for 26 billion dollars in 2016. "
            "Hoffman was an early employee and executive vice president at PayPal before it was acquired by eBay. "
            "He became a partner at Greylock Partners, investing in companies like Airbnb, Dropbox, and Facebook. "
            "Hoffman co-founded Inflection AI with Mustafa Suleyman in 2022, raising 1.3 billion dollars. "
            "Microsoft hired Mustafa Suleyman from Inflection AI and provided funding to Inflection AI in 2024. "
            "Hoffman was an early backer of OpenAI and served on its board. "
            "He also co-founded and invested in numerous AI startups through Greylock."
        ),
    },
    {
        "id": "doc8",
        "title": "Anthropic and AI Safety",
        "text": (
            "Anthropic was founded in 2021 by Dario Amodei and Daniela Amodei, who left OpenAI along with several colleagues. "
            "Dario Amodei was previously VP of Research at OpenAI. "
            "Anthropic focuses on AI safety research and developed the Claude AI assistant. "
            "Google invested approximately 300 million dollars in Anthropic in 2023. "
            "Amazon invested up to four billion dollars in Anthropic in 2023, making it Amazon's largest investment ever. "
            "Anthropic developed Constitutional AI, a technique to make AI systems more aligned with human values. "
            "Ilya Sutskever, who left OpenAI in 2024, founded Safe Superintelligence Inc focused on AI safety, similar to Anthropic's mission."
        ),
    },
]
