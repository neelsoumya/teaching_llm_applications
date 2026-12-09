# Week 1 — Introduction and History of Large Language Models

## Lecture Overview

This first lecture sets the scene. We ask: *what is a language model, why has it become so powerful, and how did we get here?*

[Segue to LLMs](https://neelsoumya.github.io/teaching_llm_applications/materials/week01_intro_and_history.html#part-2-the-deep-learning-revolution-15-mins)

[Why use `dimensionality reduction`](https://cambiotraining.github.io/ml-unsupervised/materials/walkthrough.html) using 📖 book example

- _Recall_ how neural networks work using [backpropagation](https://teaching-neural-network-animation.streamlit.app/)

- _Recall_ neural networks [animation](https://ncase.me/neurons/)

- _Recall_ sigmoid nodes and join them up together to make a network

- [Scanned notes intro LLM](materials/scanned_notes_intro_LLM.pdf)

- [Polished notes intro to LLM](materials/intro_LLM_notes_latex.pdf)

- Framing the evolution of LLMs as a transition from the rigid, rules-based world of Good Old-Fashioned AI (GOFAI) to the fluid, pattern-matching world of deep learning gives students the perfect historical and technical context.

Just a quick, gentle correction on the vector math before you present it: the famous analogy formula is actually $\vec{w}_{king} - \vec{w}_{man} + \vec{w}_{woman} \approx \vec{w}_{queen}$, but you have the exact right idea!



---

## 2-Hour Lecture Timeline

| Time (Mins) | Topic | Key Concepts |
| --- | --- | --- |
| 00 - 15 | **The Limits of Symbolic AI** | GOFAI, syntax vs. semantics, the scaling problem. |
| 15 - 30 | **The Deep Learning Revolution** | Connectionism, massive text associations, learning without explicit rules. |
| 30 - 60 | **Embeddings & Vector Spaces** | 3Blue1Brown visual concepts, high-dimensional arrays. |
| 60 - 80 | **Semantic Mathematics** | Vector arithmetic, how meaning is encoded in distance. |
| 80 - 120 | **Python Practical Session** | Hands-on with word vectors using Gensim. |

---

## Detailed Lesson Plan

### Part 1: The Limits of Symbolic AI (15 Mins)

* **The Premise:** Start by explaining that early AI researchers believed language was purely symbolic. They thought if they could just hardcode enough grammar rules and dictionary definitions, a computer could "understand" language.
* **The Roadblock:** Explain why this failed. Human language is messy, highly contextual, and full of idioms, sarcasm, and evolving slang.
* **The Takeaway:** Hardcoding syntactic rules simply did not scale. You cannot write a rule for every conceivable way a human might phrase a thought.

### Part 2: The Deep Learning Revolution (15 Mins)

* **The Paradigm Shift:** Introduce the pivot from *instructing* computers on the rules of language to *showing* them vast amounts of text and letting them figure out the associations themselves.
* **Context is Everything:** Explain the foundational linguistic theory by J.R. Firth: *"You shall know a word by the company it keeps."* Deep learning models look at a word and learn its meaning based on the words that frequently surround it.

- 🤔 🎥 [Video by 3blue1brown on how word vectors encode meaning](https://www.youtube.com/shorts/FJtFZwbvkI4)

- 🤔 🎥 [Video by 3blue1brown on how transformers and GPT works](https://www.youtube.com/watch?v=wjZofJX0v4M)

- [basic introduction to unsupervised machine learning](https://cambiotraining.github.io/ml-unsupervised/)

- Bag of words model: how that fails to capture _context_. 

- _Concept_ 🧩 🚀 Context is everything! Bag of words model cannot capture context

- Enter LLMs

- transformers model long-range dependencies in text

- Reading: Attention is all you need


- [Resource for intro to LLMs by Accelerate](https://docs.science.ai.cam.ac.uk/large-language-models/)


### Part 3: Embeddings & Shared Vector Spaces (30 Mins)

- [🎥 Video: deeplearning.ai video on word embeddings](https://learn.deeplearning.ai/courses/how-transformer-llms-work/lesson/ch1aa/understanding-language-models%3A-(word)-embeddings)

* **Visualizing the Math:** This is where you introduce the **3Blue1Brown** concepts. Highly recommend pointing your students to Grant Sanderson's video: *"But what is a GPT? Visual intro to transformers."*
* **What is an Embedding?** Explain that models don't read text; they read numbers. An embedding is a high-dimensional vector (a list of numbers) that represents a word.
* **The Spatial Metaphor:** Ask students to imagine a 3D space. If we map words as coordinates, words with similar meanings (like "dog" and "puppy") will be clustered close together. Now, ask them to scale that imagination up to 10,000 dimensions. That is the shared vector space.

### Part 4: Semantic Mathematics (20 Mins)

* **Encoding Meaning:** Explain that the distance and direction between vectors encode actual semantics.
* **The Crown Jewel Example:** Introduce the famous vector equation. If you take the vector for "King", subtract the vector for "Man" (removing the male concept), and add the vector for "Woman" (adding the female concept), you land on a coordinate in the vector space that is astonishingly close to the word "Queen".
* **Formula:** $\vec{w}_{king} - \vec{w}_{man} + \vec{w}_{woman} \approx \vec{w}_{queen}$


* **Other Examples:** Mention that this works for grammar (e.g., $\vec{w}_{walking} - \vec{w}_{walk} + \vec{w}_{swim} \approx \vec{w}_{swimming}$) and geography (e.g., $\vec{w}_{Paris} - \vec{w}_{France} + \vec{w}_{Italy} \approx \vec{w}_{Rome}$).

---

## Python Practical: Exploring Vector Spaces (40 Mins)

For the practical, we will use `gensim`, a robust Python library for topic modeling and document similarity, to download a pre-trained set of GloVe (Global Vectors for Word Representation) embeddings.

> **Prerequisites:** Have your students install the library by running `pip install gensim` in their terminal or Jupyter Notebook.

### 🎮 🛠️ Practical: The Code

```python
import gensim.downloader as api

print("Downloading/Loading the word vector model... (This may take a minute or two)")
# We use a relatively small 50-dimensional model for speed in a classroom setting
model = api.load("glove-wiki-gigaword-50")
print("Model loaded successfully!\n")

# --- EXPERIMENT 1: Finding Similar Words ---
print("--- Experiment 1: Nearest Neighbors ---")
word = "computer"
print(f"Words most similar to '{word}':")
for similar_word, similarity_score in model.most_similar(word, topn=5):
    # Formatting the score to 2 decimal places using standard Python formatting
    print(f"- {similar_word} (Score: {similarity_score:.2f})")
print("\n")


# --- EXPERIMENT 2: Semantic Mathematics ---
# King - Man + Woman = ?
print("--- Experiment 2: Vector Arithmetic ---")
print("Equation: King - Man + Woman = ?")

# In Gensim, positive=[additions], negative=[subtractions]
result = model.most_similar(positive=['king', 'woman'], negative=['man'], topn=1)

print(f"Result: {result[0][0]} (Confidence: {result[0][1]:.2f})\n")


# --- EXPERIMENT 3: The Odd One Out ---
print("--- Experiment 3: Finding the Outlier ---")
word_list = ["breakfast", "cereal", "dinner", "lunch", "car"]
print(f"List: {word_list}")

outlier = model.doesnt_match(word_list)
print(f"The model thinks the odd one out is: '{outlier}'")

```

### How to Guide the Practical

1. **Run the Basics:** Have students run the script exactly as written so they can see the magic happen instantly.
2. **Experimentation:** Encourage them to change the words in **Experiment 1**. Have them look up slang or complex verbs to see how the model groups them.
3. **Break the Math:** Have them try to come up with their own semantic equations in **Experiment 2** (e.g., `doctor - human + dog = vet`). Warn them that it doesn't *always* work perfectly, which opens up a great discussion on the biases and limitations of training data!

---

## History

![image](../images/history_llm.png)



## Tokenization

- [🎥 Stanford CME 295 course on tokenization and transformer intro](https://youtu.be/Ub3GoFaUcds?si=kCgeo1QsZSyun_BK&t=1688)

- subword level tokenization

![image](../images/subword.png)

- if too many tokens then sequence length increases (computational cost increases)

- if too little, then hard to interpret embeddings

- OOV (out of word vocabulary) could be possible for words

- a word may not occur in training but appears in test (this may have to be marked as a special symbol)

![image](../images/tokenization_how.png)


## Embeddings

- 🤔 🎥 [Video by 3blue1brown on how word vectors encode meaning](https://www.youtube.com/shorts/FJtFZwbvkI4)

- 🤔 🎥 [Video by 3blue1brown on vectors](https://youtu.be/KJtZARuO3JY?si=YcP3JkoPFf1eM4fv&t=843)


![image](../images/embedding_3blue1brown.png)

- how to represent tokens?

- 🤔 ❓ will _one-hot_ encoding work? 

- 🤔 all words will be equidistant from each other! _Aardvark_ is equidistant from _starship_ and _anemone_ 

- this will not capture concepts

- 🔑🔐 we need a representation that will capture meaning and _context_

- 🔑🔐context captures meaning

![image](../images/embeddings_concept.png)

- 🔑🔐tokens that have similar meanings should have similar values

- [🎥 Video (short) explaining how Aardvark and anemone get represented](https://youtube.com/shorts/yV2CqJ9hiww)

![image](../images/tokens_onehot_meaning.png)

- [Link and segue between unsupervised learning and PCAs (see diagram on last page)](https://github.com/neelsoumya/public_teaching_unsupervised_learning/blob/main/pca_notes_advanced_2.pdf) and [polished diagram here](https://github.com/neelsoumya/public_teaching_unsupervised_learning/blob/main/PCA_advanced_lecture_notes_polished.pdf) and [diagram here](https://neelsoumya.github.io/winter_school_AI/materials/unsupervised_learning_to_llm_embeddings.pdf)

- [🎥 Unsupervised learning is the first step towards LLMs: video by _3blue1brown_](https://www.youtube.com/watch?v=LPZh9BOjkQs)


- [winter school links](https://neelsoumya.github.io/winter_school_AI/)

- [🛠️ Demo of vector representation and embeddings](../assets/Vectors_Embeddings_How_Words_Become_Geometry.html)

- [Interactive _ipython_ notebook 📒  to understand embeddings](https://colab.research.google.com/drive/1iOK1cfF-7fwJ97Mv9cBDq0-OE20Mgc27?usp=sharing) and [here](../assets/vectors_and_embeddings.ipynb)


- use a neural network to predict next token

- if prediction not good, then update weights

-  🔑🔐 update _embeddings_ also!

![image](../images/predict_next_word.png)

- predict using [softmax function](softmax.md)

- when do you stop?

- hard to say: sometimes you have a _budget_ and sometimes you look at how good you are at a _downstream task_ (say chatbot or sentiment classification)


## In-context learning

- [in-context learning](incontext_learning.md)


# RNNs (recurrent neural networks)

![image](../images/rnn_cme.png)

- [video Stanford CME295](https://youtu.be/Ub3GoFaUcds?si=n8xIEJ_fUenQRiwb&t=3524)

- [Stanford CME295 slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture1.pdf)

- meaning of a sentence is encoded in _hidden state_

- predict last word using every hidden state that came before

- long range dependencies hard to model

<!--
- enter LSTMs 

![image](../images/lstm.png)
-->

- enter _transformers_

- _Concept_ 🔑🔐 very long range context could be modelled using _direct_ links

- _Concept_ 🔑🔐 this is the basic idea behing _attention_

![image](../images/attention_history.png)

- in order to compute representation of _teddy bear_ we will look at all words (direct links) 

- this is called _self attention_

![image](../images/self_attention_teddy.png)


## Concept of  query, key 🔑, value

- _Q_, _K_, _V_

- What other tokens is the query (_teddy bear_) similar to?

- how similar query is to a key (and then take the corresponding value)

- Attention computation

- Attention can be computed using a simple formula

- softmax of query and 🔑 key

- multiply with value (_V_)

- _Concept_ 🧩 🚀💡🔑🔐  if less importance then small weight (_V_)

- _Concept_ 🧩 🚀💡🔑🔐  if more important then bigger weight (_V_)

![images](../images/attention_formula.png)

- this is called _self dot product attention_

![image](../images/scaled.png)

![image](../images/scaled_dot_product_attention.png)

- _Q_, _K_ and _V_ are `learnt`

- also see [transfomers](transformers.md)

- encoder (left) and decoder (right) architecture

![image](../images/elft_right.png)

- encoder will find meaningful embeddings (self-attention will apply)

- _self attention_

- then _cross attention_ to predict next token

- arrows from encoder

- 🤔❓ what does arrow from encoder to decoder represent? _Q_, _K_ or _V_ ?

- it represents the `query`

- _Concept_ 🧩 🚀 _given the query _what are the words from the input that matter?

- _Concept_ 🧩 🚀 the 🎹 keys and values come from the encoder

- _Concept_ 🧩 🚀 _masked atention_ is another kind of attention: what other tokens (that have already been looked at) can be useful in predicting the next token: do not look at tokens that have not been translated (_masked_)

- _Concept_ 🧩 🚀 _self attention_ figure out what my embedding needs to be (by looking at everyone else)

- no sense of order

- so positional encodings

- quick overview

![image](../images/quick_overview_beforewk3.png)

![image](../images/encoder_overview_beforewk3.png)

- decoder overview

![image](../images/decoder_ovreview.png)

- finally goes to a [_softmax_](softmax.md) to predict next token

![image](../images/overview_softmax_decoder.png)


- ⚠️ _NOTE_ what does head mean?

- when you compute attention, you make queries interact with keys and get corresponding values. But nothing prevents you doing that several times.

- _Concept_ 🧩 🚀💡 each time you do that, is a _head_

- when you have several heads, you are allowing your model to learn different associations/meanings/embeddings

![image](../images/multi_head_overview.png)

- label 🏷 smoothing: predict next word but there is a chance that it is not this word (_epsilon_ noise)

![image](../images/label_smoothing.png)


- all together

![image](../images/stitch_encoder.png)

- dot product basics

_Concept_ 🧩 🚀💡🔑🔐  _The dot product measures how much two vectors agree with each other, or how well they align_

- How relevant is this other word to the word I am currently processing?

![image](../images/dotproduct_explained.png)

- _Q_ _K_ T

![image](../images/qkt_transpose.png)

- weighted sum of values


- Attention map

- [video Stanford CME295](https://youtu.be/yT84Y5zCnaA?si=f46ufrQGab0oKhTl&t=359)


## _Position embedding_

![image](../images/need_position_embedding.png)

- since you have direct links (everything is connected), you lose position information

- contrast to RNNs which had sequential connections

- position specific embeddings

- learnt?

- can learn position embeddings till max (say 512). At inference time, if you get something beyond this, then you have a problem

- versus hardcoded position embeddings (not learnt)

![image](../images/hardcoded_position_embeddings.png)

- let us simplify first

![image](../images/position_embedding_simplified.png)

- words that are close together should have similar embeddings

- dot product of two vectors

![image](../images/trigonometry.png)

![image](../images/dot_product_position_embeddings.png)

![image](../images/product.png)

- why do I care about dot product? Because if I want to know how similar two embeddings are, I need dot product

- if _m = n_ then this quantity is maximal (vctors/embeddings are most similar)

- high frequency

- can be extended to any sequence length

- added before attention (which is why we are doing all of this)

- add bias in attention layer to reflect the fact that some tokens are more similar than others

![image](../images/bias_attention_layer.png)

- in _T5_ this is learnt

- `ROPE` Embeddings (Rotary Position Embeddings)

- rotate  _Q_ and _K_ by some angle that is a function of its position

![image](../images/rope_rotation.png)

- multiply by rotation matrix

- relative distance is captured in the rotation matrix

![image](../images/rope.png)

![image](../images/rope2.png)

- see [architectures](architectures.md)


## Layer normalization

- input and output add together and normalize

- aid convergence and stability

_Concept_ 🧩 🚀💡🔑🔐 some activations may have extreme values: model may struggle to learn weights. _Bring activations in same range_

- different to batch normalization

![image](../images/layer_nr.png)

![image](../images/residual.png)

![image](../images/rms_norm.png)

![image](../images/rmsnorm.png)

## Sparse attention

- instead of each token intrecating with everyone, each token interacts with its neighbours

![image](../images/sparse_attention.png)

- what about softmax? there are some tricks

- sliding window attention

![image](../images/sliding_window.png)

![image](../images/sliding_window_attention.png)

![image](../images/sliding_window_attention2.png)

- similar to receptive field in CNNs

![image](../images/receptive_field.png)


## Sharing attention heads

- you may not need to attend to all words that came before you

![image](../images/share_heads.png)

- different kinds of attention

![image](../images/all_attention.png)


- we usually forego of encoders

- modern LLMs usually have decoders only (masked self attention)

- we can apply this trick to all of these

- choice of attention kind driven by latency, cost, compute

- GQA is very common nowadays


## Types of transformer based models

- Encoder-decoder T5. Also see [architectures](architectures.md)

- `span corruption`

- Encoder only (BERT, RoBERTa)

- geared for classification, sentiment classification (can be done using only encoder)

![image](../images/encoder_only_bert.png)

- decoder only (GPT)

- has only masked self attention and feed-forward neural network (FFN)

![image](../images/decoder_only_gpt.png)

- initially the thought was that encoder was needed for downstream tasks

- but due to computational cost we can get rid of it

![image](../images/history_why_decoder.png)




## Cheatsheet

- [Stanford CME 295 Cheatsheet 📄 ](https://cme295.stanford.edu/cheatsheet/) and on [github](https://github.com/afshinea/stanford-cme-295-transformers-large-language-models)


## 🎮 Practical: Basics of transformers (VERY GOOD)

- [🎮 Practical with_keras_ modified](../practicals/keras_Transformer_translation_practical.ipynb)

- [Code and tutorial by Francois](https://deeplearningwithpython.io/chapters/chapter15_language-models-and-the-transformer/)

- [🎮 Practical with _keras_](https://www.tensorflow.org/text/tutorials/transformer)


## 1. What Is a Language Model?

A **language model** assigns a probability to a sequence of tokens (words, subwords, characters):

```
P(w_1, w_2, ..., w_n)
```

Equivalently, using the chain rule:

```
P(w_1, ..., w_n) = P(w_1) * P(w_2 | w_1) * P(w_3 | w_1, w_2) * ...
```

This is the **autoregressive** view: each token is predicted given all previous tokens.

- 🧩 🚀 A **large** language model is simply one trained at scale — billions of parameters on trillions of tokens.

---

## 2. A Brief History

### 2.1 Statistical Language Models (1990s–2000s)

- **n-gram models**: estimate P(w_t | w_{t-n+1}, ..., w_{t-1}) using counts.
- Advantages: simple, interpretable, fast.
- Disadvantages: poor generalisation; the curse of dimensionality; no notion of meaning.

### 2.2 Neural Language Models (2003–2012)

- Bengio et al. (2003): first neural language model using feed-forward networks and learned word embeddings.
- Word2Vec (Mikolov et al., 2013): embeddings capture semantic relationships (king - man + woman ≈ queen).
- Recurrent Neural Networks (RNNs) and LSTMs: process sequences step by step, maintaining hidden state.
- **Key limitation of RNNs**: vanishing gradients; sequential computation cannot be parallelised.

### 2.3 The Attention Revolution (2014–2017)

- Bahdanau et al. (2015): *attention mechanism* for neural machine translation.
- Instead of compressing the entire input into a single vector, attend to all positions simultaneously.
- Vaswani et al. (2017): **"Attention is All You Need"** — the Transformer.
  - Replaces recurrence entirely with multi-head self-attention.
  - Enables massively parallel training.



### 2.4 The Pre-training Era (2018–present)

| Year | Model | Organisation | Parameters |
|------|-------|--------------|------------|
| 2018 | GPT-1 | OpenAI | 117M |
| 2018 | BERT | Google | 340M |
| 2019 | GPT-2 | OpenAI | 1.5B |
| 2020 | GPT-3 | OpenAI | 175B |
| 2022 | ChatGPT / InstructGPT | OpenAI | ~175B |
| 2023 | LLaMA-2 | Meta | 7B–70B |
| 2024 | Llama-3, Mistral, Gemini, Claude | Meta/Mistral/Google/Anthropic | 7B–1T+ |

The core recipe: **pre-train on massive text corpora** (self-supervised), then **fine-tune or prompt** for downstream tasks.

---

## 3. Why Do LLMs Work?

### 3.1 The Distributional Hypothesis

*Words that appear in similar contexts tend to have similar meanings.* (Harris, 1954; Firth, 1957)

Training on next-token prediction forces the model to learn:
- Syntax and grammar
- World knowledge
- Reasoning patterns (implicitly)
- Style, tone, and register

### 3.2 Emergent Abilities

At sufficient scale, LLMs develop **emergent abilities** not present in smaller models:
- Multi-step arithmetic
- Chain-of-thought reasoning
- In-context learning (few-shot)
- Code generation

Wei et al. (2022) document many such emergent abilities as a function of model size.

### 3.3 In-Context Learning

One of the most surprising properties: LLMs can perform new tasks **just from examples in the prompt**, without updating weights. This is called *in-context learning* (ICL).

- [In-context learning](incontext_learning.md)

---




## Intro

- [Stanford CS336 class](https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)

- Design decisions

- Loss function

- Optimizer

- Initialization scale

- Learning rate schedule

- Regularization

- Batch size

- Assignment: BPE encoding and create model while doing _Resource accounting_

- `DGX B200`

- Operator fusion, flash attention

- `Minimize data movement` principle

- Shard memory: split data or split models, layers, sequences, etc.



## 4. Common Applications

| Domain | Example Application |
|--------|---------------------|
| Text generation | Creative writing, summarisation |
| Code | GitHub Copilot, code review |
| Q&A / search | RAG-based assistants |
| Healthcare | Clinical note summarisation, diagnostic support |
| Science | Hypothesis generation, literature review |
| Education | Tutoring, automated feedback |
| Agents | Web browsing, task automation |

---

## 5. Key Concepts to Remember

- **Token**: the basic unit processed by an LLM (not always a word).
- **Context window**: the maximum number of tokens the model can process at once.
- **Parameters**: the weights of the neural network, learned during training.
- **Pre-training**: unsupervised training on large text corpora.
- **Fine-tuning**: adapting a pre-trained model on a smaller, task-specific dataset.
- **Prompt**: the input text given to the model at inference time.

---

## 6. The Transformer at a Glance

(We cover this in depth in Weeks 4–5; here is a high-level sketch.)

```
Input tokens
    │
    ▼
[Token Embedding + Positional Encoding]
    │
    ▼
[Transformer Block × N]
  ┌──────────────────────────────────┐
  │  Multi-Head Self-Attention       │
  │  + Add & Norm                    │
  │  Feed-Forward Network            │
  │  + Add & Norm                    │
  └──────────────────────────────────┘
    │
    ▼
[Linear + Softmax → Probability over vocabulary]
```

---

## 7. Practical This Week

See `practicals/week01_practical.py`:
- Query an open-source LLM via the Hugging Face API.
- Inspect the raw token probabilities for a short prompt.
- Visualise which token the model predicts next.

---

## 8. Further Reading

- Vaswani et al. (2017) — "Attention is All You Need" — https://arxiv.org/abs/1706.3762
- Brown et al. (2020) — "Language Models are Few-Shot Learners" (GPT-3) — https://arxiv.org/abs/2005.14165
- Wei et al. (2022) — "Emergent Abilities of Large Language Models" — https://arxiv.org/abs/2206.07682
- [FT Generative AI visual explainer](https://ig.ft.com/generative-ai/)
- [Cambridge AI notes: Introduction to LLMs](https://docs.science.ai.cam.ac.uk/large-language-models/Introduction/Introduction/)

---

## Discussion Questions

1. What are the limitations of n-gram models that motivated neural language models?
2. What does "emergent" mean in the context of LLMs, and why is it surprising?
3. Give two examples of tasks you might want to apply an LLM to in your own research domain.
