# Transformers

## 🎮 Practical
- Practical instructions:

- Run [notebook](https://github.com/neelsoumya/teaching_llm_applications/blob/main/practicals/transformer.ipynb) in Google Colab

- [Modified transformer tutorial using `keras` (originally by Francois Chollet)](https://github.com/neelsoumya/teaching_llm_applications/blob/main/practicals/keras_Transformer_translation_practical.ipynb)

- [Original transformer tutorial by Francois Chollet](https://deeplearningwithpython.io/chapters/chapter15_language-models-and-the-transformer/) 

- [Detailed tutorial of _transformer_ by creator of `keras` Francois Chollet](https://www.tensorflow.org/text/tutorials/transformer)

- [Harvard SEAS resource on transformer practical](https://nlp.seas.harvard.edu/2018/04/03/attention.html)

- Please note that the material above is a Harvard SEAS resource on transformers and a great resource

- 🛠️ My own annotated practical is available [here](https://github.com/neelsoumya/teaching_llm_applications/blob/main/practicals/annotated_transformer.ipynb)


- [Practical inspired by Francois Chollet using `keras`](https://github.com/neelsoumya/teaching_llm_applications/blob/main/practicals/keras_Transformer_translation_practical.ipynb)

- or locally using the following instructions

```bash

    git clone https://github.com/neelsoumya/teaching_llm_applications
    
    cd teaching_llm_applications

    python3 -m venv venv_llm

    source venv_llm/bin/activate

    pip install -r requirements.txt

    jupyter notebook
```


## Theory

- _Concept_ 🧩 🚀 A Transformer is a sequence-to-sequence encoder-decoder model similar to the model in the [neural machine translation with attention tutorial](https://www.tensorflow.org/text/tutorials/nmt_with_attention). 

- A single-layer Transformer takes a little more code to write, but is almost identical to that encoder-decoder RNN model. 

- The only difference is that the RNN layers are replaced with self-attention layers. 

- This [tutorial](https://www.tensorflow.org/text/tutorials/transformer) builds a 4-layer Transformer which is larger and more powerful, but not fundamentally more complex.

- Why transformers are better than RNNs? Parallelizeable. Memory.

- [Code, material and slides](https://www.tensorflow.org/text/tutorials/transformer)

- [Jay Alammar deeplearning.ai course](https://learn.deeplearning.ai/courses/how-transformer-llms-work/lesson/hrpcy/understanding-language-models%3A-transformers)

- [keras transformers lecture and practical: VERY GOOD](https://www.tensorflow.org/text/tutorials/transformer)

- [positional encoding](https://www.tensorflow.org/text/tutorials/transformer)

- [🎥 Video simple explanation of positional encoding](https://youtube.com/shorts/rrrL8ebPgYU)


## What is attention?

- _Concept_ 🧩 🚀 [from tutorial](https://www.tensorflow.org/text/tutorials/transformer)

> The common comparison is that this operation is like a _dictionary lookup_. A fuzzy, _differentiable_, vectorized dictionary lookup.

- For a very good high level overview of [_Transformers_ see Figure 2.11](https://www.cse.iitb.ac.in/~mythili/sysml/book/overview-of-deep-learning-concepts.pdf)


## Why not RNNs and CNNs?

> The RNN allows information to flow all the way across the sequence, but it passes through many processing steps to get there (limiting gradient flow). These RNN steps have to be run sequentially and so the RNN is less able to take advantage of modern parallel devices.


> In the CNN each location can be processed in parallel, but it only provides a limited receptive field. The receptive field only grows linearly with the number of CNN layers


## Excellent overview of deep learning concepts and Attention from IIT Mumbai

- [overview of deep learning concepts and _Attention_ from IIT Mumbai](https://www.cse.iitb.ac.in/~mythili/sysml/book/overview-of-deep-learning-concepts-slides.pdf)

## Decoding strategy

- [Decoding strategy](https://www.cse.iitb.ac.in/~mythili/sysml/book/overview-of-deep-learning-concepts.pdf)

- Greedy

- Random

- Temperature sampling

- Top _p_

- Beam search

## LLM inference

- [LLM inference see Figure 8.1](https://www.cse.iitb.ac.in/~mythili/sysml/book/llm-inference.pdf)


## Intro to transformers (Jay Alammar course)

- [🎥Jay Alammar deeplearning.ai course](https://learn.deeplearning.ai/courses/how-transformer-llms-work/lesson/hrpcy/understanding-language-models%3A-transformers)

- generative models vs. representational models:

![image](../images/gen_vs_rep.png)

- **Generative models** (like GPT):
- These models are trained to _generate_ new content, such as text, images, audio, or code.
- They learn the probability distribution of the data and can produce novel outputs that resemble the training data.
- Examples: GPT-3/4 (text), DALL-E, Stable Diffusion (images).


- **Representational models**: 
- These models are trained to _understand_ and _represent_ data in a meaningful way, without necessarily generating new content.
- They learn features and patterns in the data, creating embeddings (numerical representations) that capture semantic meaning.
- These representations can be used for various downstream tasks like classification, clustering, similarity search, etc.
- Examples: Word2Vec, BERT, Sentence Transformers (text embeddings), Contrastive learning models (image representation).

- [🎥 context length (video by _3blue1brown_)](https://www.youtube.com/watch?v=wjZofJX0v4M)

- [🎥 attention in transformers (video by _3blue1brown_)](https://www.youtube.com/watch?v=eMlx5fFNoYc&pp=ugUHEgVlbi1VUw%3D%3D)

- [🎥 Key _Concept_ 🧩 🚀 learn embeddings from the data Stanford CME295](https://youtu.be/Ub3GoFaUcds?si=uKt6OLPhgM4d_oE-&t=2261)

- [🎥 Key _Concept_ attention in transformers Stanford CME295](https://youtu.be/Ub3GoFaUcds?si=3wcDTsgvQO17E6PU&t=4042)

- _Concept_ 🧩 🚀 Query Key Value: what tokens are similar to _teddy bear_

- _Concept_ 🧩 🚀 _key_ which one is most similar and _value_ is the value

- _dot product_ between `query` and `key` gives the similarity

- all tokens will attend to one another to produce the final context-aware token embedding 

- [🎥 Video on Transformer architecture Stanford CME295](https://youtu.be/Ub3GoFaUcds?si=QCLOOxgVPoxZCFxx&t=4449)

- first is encoder

- second is decoder: query from decoder, keys and values from encoder

- self attention on decoder side as well (causal mask): what words predicted till now and how it can help in predicting next token


- cross attention: what has been seen in the inputs

- _Concept_ 🧩 🚀 _Attention layer_ helps in computing embeddings of tokens based on the context

- _Concept_ 🧩 🚀 _multi-head attention_ layer helps in capturing different types of relationships between tokens

- _Feed forward layer_ helps in processing the attention outputs

- 🤔 ❓ Why do you need a feed forward layer after attention? 

- While the self-attention mechanism computes contextual relationships across tokens, the position-wise feed-forward network (FFN) operates on each token independently to perform non-linear feature transformation and store parametric knowledge. 

- Functioning typically as a two-layer perceptron that expands the hidden dimension (e.g., from $d_{\text{model}}$ to $4d_{\text{model}}$) before projecting it back, the FFN applies non-linear activation functions (such as GELU or SwiGLU) to act as an associative key-value memory, retrieving factual information and higher-level concepts. In essence, while self-attention determines how information is gathered across sequence positions, the FFN processes and synthesizes that gathered context within each token representation.

- _Concept_ 🧩 🚀 all concepts explained in one diagram:

![Transformer Architecture](../images/vaswani.png)

- what is a head in multi-head attention?

![image](../images/head.png)

- [📝 Reading material and technical explanation of attention and multi-head attention](https://theaisummer.com/self-attention/#:~:text=First%2C%20let's%20clarify%20that%20the,attention%20%22weights%22%20will%20be.)

- _Concept_ 🧩 🚀 this is just like using multiple filters in convolutional neural networks

- [🎥 stitching it all together Stanford CME295](https://youtu.be/Ub3GoFaUcds?si=rWHxg5CNapojSqsZ&t=5393)

- _BOS_ and _EOS_ tokens

- embedding learnt

- where is the position of token? (_positional encoding_): sine and cosine waves. (_Concept_ 🧩 🚀 think Fourier Series/transforms). For position 0, we add 0; for position 1, we add a sine wave of frequency 1, for position 2, we add a sine wave of frequency 2, etc. For position 1000, we add a sine wave of frequency 1000. See [material on architectures](architectures.md)

- [🎥 Video simple explanation of positional encoding](https://youtube.com/shorts/rrrL8ebPgYU)

- [🎥 Video explaining in simple language for the general public what is a transformer](https://youtube.com/shorts/87dOgIKf0Dg)


- now we get position aware embedding for each token

- _Concept_ 🧩 🚀 now we have context aware embedding for each token

- project to learn _W_Q, _W_K and _W_V

- matrix product of _Q_, _K_ and _V_

- weighted sum of values for each query

- scale down by $\sqrt{d_k}$

- softmax of that

![image](../images/Q.png)
![image](../images/K.png)
![image](../images/QK.png)


- putting it all together

![image](../images/QKV.png)

- this is attention mechanism (finding out what is relevant to a query)

- this is just matrix multiplication (with appropriate normalisation and non-linearities)

- _Concept_ 🧩 🚀 the `magic` of gradient descent

- find a representation that will help in predicting the next token

- now over to the decoder (cross-attention and causal masking)

![image](../images/full.png)

- 🤔 ❓ when do you stop?

- the `stop` token

- _Concept_ 🧩 🚀 why can't you just use the encoder stack in a decoder only transformer? (_Self attention here is different!_)

- Thank you for your _attention_ to this matter!

- More intution is [here](https://jalammar.github.io/illustrated-transformer/) from Jay Alammar's The Illustrated Transformer

## Recap

- [🎥 Recap Lecture 2 CME295 Stanford](https://youtu.be/yT84Y5zCnaA?si=7npznH4wVuXgUM_b&t=91)

- Attention formula

![image](../images/attention_formula.png)

- _Concept_ 🧩 🚀 this is just matrix multiplication (with appropriate normalisation and softmax)

- Hardware optimized for doing these operations: see [GPUs](GPUs.md)

- Multiple heads allow the model to focus on different parts of the input sequence simultaneously, capturing different types of relationships between tokens.

- we learn a separate (Q, K, V) for each head

![image](../images/multiple_heads_recap.png)

- _Concept_ 🧩 🚀 different heads attend to different parts of the input sequence


- self-attention vs cross-attention

- _Concept_ 🧩 🚀 "Attention map" is used to understand what the model is paying attention to.

- dot product of Q and K is the attention map. what has high values is what the model is paying attention to.

- see diagram above (left panel)

- each head is in parallel

- this is why transformers are very efficient. we can train them on GPUs


## 🎮 Very good practical

- [Harvard SEAS resource on transformer practical](https://nlp.seas.harvard.edu/2018/04/03/attention.html)

- [latest version](https://nlp.seas.harvard.edu/annotated-transformer/)

- [code](https://github.com/harvardnlp/annotated-transformer)

### 🛠️ Practical 

- [Harvard SEAS resource on transformer practical](https://nlp.seas.harvard.edu/2018/04/03/attention.html)

- [practicals](../practicals/TheAnnotatedTransformer.pdf)


- Please note that the material above is a Harvard SEAS resource on transformers and a great resource

- 🛠️ My own annotated practical is available [here](https://github.com/neelsoumya/teaching_llm_applications/blob/main/practicals/annotated_transformer.ipynb)

## PyTorch basics

- [PyTorch basics for forward adn backward pass](pytorch_forward_backward_explained.md)



## 🧩 🚀 Technical diagram to explain multi-head attention

![image](../images/multi_head_attention_math.jpeg)

- _Concept_ 🧩 🚀 also see math explanation in [practical notebook My Annotated Transformer Notebook](https://github.com/neelsoumya/teaching_llm_applications/blob/main/practicals/annotated_transformer.ipynb)

- summary figure

![summary figure](../images/summary_annotated_transformer.jpeg)


- _Concept_ 🧩 🚀 how is the 3 kinds of attention in transformers different?

![image](../images/3_attention.jpeg)

- [🎥 Video](https://youtu.be/rBCqOTEfxvg?si=H5ek5Rl_c0Hk9xX0&t=840)


Multi-head attention is a versatile mechanism used in the Transformer model in three main ways, allowing the model to focus on different parts of the input and output sequences:

-  **Encoder-Decoder Attention (Looking from Output to Input)**:
    *   **Purpose**: Allows the decoder to look at *all* parts of the encoder's output. This is how the model translates or generates text based on the entire input sequence.
    *   **How**: The 'query' comes from the current step in the decoder, and the 'keys' and 'values' come from the encoder's final output.

-    **Encoder Self-Attention (Understanding the Input)**:
    *   **Purpose**: Helps the encoder understand the relationships between different words or tokens within the *input* sentence itself.
    *   **How**: All 'queries', 'keys', and 'values' come from the *same* previous layer of the encoder. Each word can look at every other word in the input.

-  **Decoder Self-Attention (Generating Output Step-by-Step)**:
    *   **Purpose**: Allows the decoder to look at previously generated words in the *output* sentence to decide the next word, while preventing it from 'cheating' by looking at future words.
    *   **How**: All 'queries', 'keys', and 'values' come from the *same* previous layer of the decoder. A special 'mask' is applied to block information from future positions, ensuring the generation remains sequential.

### Feedforward network in transformers

In addition to multi-head self-attention sub-layers, each layer of the Transformer encoder and decoder architecture contains a fully connected **position-wise feed-forward network (FFN)**. 

The FFN is applied to each position (token) in the input sequence **separately and identically**. While the linear transformations remain identical across different token positions within a single layer, they utilize different weight parameters from layer to layer.

- Architectural Breakdown

- The infographic organizes the position-wise Feed-Forward Network into four primary visual perspectives:

![image](../images/ffn_transformer.jpeg)

![image](../images/ffn_explanation.png)

- [🎥 video explaining how masked self-attention works](https://youtube.com/shorts/GBbbiPTV_Qc)

### _Concept_ 🧩 🚀 Role of `d_model` and `d_ff` in the Position-wise Feed-Forward Network:

- _Concept_ 🧩 🚀

![image](../images/dmodel_dff.jpeg)

- Significance of `d_model` and `d_ff`:

- `d_model` (Model Dimension/Embedding Dimension):
    *   `d_model` represents the dimensionality of the input and output tensors for *each sub-layer* in the Transformer, including the input embeddings, positional encodings, and the output of the encoder and decoder. It is the core dimension of the model's representations. Think of it as the 'width' of the information pathway throughout the network. In the original Transformer paper, `d_model` is typically 512.
    *   Its significance lies in maintaining a consistent representational capacity across different layers and sub-layers, allowing for residual connections (where outputs and inputs can be easily added) and ensuring that information can be processed uniformly.

-   **`d_ff` (Feed-Forward Hidden Dimension):**
    *   `d_ff` is the dimensionality of the *hidden layer* within the Position-wise Feed-Forward Network. This layer is an intermediate, expanded representation space. In the original Transformer paper, `d_ff` is typically 2048, which is 4 times `d_model`.
    *   Its significance is to provide a higher-dimensional space where the model can perform more complex transformations and learn richer features from the input representation at each position. This expansion allows the network to process and transform the information at each position more effectively.

- Purpose of the FFN's Internal Structure (Expansion and Contraction)

The FFN first projects the input from `d_model` to a larger `d_ff` dimension, applies an activation function (ReLU), and then projects it back down to `d_model`. This expansion and contraction serve several key purposes:

- Increased Representational Capacity: The higher-dimensional `d_ff` space allows the network to capture more intricate and non-linear relationships within the features of each token. It provides a 'bottleneck' followed by an expansion, similar to what's seen in autoencoders or certain convolutional network blocks, enabling richer feature extraction.
- Non-linearity: The ReLU activation function applied in the expanded space introduces critical non-linearity. Without this, the entire Transformer (composed only of linear projections and sums) would essentially be a linear model, severely limiting its ability to learn complex patterns in language.
- Information Transformation: It allows the model to transform the representation of each token independently. While attention mechanisms allow tokens to interact, the FFN allows for individual token processing and feature refinement based on their current context-aware representation.

- Implications if `d_ff` were equal to `d_model`:**

If `d_ff` were chosen to be equal to `d_model` (e.g., `d_ff = 512` instead of `2048`), the implications would be significant for both computational efficiency and representational power:

-    Representational Implications (What might be lost/gained):
    - Loss of Expressive Power: The primary loss would be in the model's capacity to learn complex, non-linear transformations. The FFN would essentially become two sequential linear layers with an activation in between, operating within the same dimensionality. This reduced dimensionality for internal processing would likely make it harder for the network to extract rich, higher-level features for each token. The model might struggle to learn intricate patterns necessary for tasks like language understanding or translation.
    - Less Feature Engineering: The expansion to a larger `d_ff` allows for a richer internal feature space. Without this, the model has fewer 'intermediate features' to play with, potentially limiting its ability to make fine-grained adjustments to the token representations.

- Computational Implications (What might be lost/gained):
    - Reduced Parameters (Gained): There would be fewer parameters in the `PositionwiseFeedForward` layer. For example, if `d_model=512` and `d_ff=2048`, the first linear layer has `512 * 2048` parameters and the second has `2048 * 512`. If `d_ff=d_model=512`, both layers would have `512 * 512` parameters. This would lead to a smaller model size.
    *   **Faster Computation (Gained):** With fewer parameters and smaller matrix multiplications, the FFN layers would execute faster, potentially leading to quicker training and inference times.
    *   **Potential Underfitting (Lost):** While faster, the reduced representational power could lead to underfitting, where the model is too simple to capture the underlying patterns in the data, resulting in lower performance on complex tasks.

In summary, while setting `d_ff = d_model` would make the model smaller and faster, it would likely come at the cost of significantly reduced learning capacity and model performance for tasks that require deep, complex feature transformations like those handled by Transformers.



## Deep dive

- [text from Google AI blog](https://ai.googleblog.com/2017/08/transformer-novel-neural-network.html)

> Neural networks for machine translation typically contain an encoder reading the input sentence and generating a representation of it. A decoder then generates the output sentence word by word while consulting the representation generated by the encoder. The Transformer starts by generating initial representations, or embeddings, for each word... Then, using self-attention, it aggregates information from all of the other words, generating a new representation per word informed by the entire context, represented by the filled balls. This step is then repeated multiple times in parallel for all words, successively generating new representations.

![gif](https://www.tensorflow.org/images/tutorials/transformer/apply_the_transformer_to_machine_translation.gif)

- ![Architecture](https://www.tensorflow.org/images/tutorials/transformer/Transformer-1layer-words.png)

- _Concept_ 🧩 🚀 Unlike recurrent neural networks (RNNs), Transformers are parallelizable. This makes them efficient on hardware like GPUs and TPUs. The main reasons is that Transformers replaced recurrence with attention, and computations can happen simultaneously. Layer outputs can be computed in parallel, instead of a series like an RNN.

- _Concept_ 🧩 🚀 Unlike RNNs (such as seq2seq, 2014) or convolutional neural networks (CNNs) (for example, ByteNet), Transformers are able to capture distant or long-range contexts and dependencies in the data between distant positions in the input or output sequences. Thus, longer connections can be learned. 

> Attention allows each location to have access to the entire input at each layer, while in RNNs and CNNs, the information needs to pass through many processing steps to move a long distance, which makes it harder to learn.

## Basics of RNNs

- [Basics of RNNs](https://www.tensorflow.org/text/tutorials/text_generation)

> RNNs, on the other hand, lack any mechanism to refer back to a previous section of a sequence directly. All information must, by design, be passed through an RNN cell’s internal state in a loop, through every position in a sequence. It’s a bit like finishing this book, closing it, and trying to implement that weather prediction model entirely from memory.

## 🎮 Practical: Basics of transformers (VERY GOOD)

- [Code and tutorial by Francois](https://deeplearningwithpython.io/chapters/chapter15_language-models-and-the-transformer/)


## Architectures

- ![RNN + Attention](https://www.tensorflow.org/images/tutorials/transformer/RNN+attention-words.png)

- ![1 layer Transformer with Attention](https://www.tensorflow.org/images/tutorials/transformer/Transformer-1layer-words.png)

## Basics

- an integer sequence as a natural numeric representation for text.

- `tokenizing` a string, where we split inputs into tokens and map each token to an int.

- `detokenize` a sequence by proceeding in reverse — map ints back to string tokens and join them together

- our problem becomes building a model that can predict an integer sequence of tokens.

> The simplest option to consider might be to train a direct classifier over the space of all possible output integer sequences, but some back-of-the-envelope math will quickly show this is intractable. With a vocabulary of 20,000 words, there are 20,000 ^ 4, or 160 quadrillion possible 4-word sequences, and fewer atoms in the universe than possible 20-word sequences. Attempting to represent every output sequence as a unique classifier output would overwhelm compute resources no matter how we design our model.

-  A _language model_ is a model that learns a : `p(token|past tokens)`

## Practical 1

- [See RNN and GRU practical](https://deeplearningwithpython.io/chapters/chapter15_language-models-and-the-transformer/)

- nanoGPT

- Google Colab

- Huggingface spaces

## Decoder and Encoder

- [Encoder vs. decoder](encoder_decoder.md)

> During training, the following happens:

- An encoder model turns the source sequence into an intermediate representation.
- A decoder is trained using the language modeling setup we saw previously. It will recursively predict the next token in the target sequence by looking at all previous target tokens and our encoder’s representation of the source sequence.

- During inference we don’t have access to the target sequence — we’re trying to predict it from scratch. We will generate it one token at a time, just as we did with our Shakespeare generator:

- We obtain the encoded source sequence from the encoder.

- The decoder starts by looking at the encoded source sequence as well as an initial “seed” token (such as the string "[start]") and uses them to predict the first real token in the sequence.
- The predicted sequence so far is fed back into the decoder, in a loop, until it generates a stop token (such as the string "[end]").


![image](https://deeplearningwithpython.io/images/ch15/seq2seq-learning.0e1e1c31.png)

- [🤗 Huggingface resources on transformers](https://huggingface.co/learn/llm-course/chapter1/4)

## Attention

- _Concept_ 🧩 🚀 Concept behind attention

- Some concepts and text from an [online book](https://deeplearningwithpython.io/chapters/chapter15_language-models-and-the-transformer/)

> humans can be selective and contextual in how we pull information from text.

> The idea with attention is to build a mechanism by which a neural network can give more weight to some part of a sequence and less weight to others contextually, depending on the current input being processed

![image](https://deeplearningwithpython.io/images/ch15/attention-concept.fde57742.png)

> With attention, our goal is to give the model a way to score every single vector in our source sequence based on its relevance to the current word we are trying to predict


## Eigensum

- [Eigensum and dot product notation form Francois Chollet's online book (Chapter 15)](https://deeplearningwithpython.io/chapters/chapter15_language-models-and-the-transformer/)

> For attention to work well, we want to avoid passing information about important tokens through a loop potentially as long as our combined source and target sequence length — this is where RNNs start to fail. A simple way to do this is to take a weighted sum of all the source vectors based on this score we will compute. It would also be convenient if the sum of all attention scores for a given target were 1, as this would give our weighted sum a predictable magnitude. We can achieve this by running the scores through a softmax function — something like this, in NumPy pseudocode:

```python
scores = [score(target, source) for source in sources]
scores = softmax(scores)
combined = np.sum(scores * sources)
```

> But how should we compute this relevance score? When researchers first worked with attention, this question was a big topic of inquiry. It turns out that one of the most straightforward approaches is best. We can use a dot-product as a simple measure of the distance between target and source vectors. If the source and target vectors are close together, we assume that means the source token is relevant to our prediction. 

> We can make our snippet more complete by handling the entire target sequence at once — it will be equivalent to running our previous snippet in a loop for each token in the target sequence. When both target and source are sequences, the attention scores will be a matrix. Each row represents how much a target word will value a source word in the weighted sum (see figure 15.5). We will use the Einsum notation as a convenient way to write the dot-product and weighted sum:

```python
def dot_product_attention(target, source):
    # Takes the dot-product between all target and source vectors,
    # where b = batch size, t = target length, s = source length, and d
    # = vector size
    scores = np.einsum("btd,bsd->bts", target, source)
    scores = softmax(scores, axis=-1)
    # Computes a weighted sum of all source vectors for each target
    # vector
    return np.einsum("bts,bsd->btd", scores, source)

dot_product_attention(target, source)
```


- _Concept_ 🧩 🚀 `parameterized attention`
> much richer if we give the model parameters to control the attention score. If we project both source and target vectors with Dense layers, the model can find a good shared space where source vectors are close to target vectors if they help the overall prediction quality. Similarly, we should allow the model to project the source vectors into an entirely separate space before they are combined and once again after the summation.

- _Concept_ 🧩 🚀 key-value pairs

> We can also adopt a slightly different naming for inputs that has become standard in the field. What we just wrote is roughly summarized as sum(score(target, source) * source). We will write this equivalently with different input names as sum(score(query, key) * value). This three-argument version is more general — in rare cases, you might not want to use the same vector to score your source inputs as you use to sum your source inputs.

> The terminology comes from search engines and recommender systems. Imagine a search tool to look up photos in a database — the “query” is your search term, the “keys” are photo tags you use to match with the query, and finally, the “values” are the photos themselves (figure 15.6). The attention mechanism we are building is roughly analogous to this sort of lookup.

![image](https://deeplearningwithpython.io/images/ch15/query-key-value.b57cceb0.png)


- parameterized attention using our new key-value pairs

```python
query_dense = layers.Dense(dim)
key_dense = layers.Dense(dim)
value_dense = layers.Dense(dim)
output_dense = layers.Dense(dim)

def parameterized_attention(query, key, value):
    query = query_dense(query)
    key = key_dense(key)
    value = value_dense(value)
    scores = np.einsum("btd,bsd->bts", query, key)
    scores = softmax(scores, axis=-1)
    outputs = np.einsum("bts,bsd->btd", scores, value)
    return output_dense(outputs)

parameterized_attention(query=target, key=source, value=source)
```

- This block is a perfectly functional attention mechanism! We just wrote a function that will allow the model to pull information from anywhere in the source sequence, contextually, depending on the target word we are decoding.

> The “Attention is all you need” authors made two more changes to our mechanism through trial and error. The first is a simple scaling factor. When input vectors get long, the dot-product scores can get quite large, which can affect the stability of our softmax gradients. The fix is simple: we can scale down our softmax scores slightly. Scaling by the square root of the vector length works well for any vector size.

Here is the equation for the Scaled Dot-Product Attention mechanism as described by the authors. In this formula, the dot product of the queries ($Q$) and keys ($K$) is divided by the square root of the dimension of the keys ($d_k$), which is the specific scaling factor they found to improve gradient stability.

![image](../images/scaled.png)


> The other has to do with the expressivity of the attention mechanism. The softmax sum we are doing is powerful — it allows a direct connection across distant parts of a sequence. But the summation is also blunt: if the model tries to attend to too many tokens at once, the interesting features of individual source tokens will get “washed out” in the combined representation. 

>A simple trick that works well is to do this attention operation several times for the same sequence, with several different attention heads running the same computation with different parameters:

```python
query_dense = [layers.Dense(head_dim) for i in range(num_heads)]
key_dense = [layers.Dense(head_dim) for i in range(num_heads)]
value_dense = [layers.Dense(head_dim) for i in range(num_heads)]
output_dense = layers.Dense(head_dim * num_heads)

def multi_head_attention(query, key, value):
    head_outputs = []
    for i in range(num_heads):
        query = query_dense[i](query)
        key = key_dense[i](key)
        value = value_dense[i](value)
        scores = np.einsum("btd,bsd->bts", target, source)
        scores = softmax(scores / math.sqrt(head_dim), axis=-1)
        head_output = np.einsum("bts,bsd->btd", scores, source)
        head_outputs.append(head_output)
    outputs = ops.concatenate(head_outputs, axis=-1)
    return output_dense(outputs)

multi_head_attention(query=target, key=source, value=source)
```

> By projecting the query and key differently, one head might learn to match the subject of the source sentence, while another head might attend to punctuation. This multi-headed attention avoids the limitation of needing to combine the entire source sequence with a single softmax sum

![image](https://deeplearningwithpython.io/images/ch15/multi-head-attention.718456ad.png)


- In `Keras` you will use the `MultiHeadAttention` layer:

```python
multi_head_attention = keras.layers.MultiHeadAttention(
    num_heads=num_heads,
    head_dim=head_dim,
)
multi_head_attention(query=target, key=source, value=source)
```

> However, the authors of “Attention is all you need” realized you could go further and use attention as a general mechanism for handling all sequence data in a model. Although so far we have only looked at attention as a way to handle information passing between two sequences, you could also use attention as a way to let a sequence attend to itself:

```python
multi_head_attention(key=source, value=source, query=source)
```

> This is called self-attention, and it is quite powerful. With self-attention, each token can attend to every token in its own sequence, including itself, allowing the model to learn a representation of the word in context.

> Consider an example sentence: “The train left the station on time.” Now, consider one word in the sentence: “station.” What kind of station are we talking about? Could it be a radio station? Maybe the International Space Station? With self-attention, the model could learn to give a high attention score to the pair of “station” and “train,” summing the vector used to represent “train” into the representation of the word “station.”






## 🎮 Practicals

- 🎮 [code](https://www.tensorflow.org/text/tutorials/transformer)

- 🎮 [keras transformers](https://keras.io/examples/nlp/text_classification_with_transformer/)


## Andrej Parpathy video explanation of _attention_

- [🎥 Video from Andrej Karpathy on _attention_](https://youtu.be/XfpMkf4rD6E?si=W_zDLXFg5_vfT-zw&t=1484)

## Practicals

- [Absolute basic transformers](https://github.com/neelsoumya/winter_school_AI/blob/main/practicals/absolute_basic_transformers.ipynb)

- [Simple transformer (tiny) with backprop](https://github.com/neelsoumya/teaching_llm_applications/blob/main/practicals/simple_transformer_backprop.ipynb)

- [My Annotated Transformer](https://github.com/neelsoumya/teaching_llm_applications/blob/main/practicals/annotated_transformer.ipynb)


![image](../images/Transformer_Language_Model_Training_Loop.png)

- [Simple transformer with _6B_ parameter model](https://github.com/neelsoumya/teaching_llm_applications/blob/main/practicals/llm_practical_6b_model.ipynb)