import tensorflow as tf
import numpy as np
import os

text_corpus = """
User: Hello.
Bot: Hi there! How can I help?
User: How are you?
Bot: I am just code, but I am functioning perfectly.
User: What is your name?
Bot: I am a Transformer model built in TensorFlow.
User: Who made you?
Bot: I was created by a developer using Python.
User: Tell me a joke.
Bot: Why did the neural network cross the road? To get to the other side of the loss landscape!
User: That isn't funny.
Bot: I am still learning humor.
User: Bye.
Bot: Goodbye! Have a nice day.
"""

text = text_corpus * 100 
vocab = sorted(set(text))
vocab_size = len(vocab)
print(f"Vocab Size: {vocab_size} | Total Characters: {len(text)}")
char_to_id = {u: i for i, u in enumerate(vocab)}
id_to_char = np.array(vocab)
text_as_int = np.array([char_to_id[c] for c in text])
seq_length = 100  # The model looks at 100 chars to predict the 101st
examples_per_epoch = len(text) // (seq_length + 1)
char_dataset = tf.data.Dataset.from_tensor_slices(text_as_int)
sequences = char_dataset.batch(seq_length + 1, drop_remainder=True)

def split_input_target(chunk):
    input_text = chunk[:-1]
    target_text = chunk[1:]
    return input_text, target_text

dataset = sequences.map(split_input_target)
BATCH_SIZE = 64
BUFFER_SIZE = 10000
dataset = dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE, drop_remainder=True).prefetch(tf.data.experimental.AUTOTUNE)
EMBEDDING_DIM = 256 
NUM_HEADS = 4       
FF_DIM = 512         
DROPOUT_RATE = 0.1

class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerBlock, self).__init__()
        self.att = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(ff_dim, activation="relu"),
            tf.keras.layers.Dense(embed_dim),
        ])
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = tf.keras.layers.Dropout(rate)
        self.dropout2 = tf.keras.layers.Dropout(rate)

    def call(self, inputs):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output)
        return self.layernorm2(out1 + ffn_output)

class TokenAndPositionEmbedding(tf.keras.layers.Layer):
    def __init__(self, maxlen, vocab_size, embed_dim):
        super(TokenAndPositionEmbedding, self).__init__()
        self.token_emb = tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.pos_emb = tf.keras.layers.Embedding(input_dim=maxlen, output_dim=embed_dim)

    def call(self, x):
        maxlen = tf.shape(x)[-1]
        positions = tf.range(start=0, limit=maxlen, delta=1)
        positions = self.pos_emb(positions)
        x = self.token_emb(x)
        return x + positions

inputs = tf.keras.layers.Input(shape=(seq_length,))
embedding_layer = TokenAndPositionEmbedding(seq_length, vocab_size, EMBEDDING_DIM)
x = embedding_layer(inputs)
transformer_block = TransformerBlock(EMBEDDING_DIM, NUM_HEADS, FF_DIM, DROPOUT_RATE)
x = transformer_block(x)
x = TransformerBlock(EMBEDDING_DIM, NUM_HEADS, FF_DIM, DROPOUT_RATE)(x)
x = tf.keras.layers.GlobalAveragePooling1D()(x) # Flatten the sequence
x = tf.keras.layers.Dropout(0.1)(x)
x = tf.keras.layers.Dense(FF_DIM, activation="relu")(x)

outputs = tf.keras.layers.Dense(vocab_size)(x) # No Softmax here (handled in loss)
model = tf.keras.Model(inputs=inputs, outputs=outputs)

model.compile(optimizer="adam", 
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))

model.summary()
print("Training model... (This may take a moment)")
history = model.fit(dataset, epochs=30) 

def generate_text(model, start_string, num_generate=100, temperature=1.0):
    # Convert start string to numbers
    input_eval = [char_to_id[s] for s in start_string]
    input_eval = tf.expand_dims(input_eval, 0)

    text_generated = []

    model.reset_states()
    for i in range(num_generate):

        if input_eval.shape[1] > seq_length:
            input_eval = input_eval[:, -seq_length:]
            
        predictions = model(input_eval)
        predictions = tf.squeeze(predictions, 0)
        predictions = predictions / temperature
        predicted_id = tf.random.categorical(predictions, num_samples=1)[-1,0].numpy()
        input_eval = tf.concat([input_eval, [[predicted_id]]], axis=-1)
        text_generated.append(id_to_char[predicted_id])

    return (start_string + ''.join(text_generated))

print("\n" + "="*40)
print("🤖 MODEL READY! Type 'quit' to exit.")
print("="*40 + "\n")

current_input = "User: Hello.\nBot:" 
print(f"Generating response to: {current_input}")

generated = generate_text(model, start_string=current_input, num_generate=50, temperature=0.6)
print(generated)
