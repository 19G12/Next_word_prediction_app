# A streamlit app for LSTM-based word prediction
# Using the trained model and tokenizer from the training phase

import streamlit as st
import numpy as np
from keras.models import load_model
from keras.preprocessing.sequence import pad_sequences
import pickle

# Load the trained model and tokenizer
model = load_model("next_word_lstm.h5")
tokenizer = pickle.load(open("tokenizer.pickle", "rb"))

max_seq_len = model.input_shape[1] + 1
print(model.input_shape)
st.title("LSTM Word Prediction App")
st.write("Enter a sequence of words, and the model will predict the next word.")
user_input = st.text_input("Write here: ")

if st.button("Predict"):
    if user_input:
        token_list = tokenizer.texts_to_sequences([user_input])[0]
        if len(token_list) >= max_seq_len:
            token_list = token_list[-(max_seq_len-1):]
        token_list = pad_sequences(
            [token_list], maxlen=max_seq_len-1, padding='pre')
        predicted_probs = model.predict(token_list, verbose=0)
        predicted_index = np.argmax(predicted_probs, axis=-1)[0]
        reverse_word_index = {index: word for word,
                              index in tokenizer.word_index.items()}
        predicted_word = reverse_word_index.get(predicted_index, None)
        if predicted_word:
            st.write(f"Predicted next word: **{predicted_word}**")
        else:
            st.write("Could not find the next word in vocabulary.")
    else:
        st.write("Please enter some text to predict the next word.")
