import numpy as np
import tensorflow 
import pandas as pd
import streamlit as st 
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import load_model
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.layers import Embedding,SimpleRNN,Dense


##mapping of words index back to words 
word_index=imdb.get_word_index()
reverse_word_index={value :key for key ,value in word_index.items()}


model=load_model('simple_rnn_imdb.h5')


## helper function function to decode the reviews 
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i-3,'?')for i in sample_review])
## fucntion to preprocess user input 
def preprocess_text(text):
    words=text.lower().split()
    encoded_review=[word_index.get(word,2)+3 for word in words ]
    padded_review=sequence.pad_sequences([encoded_review],maxlen=500)
    return padded_review

## prediction function 
def predict_sentiment(review):
    preprocessed_input=preprocess_text(review)

    prediction=model.predict(preprocessed_input)

    sentiment='positive' if prediction[0][0]>0.5 else 'negative'

    return sentiment,prediction[0][0]



## sreamlit app

st.title("IMDB Movie Review Sentiment Analysis")
st.write("Enter a movie review to classify it as positive or negative")

user_input =st.text_area("Movie Review")

if st.button('classify'):

    preprocess_input=preprocess_text(user_input)

    prediction=model.predict(preprocess_input)
    sentiment='positive' if prediction[0][0]>0.5 else 'negative'

    st.write(f'Sentiment: {sentiment}')
    st.write(f'prediction score :{prediction[0][0]}')
else:
    st.write('please enter a movie review ')