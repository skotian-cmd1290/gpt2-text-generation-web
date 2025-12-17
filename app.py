import streamlit as st
from transformers import GPT2LMHeadModel, GPT2Tokenizer

st.set_page_config(page_title="Text Generation with GPT-2")

st.title("Text Generation with GPT-2")
st.write("A minor project demonstrating text generation using the GPT-2 transformer model.")

@st.cache_resource
def load_model():
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    return model, tokenizer

model, tokenizer = load_model()

st.success("✅ GPT-2 model loaded successfully")

prompt = st.text_area(
    "Enter your prompt:",
    placeholder="Example: Artificial intelligence will",
    height=100
)

if st.button("Generate Text"):
    if prompt.strip() == "":
        st.warning("Please enter a prompt.")
    else:
        with st.spinner("Generating text..."):
            inputs = tokenizer(prompt, return_tensors="pt")
            output = model.generate(
                **inputs,
                max_length=100,
                temperature=0.7,
                top_k=50,
                top_p=0.95,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )

        st.subheader("Generated Text:")
        st.write(tokenizer.decode(output[0], skip_special_tokens=True))
