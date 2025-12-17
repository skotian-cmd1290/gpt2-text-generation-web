from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Path to trained model
model_path = "./results"

# Load model and tokenizer
model = GPT2LMHeadModel.from_pretrained(model_path)
tokenizer = GPT2Tokenizer.from_pretrained(model_path)

# Input prompt
prompt = "Artificial intelligence will"

# Tokenize input
inputs = tokenizer(prompt, return_tensors="pt")

# Generate text
output = model.generate(
    **inputs,
    max_length=80,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id
)

# Print output
print("\nGenerated Text:\n")
print(tokenizer.decode(output[0], skip_special_tokens=True))
